"""Chunking Layer - structure-aware parent/child chunking on DoclingDocuments.

- Child chunks (retrieval unit, <= CHILD_MAX_TOKENS real model tokens) come
  from Docling's HybridChunker: splits follow the document structure (headings,
  paragraphs, lists, tables), undersized neighbours are merged, oversized
  tables are split by rows with the header row repeated. Tables are serialised
  as Markdown tables.
- Child text used for embedding/BM25 is *contextualised*: the heading path is
  prepended ("contextual chunk headers"), which markedly improves retrieval.
- Parent chunks (LLM context unit, <= PARENT_MAX_TOKENS) group consecutive
  children of the same section; tiny sections are merged with their neighbour
  under the same top-level heading.
- Every chunk carries its page span (page_start/page_end) from Docling
  provenance, so chunks may cross page boundaries and still cite pages.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import logging

from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer, ChunkingSerializerProvider
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer
from docling_core.types.doc import DoclingDocument

from config import settings

logger = logging.getLogger(__name__)


class MarkdownTableSerializerProvider(ChunkingSerializerProvider):
    """Serialise tables as Markdown (default chunk serialisation uses triplets)."""

    def get_serializer(self, doc: DoclingDocument) -> ChunkingDocSerializer:
        return ChunkingDocSerializer(doc=doc, table_serializer=MarkdownTableSerializer())


@dataclass
class ChunkingResult:
    parents: List[Dict[str, Any]] = field(default_factory=list)
    children: List[Dict[str, Any]] = field(default_factory=list)


def _common_prefix(paths: List[List[str]]) -> List[str]:
    if not paths:
        return []
    prefix = list(paths[0])
    for path in paths[1:]:
        n = 0
        while n < min(len(prefix), len(path)) and prefix[n] == path[n]:
            n += 1
        prefix = prefix[:n]
    return prefix


def _same_heading(a: str, b: str) -> bool:
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


def build_context_text(title: Optional[str], heading_path: List[str], text: str) -> str:
    """Text that is embedded / indexed for a chunk: a breadcrumb "Title > Section > Subsection" then the chunk.

    The breadcrumb lets a passage be found even when it never names its subject
    ("this method", "the model"...). The title is not repeated when the first heading already is the title.
    """
    crumbs = [h.strip() for h in heading_path or [] if h and h.strip()]
    title = (title or "").strip()
    if title and not (crumbs and _same_heading(crumbs[0], title)):
        crumbs.insert(0, title)
    breadcrumb = " > ".join(crumbs)
    return f"{breadcrumb}\n\n{text.strip()}" if breadcrumb else text.strip()


class DocumentChunker:
    def __init__(
        self,
        hf_tokenizer,
        child_max_tokens: int = settings.CHILD_MAX_TOKENS,
        parent_max_tokens: int = settings.PARENT_MAX_TOKENS,
        parent_min_tokens: int = settings.PARENT_MIN_TOKENS,
    ):
        if child_max_tokens >= parent_max_tokens:
            raise ValueError("CHILD_MAX_TOKENS must be smaller than PARENT_MAX_TOKENS")
        self.child_max_tokens = child_max_tokens
        self.parent_max_tokens = parent_max_tokens
        self.parent_min_tokens = parent_min_tokens
        self.tokenizer = HuggingFaceTokenizer(tokenizer=hf_tokenizer, max_tokens=child_max_tokens)
        self.chunker = HybridChunker(
            tokenizer=self.tokenizer,
            merge_peers=True,
            repeat_table_header=True,
            serializer_provider=MarkdownTableSerializerProvider(),
        )

    def count_tokens(self, text: str) -> int:
        return self.tokenizer.count_tokens(text or "")

    # ---------------------------------------------------------------- public
    def chunk(self, doc: DoclingDocument) -> ChunkingResult:
        children: List[Dict[str, Any]] = []
        for chunk in self.chunker.chunk(dl_doc=doc):
            text = (chunk.text or "").strip()
            if not text:
                continue
            headings = [h.strip() for h in (chunk.meta.headings or []) if h and h.strip()]
            context_text = self.chunker.contextualize(chunk=chunk).strip()
            pages = sorted({prov.page_no for item in chunk.meta.doc_items for prov in (getattr(item, "prov", None) or [])})
            children.append({
                "text": text,
                "context_text": context_text,
                "heading_path": headings,
                "page_start": pages[0] if pages else None,
                "page_end": pages[-1] if pages else None,
                "num_tokens": self.count_tokens(text),
            })

        result = ChunkingResult()
        for parent_index, group in enumerate(self._group(children)):
            members = [children[i] for i in group]
            parent_text, heading_path = self._parent_text(members)
            pages = [p for m in members for p in (m["page_start"], m["page_end"]) if p]
            result.parents.append({
                "parent_index": parent_index,
                "text": parent_text,
                "heading_path": heading_path,
                "page_start": min(pages) if pages else None,
                "page_end": max(pages) if pages else None,
                "num_tokens": self.count_tokens(parent_text),
                "child_count": len(members),
            })
            for i in group:
                children[i]["parent_index"] = parent_index

        for chunk_index, child in enumerate(children):
            child["chunk_index"] = chunk_index
        result.children = children
        logger.info(f"Chunked into {len(result.parents)} parents / {len(result.children)} children")
        return result

    # --------------------------------------------------------------- helpers
    def _group(self, children: List[Dict[str, Any]]) -> List[List[int]]:
        """Indices of children per parent."""
        # 1) sections = runs of children sharing the same heading path
        sections: List[List[int]] = []
        for i, child in enumerate(children):
            if sections and children[sections[-1][0]]["heading_path"] == child["heading_path"]:
                sections[-1].append(i)
            else:
                sections.append([i])

        # 2) split long sections at child boundaries
        groups: List[List[int]] = []
        for section in sections:
            current, tokens = [], 0
            for i in section:
                size = children[i]["num_tokens"]
                if current and tokens + size > self.parent_max_tokens:
                    groups.append(current)
                    current, tokens = [], 0
                current.append(i)
                tokens += size
            if current:
                groups.append(current)

        # 3) merge tiny groups with the previous one under the same top-level heading
        def size(group: List[int]) -> int:
            return sum(children[i]["num_tokens"] for i in group)

        def top(group: List[int]) -> Optional[str]:
            path = children[group[0]]["heading_path"]
            return path[0] if path else None

        merged: List[List[int]] = []
        for group in groups:
            if merged:
                previous = merged[-1]
                small = size(previous) < self.parent_min_tokens or size(group) < self.parent_min_tokens
                if small and top(previous) == top(group) and size(previous) + size(group) <= self.parent_max_tokens:
                    merged[-1] = previous + group
                    continue
            merged.append(group)
        return merged

    @staticmethod
    def _parent_text(members: List[Dict[str, Any]]):
        """Breadcrumb of the shared headings, then children with sub-headings re-inserted."""
        common = _common_prefix([m["heading_path"] for m in members])
        lines: List[str] = []
        if common:
            lines.append(" > ".join(common))
        previous = common
        for member in members:
            path = member["heading_path"]
            if path != previous and len(path) > len(common):
                lines.append("#" * min(len(path) + 1, 6) + " " + path[-1])
            lines.append(member["text"])
            previous = path
        return "\n\n".join(lines), common
