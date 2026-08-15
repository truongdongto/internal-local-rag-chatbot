"""Chunking & Processing Layer - Parent-Child Strategy
Child chunks for vector search (200-400 tokens)
Parent chunks for LLM context (full section/paragraph)"""

from typing import List, Dict, Any
import logging
import re
import hashlib


try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    SPLITTER_AVAILABLE = True
except Exception:
    SPLITTER_AVAILABLE = False

logger = logging.getLogger(__name__)


# Local fallback splitter with an API similar to langchain's RecursiveCharacterTextSplitter
class LocalRecursiveCharacterTextSplitter:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 0, separators=None):
        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)
        self.separators = separators or ["\n\n", "\n", ".", " ", ""]
        if self.chunk_overlap >= self.chunk_size and self.chunk_size > 0:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size}), otherwise splitting cannot progress."
            )

    def split_text(self, text: str):
        text = text or ""
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            # Try to backtrack to the nearest separator
            split_pos = None
            for sep in self.separators:
                if not sep:
                    continue
                idx = text.rfind(sep, start, end)
                if idx != -1 and idx + len(sep) > start:
                    split_pos = idx + len(sep)
                    break
            if not split_pos:
                split_pos = end
            chunk = text[start:split_pos]
            chunks.append(chunk)

            if split_pos >= text_len:
                break

            # Move start forward, keeping an overlap window with the previous chunk
            next_start = split_pos - self.chunk_overlap
            # Guard against a stalled loop when overlap would push us backwards/nowhere
            start = next_start if next_start > start else split_pos
        return chunks


class ParentChildChunkingPipeline:
    """
    Chunking strategy:
    - Child chunk (200-400 tokens): used for vector search - fast, precise
    - Parent chunk: full section/paragraph - sent to the LLM to generate the answer
    """

    TOKENS_PER_WORD = 1.3

    def __init__(
        self,
        child_chunk_tokens: int = 100,
        child_overlap_tokens: int = 10,
        parent_chunk_tokens: int = 1000,  # Full context
        parent_overlap_tokens: int = 0
    ):
        """
        Args:
            child_chunk_tokens: Size of child chunks (tokens)
            parent_chunk_tokens: Size of parent chunks (tokens)
            child_overlap_tokens: Overlap for child chunks
            parent_overlap_tokens: Overlap for parent chunks
        """
        if child_chunk_tokens >= parent_chunk_tokens:
            raise ValueError(
                f"child_chunk_tokens ({child_chunk_tokens}) must be smaller than "
                f"parent_chunk_tokens ({parent_chunk_tokens}) for the parent-child "
                f"strategy to make sense."
            )
        if child_overlap_tokens >= child_chunk_tokens:
            raise ValueError(
                f"child_overlap_tokens ({child_overlap_tokens}) must be smaller than "
                f"child_chunk_tokens ({child_chunk_tokens})."
            )
        if parent_overlap_tokens >= parent_chunk_tokens:
            raise ValueError(
                f"parent_overlap_tokens ({parent_overlap_tokens}) must be smaller than "
                f"parent_chunk_tokens ({parent_chunk_tokens})."
            )

        self.child_chunk_tokens = child_chunk_tokens
        self.parent_chunk_tokens = parent_chunk_tokens

        # 1 token approx 4 chars
        self.child_chunk_size = int(child_chunk_tokens * 4)
        self.child_overlap_size = int(child_overlap_tokens * 4)

        self.parent_chunk_size = int(parent_chunk_tokens * 4)
        self.parent_overlap_size = int(parent_overlap_tokens * 4)

        # Splitters
        if SPLITTER_AVAILABLE:
            self.parent_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.parent_chunk_size,
                chunk_overlap=self.parent_overlap_size,
                separators=["\n\n", "\n", ".", " ", ""]
            )
            self.child_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.child_chunk_size,
                chunk_overlap=self.child_overlap_size,
                separators=["\n\n", "\n", ".", " ", ""]
            )
        else:
            self.parent_splitter = LocalRecursiveCharacterTextSplitter(
                chunk_size=self.parent_chunk_size,
                chunk_overlap=self.parent_overlap_size,
                separators=["\n\n", "\n", ".", " ", ""]
            )
            self.child_splitter = LocalRecursiveCharacterTextSplitter(
                chunk_size=self.child_chunk_size,
                chunk_overlap=self.child_overlap_size,
                separators=["\n\n", "\n", ".", " ", ""]
            )

    def _generate_chunk_id(self, source: str, chunk_type: str, index_path: str, content: str) -> str:
        """Generate a stable, content-addressed chunk ID"""
        raw = f"{source}|{chunk_type}|{index_path}|{content}"
        digest = hashlib.sha1(raw.encode('utf-8')).hexdigest()[:16]
        return f"{chunk_type}_{digest}"

    def chunk_documents(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Chunk documents using the parent-child strategy

        Returns:
            {
                'parent_chunks': [...],
                'child_chunks': [...],
                'relationships': [{'child_id': ..., 'parent_id': ...}, ...]
            }
        """
        parent_chunks = []
        child_chunks = []
        relationships = []

        for doc_idx, doc in enumerate(documents):
            content = doc.get('content', '')
            metadata = doc.get('metadata', {})
            source = doc.get('source', '')

            if not content or not content.strip():
                logger.warning(f"Skipping empty document (index={doc_idx}, source={source})")
                continue

            # Step 1: Create parent chunks (full section/paragraph)
            doc_parent_chunks = [p for p in self.parent_splitter.split_text(content) if p.strip()]

            # Step 2: For each parent chunk, create child chunks
            for parent_idx, parent_text in enumerate(doc_parent_chunks):
                parent_id = self._generate_chunk_id(
                    source, 'parent', f"{doc_idx}_{parent_idx}", parent_text
                )

                parent_chunk = {
                    'id': parent_id,
                    'content': parent_text,
                    'source': source,
                    'metadata': {
                        **metadata,
                        'chunk_type': 'parent',
                        'parent_index': parent_idx,
                        'size_tokens': self._count_tokens(parent_text)
                    }
                }
                parent_chunks.append(parent_chunk)

                # Create child chunks from the parent chunk
                doc_child_chunks = [c for c in self.child_splitter.split_text(parent_text) if c.strip()]

                for child_idx, child_text in enumerate(doc_child_chunks):
                    child_id = self._generate_chunk_id(
                        source, 'child', f"{doc_idx}_{parent_idx}_{child_idx}", child_text
                    )

                    child_chunk = {
                        'id': child_id,
                        'content': child_text,
                        'parent_id': parent_id,
                        'source': source,
                        'metadata': {
                            **metadata,
                            'chunk_type': 'child',
                            'parent_index': parent_idx,
                            'child_index': child_idx,
                            'size_tokens': self._count_tokens(child_text)
                        }
                    }
                    child_chunks.append(child_chunk)

                    # Track relationship
                    relationships.append({
                        'child_id': child_id,
                        'parent_id': parent_id
                    })

        logger.info(
            f"Created {len(parent_chunks)} parent chunks and {len(child_chunks)} child chunks "
            f"from {len(documents)} documents"
        )

        return {
            'parent_chunks': parent_chunks,
            'child_chunks': child_chunks,
            'relationships': relationships,
            'stats': {
                'total_documents': len(documents),
                'total_parent_chunks': len(parent_chunks),
                'total_child_chunks': len(child_chunks),
                'avg_child_per_parent': len(child_chunks) / len(parent_chunks) if parent_chunks else 0
            }
        }

    def _count_tokens(self, text: str) -> int:
        """Estimate token count"""
        word_count = len(text.split())
        return int(word_count * self.TOKENS_PER_WORD)

    def chunk_single_document(self, content: str, metadata: Dict = None) -> Dict[str, Any]:
        """Chunk a single document"""
        doc = {
            'content': content,
            'source': 'inline',
            'metadata': metadata or {}
        }
        return self.chunk_documents([doc])