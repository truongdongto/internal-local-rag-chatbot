"""Query Processing & Retrieval Pipeline
1. Query optimization (standalone rewrite of follow-ups, multi-part split) via the LLM factory
2. Hybrid search in Qdrant (dense + BM25 sparse, RRF fused server-side, all sub-queries in one request)
3. Reranking with Qwen3-Reranker (or a multilingual cross-encoder)
4. Context building: group by parent, batch-fetch parents, pack into a token budget
"""

from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple
import json
import logging
import re
import threading
import time

import torch
from sentence_transformers import CrossEncoder

from config import settings
from pipeline.embeddings import EmbeddingService, resolve_device
from pipeline.llm_providers import get_chat_model, normalize_provider
from pipeline.sparse import BM25SparseEncoder
from pipeline.storage import QdrantStore

logger = logging.getLogger(__name__)

RRF_K = 60
CHILD_PAYLOAD_META = (
    "doc_id", "source", "source_path", "url", "title", "file_type",
    "page_start", "page_end", "heading_path", "chunk_index",
)


class QueryOptimizer:
    """Rewrite follow-up questions into standalone ones and split multi-part questions.

    The LLM is only called when there is a signal it adds value: a conversation
    history, or several explicit questions in one message.
    """

    PROMPT = """You rewrite search queries for a document retrieval system. Do NOT answer the question.

Given the conversation and the latest user question:
1. If the question depends on the conversation (pronouns, ellipsis, "what about ..."), rewrite it as ONE standalone question.
2. If it asks several clearly distinct things, split it into at most 3 standalone sub-questions.
3. Otherwise return it unchanged.
Keep the original language of the question. Keep names, numbers and technical terms exactly.

Return ONLY JSON: {{"queries": ["..."]}}

Conversation:
{context}

Latest question: {question}
JSON:"""

    MAX_QUERIES = 3
    _ENUMERATION = re.compile(r"(?:^|\s)(?:\d+[.)]|[a-c][.)])\s+\S")

    def __init__(self):
        self.enabled = settings.QUERY_REWRITE_ENABLED
        provider = settings.QUERY_REWRITE_PROVIDER or settings.LLM_PROVIDER
        model = settings.QUERY_REWRITE_MODEL
        try:
            if not model and normalize_provider(provider) == "ollama":
                model = settings.LLM_FOR_OPTIMIZATION
        except ValueError:
            pass
        self.provider = provider
        self.model = model or None

    def needs_optimization(self, question: str, history: Optional[List[Dict]]) -> bool:
        if history:
            return True
        if question.count("?") >= 2:
            return True
        return len(self._ENUMERATION.findall(question)) >= 2

    def optimize(self, question: str, conversation_history: Optional[List[Dict]] = None) -> List[str]:
        if not self.enabled or not self.needs_optimization(question, conversation_history):
            return [question]
        try:
            llm = get_chat_model(
                self.provider, self.model, temperature=0.0, max_tokens=settings.QUERY_REWRITE_MAX_TOKENS, with_fallback=False
            )
            prompt = self.PROMPT.format(context=self._build_context(conversation_history), question=question)
            response = llm.invoke(prompt)
            content = self._text(response.content)
            queries = self._parse(content)
            if queries:
                logger.info(f"Query optimized into {len(queries)} queries: {queries}")
                return queries
            finish = (getattr(response, "response_metadata", None) or {}).get("finish_reason")
            logger.warning(
                f"Query rewriting returned no usable query (finish_reason={finish}, {len(content)} chars); "
                "using the original question"
                + (": raise QUERY_REWRITE_MAX_TOKENS or use a non-reasoning QUERY_REWRITE_MODEL" if finish == "length" else "")
            )
        except Exception as e:
            logger.warning(f"Query optimization skipped: {e}")
        return [question]

    @staticmethod
    def _text(content: Any) -> str:
        """Message content may be a string or a list of content blocks."""
        if isinstance(content, list):
            return "".join(b.get("text", "") if isinstance(b, dict) and b.get("type") == "text" else (b if isinstance(b, str) else "")
                           for b in content)
        return content if isinstance(content, str) else str(content or "")

    @staticmethod
    def _build_context(history: Optional[List[Dict]]) -> str:
        if not history:
            return "(none)"
        lines = []
        for msg in history[-4:]:
            content = " ".join(str(msg.get("content", "")).split())
            lines.append(f"{msg.get('role', 'user')}: {content[:300]}")
        return "\n".join(lines)

    def _parse(self, response: str) -> List[str]:
        text = (response or "").strip()
        candidates: List[Any] = []
        for pattern in (r"\{.*\}", r"\[.*\]"):
            match = re.search(pattern, text, flags=re.DOTALL)
            if not match:
                continue
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            candidates = data.get("queries", []) if isinstance(data, dict) else data
            break
        if not candidates and text and not text.startswith(("{", "[")):
            candidates = [text.splitlines()[0]]
        queries = [str(q).strip() for q in candidates if isinstance(q, str) and str(q).strip()]
        return list(dict.fromkeys(queries))[: self.MAX_QUERIES]


class HybridRetriever:
    """Dense + sparse retrieval in Qdrant."""

    def __init__(self, store: QdrantStore, embedder: EmbeddingService, sparse_encoder: BM25SparseEncoder):
        self.store = store
        self.embedder = embedder
        self.sparse_encoder = sparse_encoder

    def search(
        self,
        queries: List[str],
        prefetch_k: int = settings.RETRIEVAL_PREFETCH_K,
        limit: int = settings.RERANK_CANDIDATES,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """Return (candidates, timings_ms). Candidates are fused across sub-queries with RRF."""
        timings: Dict[str, float] = {}
        if not queries:
            return [], timings

        started = time.perf_counter()
        dense = self.embedder.embed_queries(queries)
        sparse = [self.sparse_encoder.encode_query(q) for q in queries]
        timings["embed_ms"] = round((time.perf_counter() - started) * 1000, 1)

        started = time.perf_counter()
        per_query = self.store.hybrid_search(dense, sparse, prefetch_k=prefetch_k, limit=limit)
        timings["vector_search_ms"] = round((time.perf_counter() - started) * 1000, 1)

        fused: Dict[str, Dict[str, Any]] = {}
        for query_index, hits in enumerate(per_query):
            for rank, hit in enumerate(hits):
                entry = fused.get(hit["id"])
                rrf = 1.0 / (RRF_K + rank + 1)
                if entry is None:
                    payload = hit["payload"]
                    fused[hit["id"]] = {
                        "child_id": hit["id"],
                        "parent_id": payload.get("parent_id", ""),
                        "text": payload.get("text", ""),
                        "context_text": payload.get("context_text") or payload.get("text", ""),
                        "metadata": {k: payload.get(k) for k in CHILD_PAYLOAD_META if payload.get(k) is not None},
                        "retrieval_score": rrf if len(per_query) > 1 else hit["score"],
                        "query": queries[query_index],
                        "best_rank": rank,
                    }
                else:
                    if len(per_query) > 1:
                        entry["retrieval_score"] += rrf
                    if rank < entry["best_rank"]:
                        entry["best_rank"], entry["query"] = rank, queries[query_index]

        candidates = sorted(fused.values(), key=lambda c: c["retrieval_score"], reverse=True)[:limit]
        logger.info(f"Hybrid search: {len(queries)} query(ies) -> {len(candidates)} candidates")
        return candidates, timings


QWEN3_RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
QWEN3_RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN3_DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"


def fused_score(rerank_rank: int, hybrid_rank: int, weight: float, k: int) -> float:
    """Weighted reciprocal-rank fusion of the reranker rank and the hybrid (dense + BM25) search rank."""
    return weight / (k + rerank_rank) + (1.0 - weight) / (k + hybrid_rank)


def is_qwen3_reranker(model_name: str) -> bool:
    return "qwen3-reranker" in (model_name or "").lower()


class _CrossEncoderBackend:
    """sentence-transformers CrossEncoder (e.g. BAAI/bge-reranker-v2-m3): sigmoid relevance score."""

    def __init__(self, model_name: str, max_length: int, device: str):
        self.encoder = CrossEncoder(model_name, max_length=max_length, device=device)
        self.module = self.encoder.model

    def predict(self, pairs: List[List[str]], batch_size: int) -> List[float]:
        return [float(s) for s in self.encoder.predict(pairs, batch_size=batch_size, show_progress_bar=False)]


class _Qwen3RerankerBackend:
    """Qwen3-Reranker: a small LLM judges whether the passage answers the query; score = P("yes") in [0, 1].

    Prompt format and scoring follow the model card (Qwen/Qwen3-Reranker-0.6B).
    """

    def __init__(self, model_name: str, max_length: int, device: str, instruction: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.module = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()  # float32 on CPU
        self.device = device
        self.max_length = max_length
        self.instruction = instruction
        self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_id = self.tokenizer.convert_tokens_to_ids("no")
        self.prefix_ids = self.tokenizer.encode(QWEN3_RERANK_PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(QWEN3_RERANK_SUFFIX, add_special_tokens=False)

    def format(self, query: str, passage: str) -> str:
        return f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {passage}"

    def predict(self, pairs: List[List[str]], batch_size: int) -> List[float]:
        budget = self.max_length - len(self.prefix_ids) - len(self.suffix_ids)
        # Batch pairs of similar length together: each batch is padded to its longest pair
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
        sorted_scores: List[float] = []
        for start in range(0, len(order), batch_size):
            texts = [self.format(*pairs[i]) for i in order[start:start + batch_size]]
            # Long passages are cut at the end; the instruction and the query are always kept
            encoded = self.tokenizer(texts, padding=False, truncation="longest_first",
                                     return_attention_mask=False, max_length=budget)
            encoded["input_ids"] = [self.prefix_ids + ids + self.suffix_ids for ids in encoded["input_ids"]]
            inputs = self.tokenizer.pad(encoded, padding=True, return_tensors="pt").to(next(self.module.parameters()).device)
            with torch.inference_mode():
                pair = self._yes_no_logits(inputs)
            sorted_scores.extend(torch.softmax(pair.float(), dim=1)[:, 1].tolist())
        scores = [0.0] * len(pairs)
        for position, index in enumerate(order):
            scores[index] = sorted_scores[position]
        return scores

    def _yes_no_logits(self, inputs) -> "torch.Tensor":
        """Logits of "no" / "yes" for the next token after the prompt, shape (batch, 2).

        Only these 2 vocabulary rows at the last position are computed: the full LM head would
        produce (batch x tokens x ~151k) logits and dominate the run time on CPU.
        """
        base, head = getattr(self.module, "model", None), getattr(self.module, "lm_head", None)
        if base is not None and head is not None:
            last = base(**inputs).last_hidden_state[:, -1, :]
            return last @ head.weight[[self.no_id, self.yes_id]].T
        logits = self.module(**inputs).logits[:, -1, :]
        return torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=1)


class Reranker:
    """Rerank candidates with Qwen3-Reranker (default, multilingual incl. Vietnamese) or a CrossEncoder.

    Both backends return a relevance score in [0, 1], compared with RERANK_MIN_SCORE by the relevance gate.
    """

    def __init__(
        self,
        model_name: str = settings.RERANKER_MODEL,
        max_length: int = settings.RERANKER_MAX_LENGTH,
        batch_size: int = settings.RERANKER_BATCH_SIZE,
        enabled: bool = settings.RERANKER_ENABLED,
        instruction: Optional[str] = None,
        fusion_weight: float = settings.RERANK_FUSION_WEIGHT,
        fusion_k: int = settings.RERANK_FUSION_K,
    ):
        self.enabled = enabled
        self.fusion_weight = min(1.0, max(0.0, fusion_weight))
        self.fusion_k = max(1, fusion_k)
        self.model_name = model_name
        self.batch_size = batch_size
        self.backend: Optional[Any] = None
        self._lock = threading.Lock()
        if enabled:
            device = resolve_device(settings.EMBEDDING_DEVICE)
            if is_qwen3_reranker(model_name):
                instruction = (
                    instruction or settings.RERANKER_INSTRUCTION or settings.EMBEDDING_QUERY_INSTRUCTION
                    or QWEN3_DEFAULT_INSTRUCTION
                )
                self.backend = _Qwen3RerankerBackend(model_name, max_length, device, instruction)
            else:
                self.backend = _CrossEncoderBackend(model_name, max_length, device)
            logger.info(f"Reranker ready: {model_name} on {device} (max_length={max_length})")
        else:
            logger.info("Reranker disabled (RERANKER_ENABLED=false)")

    def rerank(self, candidates: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        """Score each candidate against the (sub-)query that retrieved it, then order by the fusion of
        the reranker rank and the hybrid search rank (candidates arrive in hybrid search order)."""
        if not candidates:
            return []
        for position, candidate in enumerate(candidates, 1):
            candidate["hybrid_rank"] = position
        if not self.enabled or self.backend is None:
            for c in candidates:
                c["rerank_score"] = None
            return candidates[:top_k]
        pairs = [[c["query"], c["context_text"]] for c in candidates]
        scores = self._predict(pairs)
        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = float(score)
        for position, candidate in enumerate(sorted(candidates, key=lambda c: c["rerank_score"], reverse=True), 1):
            candidate["rerank_rank"] = position
            candidate["fused_score"] = round(
                fused_score(position, candidate["hybrid_rank"], self.fusion_weight, self.fusion_k), 6
            )
        ranked = sorted(candidates, key=lambda c: (c["fused_score"], c["rerank_score"]), reverse=True)[:top_k]
        logger.info(f"Reranked {len(candidates)} -> top {len(ranked)} (fusion weight {self.fusion_weight}, k={self.fusion_k})")
        return ranked

    def _predict(self, pairs: List[List[str]]) -> List[float]:
        """Backend prediction with recovery from GPU out-of-memory errors."""
        with self._lock:
            try:
                return self.backend.predict(pairs, self.batch_size)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                logger.warning(f"Reranker OOM (batch_size={self.batch_size}), retrying on CPU: {e}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                module = self.backend.module
                original_device = next(module.parameters()).device
                module.to("cpu")
                try:
                    return self.backend.predict(pairs, 1)
                finally:
                    module.to(original_device)


class ContextBuilder:
    """Turn reranked child chunks into LLM context blocks (one per parent), within a token budget."""

    def __init__(
        self,
        store: QdrantStore,
        count_tokens: Callable[[str], int],
        truncate_tokens: Callable[[str, int], str],
        max_tokens: int = settings.LLM_CONTEXT_MAX_TOKENS,
        label_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    ):
        self.store = store
        self.count_tokens = count_tokens
        self.truncate_tokens = truncate_tokens
        self.max_tokens = max_tokens
        self.label_fn = label_fn

    def build(self, ranked: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        groups: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict()
        for candidate in ranked:
            groups.setdefault(candidate.get("parent_id") or candidate["child_id"], []).append(candidate)

        parents = self.store.get_parents([pid for pid in groups if pid])
        blocks: List[Dict[str, Any]] = []
        used = 0
        for parent_id, children in groups.items():
            remaining = self.max_tokens - used
            if remaining <= 32:
                break
            parent = parents.get(parent_id)
            metadata = dict(children[0]["metadata"])
            if parent:
                text = parent.get("text", "")
                tokens = parent.get("num_tokens") or self.count_tokens(text)
                metadata.update({k: parent[k] for k in ("page_start", "page_end", "heading_path") if parent.get(k) is not None})
            else:
                text = "\n\n".join(c["text"] for c in children)
                tokens = self.count_tokens(text)

            if tokens > remaining:
                text, focused_meta = self._focused_text(parent_id, parent, children, remaining)
                metadata.update(focused_meta)
                tokens = self.count_tokens(text)
                if tokens > remaining:
                    if blocks:
                        continue
                    text = self.truncate_tokens(text, remaining)
                    tokens = remaining

            scores = [c["rerank_score"] if c.get("rerank_score") is not None else c["retrieval_score"] for c in children]
            block = {
                "parent_id": parent_id,
                "text": text,
                "score": max(scores),
                "metadata": metadata,
                "child_ids": [c["child_id"] for c in children],
            }
            if self.label_fn:
                block["label"] = self.label_fn(metadata)
            blocks.append(block)
            used += tokens
        return blocks

    def _focused_text(
        self, parent_id: str, parent: Optional[Dict[str, Any]], matched: List[Dict[str, Any]], budget: int
    ) -> Tuple[str, Dict[str, Any]]:
        """Matched child chunks plus their neighbours instead of a truncated parent."""
        siblings = self.store.get_children_of_parent(parent_id) if parent else []
        if not siblings:
            return "\n\n".join(c["text"] for c in matched), {}
        by_index = {s.get("chunk_index"): s for s in siblings}
        hit_indexes = [c["metadata"].get("chunk_index") for c in matched if c["metadata"].get("chunk_index") is not None]
        selected = set(hit_indexes)
        for radius in (1, 2):
            extra = {i + d for i in hit_indexes for d in (-radius, radius) if i + d in by_index}
            candidate = sorted(selected | extra)
            if self.count_tokens("\n\n".join(by_index[i]["text"] for i in candidate)) > budget:
                break
            selected = set(candidate)

        ordered = sorted(i for i in selected if i in by_index)
        parts, previous = [], None
        for i in ordered:
            if previous is not None and i != previous + 1:
                parts.append("[…]")
            parts.append(by_index[i]["text"])
            previous = i
        heading = " > ".join(parent.get("heading_path") or [])
        text = (f"{heading}\n\n" if heading else "") + "\n\n".join(parts)
        pages = [p for i in ordered for p in (by_index[i].get("page_start"), by_index[i].get("page_end")) if p]
        meta = {"page_start": min(pages), "page_end": max(pages)} if pages else {}
        return text, meta
