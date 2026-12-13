"""Embedding Layer - local SentenceTransformer embeddings.

- Documents are encoded with ``encode_document`` and queries with
  ``encode_query``: instruction-tuned models such as Qwen3-Embedding apply their
  "query" instruction prompt, which noticeably improves retrieval.
- Matryoshka truncation (``truncate_dim``) keeps vectors small (default 512).
- The tokenizer is exposed so chunking counts *real* model tokens.
"""

from collections import OrderedDict
from typing import List, Optional
import logging
import platform
import threading

import torch
from sentence_transformers import SentenceTransformer

from config import settings

logger = logging.getLogger(__name__)


def resolve_device(device: str) -> str:
    device = (device or "auto").lower()
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    # MPS is only reliable on Apple Silicon (not on Intel Macs with AMD GPUs)
    if platform.machine() == "arm64" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def query_prompt(instruction: str) -> str:
    """Query prompt in the format of instruction-aware embedding models (Qwen3-Embedding, E5-instruct)."""
    return f"Instruct: {instruction.strip()}\nQuery:"


class EmbeddingService:
    """Thread-safe wrapper around a SentenceTransformer model."""

    def __init__(
        self,
        model_name: str = settings.EMBEDDING_MODEL,
        dimension: Optional[int] = settings.EMBEDDING_DIMENSION,
        max_seq_length: int = settings.EMBEDDING_MAX_SEQ_LENGTH,
        batch_size: int = settings.EMBEDDING_BATCH_SIZE,
        device: str = settings.EMBEDDING_DEVICE,
        query_cache_size: int = 1024,
        query_instruction: Optional[str] = settings.EMBEDDING_QUERY_INSTRUCTION,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = resolve_device(device)
        logger.info(f"Loading embedding model {model_name} on {self.device} (dim={dimension})")
        # Raises if the model cannot be loaded: silently indexing meaningless
        # vectors would corrupt the knowledge base.
        self.model = SentenceTransformer(
            model_name,
            device=self.device,
            truncate_dim=dimension or None,
            model_kwargs={"use_safetensors": True},
        )
        self.model.max_seq_length = max_seq_length
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.embedding_dim = int(get_dim())
        self.has_query_prompt = "query" in (getattr(self.model, "prompts", None) or {})
        # Instruction-aware models declare a "query" prompt ("Instruct: ...\nQuery:"); ours replaces the
        # generic web-search one. Models without it (e.g. bge-m3) get no instruction.
        self.query_prompt = query_prompt(query_instruction) if self.has_query_prompt and query_instruction else None
        self._lock = threading.Lock()
        self._query_cache: "OrderedDict[str, List[float]]" = OrderedDict()
        self._query_cache_size = query_cache_size
        logger.info(
            f"Embedding model ready: dim={self.embedding_dim}, max_seq_length={max_seq_length}, "
            f"query_prompt={'custom' if self.query_prompt else ('model default' if self.has_query_prompt else 'none')}"
        )

    @property
    def tokenizer(self):
        return self.model.tokenizer

    # The tokenizer also measures long texts (LLM / judge context, parents). verbose=False silences
    # transformers' "sequence length is longer than the maximum (N > 512)" warning, which is only
    # relevant when a sequence is fed to the model: embedding inputs are truncated separately.
    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text or "", add_special_tokens=False, verbose=False))

    def truncate_tokens(self, text: str, max_tokens: int) -> str:
        ids = self.tokenizer.encode(text or "", add_special_tokens=False, verbose=False)
        if len(ids) <= max_tokens:
            return text
        return self.tokenizer.decode(ids[:max_tokens], skip_special_tokens=True).rstrip() + " …"

    def embed_documents(self, texts: List[str], show_progress: bool = False) -> List[List[float]]:
        if not texts:
            return []
        with self._lock:
            vectors = self.model.encode_document(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=show_progress,
            )
        return vectors.tolist()

    def embed_queries(self, queries: List[str]) -> List[List[float]]:
        """Embed queries (LRU-cached: repeated questions skip the model)."""
        missing = [q for q in dict.fromkeys(queries) if q not in self._query_cache]
        if missing:
            with self._lock:
                kwargs = {"prompt": self.query_prompt} if self.query_prompt else {}
                vectors = self.model.encode_query(missing, batch_size=self.batch_size, normalize_embeddings=True, **kwargs)
            for query, vector in zip(missing, vectors.tolist()):
                self._query_cache[query] = vector
                if len(self._query_cache) > self._query_cache_size:
                    self._query_cache.popitem(last=False)
        result = []
        for q in queries:
            self._query_cache.move_to_end(q)
            result.append(self._query_cache[q])
        return result

    def embed_query(self, query: str) -> List[float]:
        return self.embed_queries([query])[0]
