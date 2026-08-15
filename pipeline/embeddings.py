"""Embedding Layer - Local Embedding Service"""

import logging
from typing import List
from config import settings

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except Exception:
    HAS_ST = False # Hashing sentences into vectors

import hashlib
import math


class LocalEmbeddingService:
    """Service for computing embeddings. Uses SentenceTransformer if available,
    otherwise falls back to a deterministic hash-based vector."""

    def __init__(self, model_name: str, fallback_dim: int = 512):
        self.model_name = model_name
        if HAS_ST:
            logger.info(f"Loading embedding model from SentenceTransformers: {model_name}")
            try:
                self.model = SentenceTransformer(
                    model_name,
                    model_kwargs={"use_safetensors": True},
                    truncate_dim=settings.EMBEDDING_DIMENSION,
                )
                self.embedding_dim = self.model.get_embedding_dimension()
                logger.info(f"Loaded model dimension: {self.embedding_dim}")
            except Exception as e:
                logger.error(f"Failed to load SentenceTransformer model: {e}. Falling back to hash embeddings.")
                self.model = None
                self.embedding_dim = fallback_dim
        else:
            logger.info("sentence_transformers not available; using hash-based fallback embeddings")
            self.model = None
            self.embedding_dim = fallback_dim

    def _hash_to_vector(self, text: str) -> List[float]:
        digest = hashlib.sha256(text.encode('utf-8')).digest()
        vec = []
        # Expand the digest if needed
        repeated = digest
        while len(repeated) < self.embedding_dim:
            repeated += hashlib.sha256(repeated).digest()
        for i in range(self.embedding_dim):
            byte = repeated[i]
            # map byte 0-255 to -1.0..1.0
            val = (byte / 255.0) * 2.0 - 1.0
            vec.append(val)
        # Normalize
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_text(self, text: str) -> List[float]:
        if self.model:
            try:
                emb = self.model.encode(text, normalize_embeddings=True)
                return emb.tolist()
            except Exception as e:
                logger.error(f"Error embedding with model: {e}; using fallback hash embedding")
                return self._hash_to_vector(text)
        else:
            return self._hash_to_vector(text)

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if self.model:
            try:
                embs = self.model.encode(texts, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=True)
                return embs.tolist()
            except Exception as e:
                logger.error(f"Error batch embedding with model: {e}; using fallback hash embeddings")
                return [self._hash_to_vector(t) for t in texts]
        else:
            return [self._hash_to_vector(t) for t in texts]
