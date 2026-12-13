"""Storage Layer - Qdrant (dense + sparse hybrid vectors, parents, document registry).

Collections (prefix configurable via QDRANT_COLLECTION_PREFIX):
- ``<prefix>_chunks``    child chunks: named dense vector "dense" (HNSW, cosine,
                         optional int8 quantization) + sparse vector "bm25" (IDF
                         applied server-side). Payload holds text + metadata.
- ``<prefix>_parents``   parent chunks (LLM context), payload only.
- ``<prefix>_documents`` one record per ingested document (dedup / listing).
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence
import logging
import uuid

from qdrant_client import QdrantClient, models

from config import settings
from pipeline.sparse import SparseVectorData

logger = logging.getLogger(__name__)

_ID_NAMESPACE = uuid.UUID("6f1c2b8e-3d4a-5b6c-9e7f-0a1b2c3d4e5f")
DENSE = "dense"
SPARSE = "bm25"
INDEXED_FIELDS = ("doc_id", "parent_id", "file_type", "source")


def stable_id(*parts: Any) -> str:
    """Deterministic UUID for a point (re-upserting the same chunk overwrites it)."""
    return str(uuid.uuid5(_ID_NAMESPACE, "|".join(str(p) for p in parts)))


def _datatype(name: str) -> models.Datatype:
    """QDRANT_VECTOR_DATATYPE -> Qdrant datatype of the stored (original) vectors."""
    try:
        return models.Datatype(name.strip().lower())
    except ValueError:
        raise ValueError(f"QDRANT_VECTOR_DATATYPE must be float32 or float16 (got {name!r})") from None


def _batched(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


class QdrantStore:
    """All vector / document storage operations."""

    def __init__(self, embedding_dim: int, client: Optional[QdrantClient] = None):
        self.embedding_dim = embedding_dim
        if client is not None:
            self.client = client
            self.mode = "custom"
        elif settings.QDRANT_URL:
            self.client = QdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY or None,
                prefer_grpc=settings.QDRANT_PREFER_GRPC,
                grpc_port=settings.QDRANT_GRPC_PORT,
                timeout=settings.QDRANT_TIMEOUT_S,
            )
            self.mode = "server"
        else:
            logger.warning(
                "QDRANT_URL is empty: using embedded local Qdrant at %s (fine for dev, slower than the server)",
                settings.QDRANT_PATH,
            )
            self.client = QdrantClient(path=settings.QDRANT_PATH)
            self.mode = "local"

        prefix = settings.QDRANT_COLLECTION_PREFIX
        self.chunks = f"{prefix}_chunks"
        self.parents = f"{prefix}_parents"
        self.documents = f"{prefix}_documents"
        self._ensure_collections()
        logger.info(f"Qdrant ready ({self.mode}): {self.chunks}, {self.parents}, {self.documents}")

    # ------------------------------------------------------------ schema
    def _ensure_collections(self) -> None:
        if not self.client.collection_exists(self.chunks):
            quantization = (
                models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)
                )
                if settings.QDRANT_QUANTIZATION
                else None
            )
            self.client.create_collection(
                self.chunks,
                vectors_config={DENSE: models.VectorParams(
                    size=self.embedding_dim,
                    distance=models.Distance.COSINE,
                    on_disk=settings.QDRANT_ON_DISK_VECTORS,  # originals memory-mapped from disk
                    datatype=_datatype(settings.QDRANT_VECTOR_DATATYPE),
                )},
                sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
                hnsw_config=models.HnswConfigDiff(m=settings.QDRANT_HNSW_M, ef_construct=settings.QDRANT_HNSW_EF_CONSTRUCT),
                quantization_config=quantization,
            )
            self._create_indexes(self.chunks, INDEXED_FIELDS)
        else:
            existing = self.client.get_collection(self.chunks).config.params.vectors
            size = existing[DENSE].size if isinstance(existing, dict) and DENSE in existing else None
            if size is not None and size != self.embedding_dim:
                raise ValueError(
                    f"Collection '{self.chunks}' stores {size}-dim vectors but the embedding model produces "
                    f"{self.embedding_dim}-dim vectors. Use another QDRANT_COLLECTION_PREFIX or clear the database."
                )

        for name in (self.parents, self.documents):
            if not self.client.collection_exists(name):
                # Payload-only collections (no vectors needed)
                self.client.create_collection(name, vectors_config={})
                self._create_indexes(name, ("doc_id", "source"))

    def _create_indexes(self, collection: str, fields: Iterable[str]) -> None:
        if self.mode == "local":
            return  # payload indexes have no effect in embedded mode
        for field in fields:
            self.client.create_payload_index(collection, field, field_schema=models.PayloadSchemaType.KEYWORD)

    @staticmethod
    def _doc_filter(doc_id: str) -> models.Filter:
        return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])

    # ------------------------------------------------------------ writes
    def upsert_document(
        self,
        document: Dict[str, Any],
        parents: List[Dict[str, Any]],
        children: List[Dict[str, Any]],
        dense_vectors: List[List[float]],
        sparse_vectors: List[SparseVectorData],
    ) -> None:
        """Write parents, children and (last) the document record.

        The document record is written last, so an interrupted ingestion is
        never mistaken for a complete one by the dedup check.
        """
        batch = settings.UPSERT_BATCH
        parent_points = [models.PointStruct(id=p["id"], vector={}, payload=p["payload"]) for p in parents]
        for part in _batched(parent_points, batch):
            self.client.upsert(self.parents, points=list(part), wait=True)

        child_points = []
        for child, dense, sparse in zip(children, dense_vectors, sparse_vectors):
            vector: Dict[str, Any] = {DENSE: dense}
            if not sparse.is_empty():
                vector[SPARSE] = models.SparseVector(indices=sparse.indices, values=sparse.values)
            child_points.append(models.PointStruct(id=child["id"], vector=vector, payload=child["payload"]))
        for part in _batched(child_points, batch):
            self.client.upsert(self.chunks, points=list(part), wait=True)

        self.client.upsert(
            self.documents,
            points=[models.PointStruct(id=document["doc_id"], vector={}, payload=document)],
            wait=True,
        )

    def delete_document(self, doc_id: str) -> None:
        selector = models.FilterSelector(filter=self._doc_filter(doc_id))
        # Document record first: a half-deleted document is then simply re-ingested
        self.client.delete(self.documents, points_selector=models.PointIdsList(points=[doc_id]), wait=True)
        self.client.delete(self.chunks, points_selector=selector, wait=True)
        self.client.delete(self.parents, points_selector=selector, wait=True)

    def clear(self) -> None:
        for name in (self.chunks, self.parents, self.documents):
            if self.client.collection_exists(name):
                self.client.delete_collection(name)
        self._ensure_collections()

    # ------------------------------------------------------------- reads
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        points = self.client.retrieve(self.documents, ids=[doc_id], with_payload=True)
        return dict(points[0].payload) if points else None

    def list_documents(self) -> List[Dict[str, Any]]:
        docs, offset = [], None
        while True:
            points, offset = self.client.scroll(self.documents, limit=256, offset=offset, with_payload=True)
            docs.extend(dict(p.payload) for p in points)
            if offset is None:
                break
        return sorted(docs, key=lambda d: d.get("ingested_at", ""), reverse=True)

    def hybrid_search(
        self,
        dense_vectors: List[List[float]],
        sparse_vectors: List[SparseVectorData],
        prefetch_k: int,
        limit: int,
        query_filter: Optional[models.Filter] = None,
    ) -> List[List[Dict[str, Any]]]:
        """Dense + BM25 prefetch fused with RRF on the server.

        All queries go in ONE request (``query_batch_points``).
        Returns one ranked list of hits per query.
        """
        search_params = models.SearchParams(
            hnsw_ef=settings.QDRANT_HNSW_EF,
            quantization=models.QuantizationSearchParams(rescore=True) if settings.QDRANT_QUANTIZATION else None,
        )
        requests = []
        for dense, sparse in zip(dense_vectors, sparse_vectors):
            prefetch = [models.Prefetch(query=dense, using=DENSE, limit=prefetch_k, params=search_params, filter=query_filter)]
            if not sparse.is_empty():
                prefetch.append(
                    models.Prefetch(
                        query=models.SparseVector(indices=sparse.indices, values=sparse.values),
                        using=SPARSE,
                        limit=prefetch_k,
                        filter=query_filter,
                    )
                )
            requests.append(
                models.QueryRequest(
                    prefetch=prefetch,
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=limit,
                    with_payload=True,
                )
            )
        responses = self.client.query_batch_points(self.chunks, requests=requests)
        return [
            [{"id": str(p.id), "score": float(p.score), "payload": dict(p.payload or {})} for p in response.points]
            for response in responses
        ]

    def get_parents(self, parent_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Fetch many parents in a single request."""
        if not parent_ids:
            return {}
        points = self.client.retrieve(self.parents, ids=list(dict.fromkeys(parent_ids)), with_payload=True)
        return {str(p.id): dict(p.payload) for p in points}

    def get_children_of_parent(self, parent_id: str) -> List[Dict[str, Any]]:
        flt = models.Filter(must=[models.FieldCondition(key="parent_id", match=models.MatchValue(value=parent_id))])
        points, _ = self.client.scroll(self.chunks, scroll_filter=flt, limit=256, with_payload=True)
        children = [dict(p.payload) for p in points]
        return sorted(children, key=lambda c: c.get("chunk_index", 0))

    def stats(self) -> Dict[str, Any]:
        def count(name: str) -> int:
            return self.client.count(name, exact=True).count

        return {
            "backend": f"qdrant ({self.mode})",
            "url": settings.QDRANT_URL or settings.QDRANT_PATH,
            "documents": count(self.documents),
            "parent_chunks": count(self.parents),
            "child_chunks": count(self.chunks),
            "embedding_dimension": self.embedding_dim,
        }
