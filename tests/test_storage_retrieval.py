"""QdrantStore + HybridRetriever + ContextBuilder against an in-memory Qdrant."""

import math

import pytest
from qdrant_client import QdrantClient

from pipeline.retrieval import ContextBuilder, HybridRetriever
from pipeline.sparse import BM25SparseEncoder
from pipeline.storage import QdrantStore, stable_id

DIM = 8
VOCAB = ["nghỉ", "phép", "lương", "thưởng", "hợp", "đồng", "bảo", "hiểm"]


class FakeEmbedder:
    """Bag-of-words embedder over a tiny vocabulary (deterministic, no model)."""

    embedding_dim = DIM

    def _vec(self, text):
        text = text.lower()
        v = [float(text.count(w)) + 0.01 for w in VOCAB]  # +0.01: never a zero vector
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts, show_progress=False):
        return [self._vec(t) for t in texts]

    def embed_queries(self, queries):
        return [self._vec(q) for q in queries]

    def count_tokens(self, text):
        return len(text.split())

    def truncate_tokens(self, text, n):
        return " ".join(text.split()[:n])


def _server_available() -> bool:
    import requests

    try:
        return requests.get("http://localhost:6333/readyz", timeout=1).ok
    except Exception:
        return False


@pytest.fixture(params=["memory", "server"])
def store(request, settings_override):
    """In-memory Qdrant always; the real server too when it is running (docker compose up -d qdrant)."""
    if request.param == "memory":
        settings_override(QDRANT_COLLECTION_PREFIX="test", QDRANT_QUANTIZATION=False)
        yield QdrantStore(DIM, client=QdrantClient(":memory:"))
        return
    if not _server_available():
        pytest.skip("Qdrant server not running on localhost:6333")
    import uuid

    settings_override(QDRANT_COLLECTION_PREFIX=f"pytest_{uuid.uuid4().hex[:8]}", QDRANT_QUANTIZATION=True)
    client = QdrantClient(url="http://localhost:6333", prefer_grpc=True)
    s = QdrantStore(DIM, client=client)
    s.mode = "server"
    yield s
    for name in (s.chunks, s.parents, s.documents):
        client.delete_collection(name)


def _add_doc(store, doc_id, source, sections):
    enc, emb = BM25SparseEncoder(), FakeEmbedder()
    parents, children = [], []
    chunk_index = 0
    for p_idx, (heading, child_texts) in enumerate(sections):
        pid = stable_id(doc_id, "parent", p_idx)
        parents.append({
            "id": pid,
            "payload": {"doc_id": doc_id, "source": source, "text": f"{heading}\n\n" + "\n\n".join(child_texts),
                        "heading_path": [heading], "page_start": p_idx + 1, "page_end": p_idx + 1, "parent_index": p_idx},
        })
        for text in child_texts:
            children.append({
                "id": stable_id(doc_id, "child", chunk_index),
                "payload": {"doc_id": doc_id, "source": source, "parent_id": pid, "text": text,
                            "context_text": f"{heading}\n{text}", "chunk_index": chunk_index,
                            "page_start": p_idx + 1, "page_end": p_idx + 1, "heading_path": [heading]},
            })
            chunk_index += 1
    texts = [c["payload"]["context_text"] for c in children]
    record = {"doc_id": doc_id, "source": source, "content_hash": "h-" + doc_id, "ingested_at": "2026-01-01T00:00:00"}
    store.upsert_document(record, parents, children, emb.embed_documents(texts), enc.encode_documents(texts))


def test_upsert_list_get_delete(store):
    doc_id = stable_id("doc", "a")
    _add_doc(store, doc_id, "HR.pdf", [("Nghỉ phép", ["Nhân viên nghỉ phép 12 ngày."]), ("Lương", ["Lương trả ngày 5."])])
    assert store.get_document(doc_id)["source"] == "HR.pdf"
    assert [d["source"] for d in store.list_documents()] == ["HR.pdf"]
    stats = store.stats()
    assert stats["child_chunks"] == 2 and stats["parent_chunks"] == 2 and stats["documents"] == 1

    store.delete_document(doc_id)
    assert store.get_document(doc_id) is None
    assert store.stats()["child_chunks"] == 0 and store.stats()["parent_chunks"] == 0


def test_dimension_mismatch_is_detected(settings_override):
    settings_override(QDRANT_COLLECTION_PREFIX="dim", QDRANT_QUANTIZATION=False)
    client = QdrantClient(":memory:")
    QdrantStore(DIM, client=client)
    with pytest.raises(ValueError, match="dim"):
        QdrantStore(DIM * 2, client=client)


def test_hybrid_search_and_context(store):
    doc_a, doc_b = stable_id("doc", "a"), stable_id("doc", "b")
    _add_doc(store, doc_a, "HR.pdf", [
        ("Nghỉ phép", ["Nhân viên được nghỉ phép 12 ngày mỗi năm.", "Nghỉ phép phải báo trước 3 ngày."]),
        ("Lương thưởng", ["Lương trả ngày 5 hằng tháng, thưởng tháng 13."]),
    ])
    _add_doc(store, doc_b, "Insurance.docx", [("Bảo hiểm", ["Công ty đóng bảo hiểm xã hội theo hợp đồng."])])

    retriever = HybridRetriever(store, FakeEmbedder(), BM25SparseEncoder())
    candidates, timings = retriever.search(["nghỉ phép bao nhiêu ngày"], prefetch_k=10, limit=5)
    assert "vector_search_ms" in timings
    top_two = {c["text"] for c in candidates[:2]}
    assert top_two == {"Nhân viên được nghỉ phép 12 ngày mỗi năm.", "Nghỉ phép phải báo trước 3 ngày."}
    assert candidates[0]["metadata"]["source"] == "HR.pdf"
    assert candidates[0]["metadata"]["heading_path"] == ["Nghỉ phép"]

    # multi-query: results for both sub-questions are fused
    multi, _ = retriever.search(["nghỉ phép", "bảo hiểm hợp đồng"], prefetch_k=10, limit=5)
    sources = {c["metadata"]["source"] for c in multi[:3]}
    assert sources == {"HR.pdf", "Insurance.docx"}

    # context: children of the same parent collapse into one block
    for c in candidates:
        c["rerank_score"] = 0.9 if "phép" in c["text"] else 0.2
    builder = ContextBuilder(store, FakeEmbedder().count_tokens, FakeEmbedder().truncate_tokens, max_tokens=500,
                             label_fn=lambda m: m["source"])
    blocks = builder.build(sorted(candidates, key=lambda c: -c["rerank_score"])[:3])
    parent_ids = [b["parent_id"] for b in blocks]
    assert len(parent_ids) == len(set(parent_ids))
    assert blocks[0]["text"].startswith("Nghỉ phép")
    assert blocks[0]["score"] == 0.9
    assert blocks[0]["metadata"]["page_start"] == 1


def test_context_budget_uses_focused_children(store):
    doc = stable_id("doc", "long")
    long_children = [f"đoạn {i} " + "nội dung " * 20 + ("nghỉ phép" if i == 5 else "") for i in range(10)]
    _add_doc(store, doc, "Long.pdf", [("Chương 1", long_children)])
    retriever = HybridRetriever(store, FakeEmbedder(), BM25SparseEncoder())
    candidates, _ = retriever.search(["nghỉ phép"], prefetch_k=10, limit=1)
    candidates[0]["rerank_score"] = 0.8
    builder = ContextBuilder(store, FakeEmbedder().count_tokens, FakeEmbedder().truncate_tokens, max_tokens=80)
    blocks = builder.build(candidates)
    assert len(blocks) == 1
    text = blocks[0]["text"]
    assert "đoạn 5" in text and "đoạn 0" not in text  # matched child + neighbours, not the whole parent
    assert FakeEmbedder().count_tokens(text) <= 80


# ------------------------------------------------- embedding text, query instruction, Qwen3 reranker
def test_breadcrumb_always_has_title_and_section_path():
    from pipeline.chunking import build_context_text

    assert build_context_text("GraphGPO paper", ["4. Method", "4.2 Graph"], "The graph merges states.") == \
        "GraphGPO paper > 4. Method > 4.2 Graph\n\nThe graph merges states."
    # first heading already is the title: not repeated
    assert build_context_text("Understanding LSTM Networks", ["understanding  LSTM networks", "Variants"], "GRU...") == \
        "understanding  LSTM networks > Variants\n\nGRU..."
    assert build_context_text("departments", [], "| A | B |") == "departments\n\n| A | B |"
    assert build_context_text("", [], " text ") == "text"


def test_query_instruction_is_sent_to_instruction_aware_models():
    from pipeline.embeddings import EmbeddingService, query_prompt

    class Model:
        def __init__(self):
            self.kwargs = None

        def encode_query(self, queries, **kwargs):
            import numpy as np

            self.kwargs = kwargs
            return np.ones((len(queries), 4))

    service = EmbeddingService.__new__(EmbeddingService)
    service.model, service.batch_size = Model(), 8
    service._query_cache, service._query_cache_size = __import__("collections").OrderedDict(), 10
    service._lock = __import__("threading").Lock()
    service.query_prompt = query_prompt("Retrieve passages that answer the question")
    service.embed_queries(["Nghỉ phép bao nhiêu ngày?"])
    assert service.model.kwargs["prompt"] == "Instruct: Retrieve passages that answer the question\nQuery:"
    service.query_prompt = None  # model without a query prompt (e.g. bge-m3): nothing added
    service.embed_queries(["another question"])
    assert "prompt" not in service.model.kwargs


def test_qwen3_reranker_prompt_and_yes_probability():
    import torch

    from pipeline.retrieval import QWEN3_RERANK_PREFIX, QWEN3_RERANK_SUFFIX, _Qwen3RerankerBackend, is_qwen3_reranker

    assert is_qwen3_reranker("Qwen/Qwen3-Reranker-0.6B") and not is_qwen3_reranker("BAAI/bge-reranker-v2-m3")

    class Tok:
        def __call__(self, texts, max_length, **kwargs):
            self.texts, self.max_length = texts, max_length
            return {"input_ids": [[7] * min(len(t.split()), max_length) for t in texts]}

        def pad(self, encoded, **kwargs):
            width = max(len(ids) for ids in encoded["input_ids"])
            ids = [[0] * (width - len(x)) + x for x in encoded["input_ids"]]
            return __import__("transformers").BatchEncoding({"input_ids": torch.tensor(ids)})

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids):
            logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 10)
            logits[0, -1, 3] = 4.0   # pair 0: "yes" much more likely
            logits[1, -1, 4] = 4.0   # pair 1: "no" much more likely
            return type("Out", (), {"logits": logits})()

    backend = _Qwen3RerankerBackend.__new__(_Qwen3RerankerBackend)
    backend.tokenizer, backend.module, backend.max_length = Tok(), Model(), 100
    backend.instruction, backend.yes_id, backend.no_id = "Find the answer", 3, 4
    backend.prefix_ids, backend.suffix_ids = [1] * 10, [2] * 5
    scores = backend.predict([["q1", "relevant passage"], ["q2", "unrelated passage"]], batch_size=8)
    assert scores[0] > 0.98 and scores[1] < 0.02
    assert backend.tokenizer.texts[0] == "<Instruct>: Find the answer\n<Query>: q1\n<Document>: relevant passage"
    assert backend.tokenizer.max_length == 100 - 10 - 5  # room kept for the prompt template
    assert "yes" in QWEN3_RERANK_PREFIX and QWEN3_RERANK_SUFFIX.endswith("</think>\n\n")


def test_vectors_on_disk_as_float16(settings_override):
    from qdrant_client import QdrantClient, models

    from pipeline.storage import QdrantStore, _datatype

    settings_override(QDRANT_COLLECTION_PREFIX="t_disk", QDRANT_ON_DISK_VECTORS=True, QDRANT_VECTOR_DATATYPE="float16")
    assert _datatype("float16") == models.Datatype.FLOAT16
    with pytest.raises(ValueError):
        _datatype("float64")
    store = QdrantStore(8, client=QdrantClient(":memory:"))
    assert store.client.collection_exists(store.chunks)


# ------------------------------------------------------------------ rank fusion
class _ScoresBackend:
    """Reranker backend returning fixed scores (in candidate order)."""

    def __init__(self, scores):
        self.scores = scores

    def predict(self, pairs, batch_size):
        return self.scores[: len(pairs)]


def _reranker(scores, weight=0.5, k=5):
    from pipeline.retrieval import Reranker

    r = Reranker(enabled=False, fusion_weight=weight, fusion_k=k)
    r.enabled, r.backend = True, _ScoresBackend(scores)
    return r


def _candidates(n):
    return [{"child_id": f"c{i}", "query": "q", "context_text": f"t{i}", "text": f"t{i}", "retrieval_score": 1.0 / (i + 1)}
            for i in range(n)]


def test_fusion_keeps_a_top_hybrid_hit_that_the_reranker_buries():
    # the passage ranked 2nd by the hybrid search gets the worst reranker score (as the footnote answers did)
    scores = [0.9, 0.05, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    ranked = _reranker(scores).rerank(_candidates(8), top_k=5)
    ids = [c["child_id"] for c in ranked]
    assert "c1" in ids  # kept in the top 5 thanks to its hybrid rank
    c1 = next(c for c in ranked if c["child_id"] == "c1")
    assert c1["hybrid_rank"] == 2 and c1["rerank_rank"] == 8
    # reranker-only order (weight 1) drops it
    assert "c1" not in [c["child_id"] for c in _reranker(scores, weight=1.0).rerank(_candidates(8), top_k=5)]


def test_fusion_agrees_when_both_rankings_agree_and_weight_one_is_pure_rerank():
    scores = [0.2, 0.95, 0.1, 0.5]
    ranked = _reranker(scores, weight=1.0).rerank(_candidates(4), top_k=4)
    assert [c["child_id"] for c in ranked] == ["c1", "c3", "c0", "c2"]  # by reranker score
    both_first = _reranker([0.99, 0.5, 0.4, 0.3]).rerank(_candidates(4), top_k=4)
    assert both_first[0]["child_id"] == "c0" and both_first[0]["fused_score"] > both_first[1]["fused_score"]


def test_disabled_reranker_keeps_hybrid_order():
    from pipeline.retrieval import Reranker

    ranked = Reranker(enabled=False).rerank(_candidates(3), top_k=2)
    assert [c["child_id"] for c in ranked] == ["c0", "c1"] and ranked[0]["rerank_score"] is None
