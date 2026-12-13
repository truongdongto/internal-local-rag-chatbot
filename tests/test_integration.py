"""End-to-end ingestion + retrieval with real models (Docling, EasyOCR, Qwen3 embeddings, reranker).

Run with:  pytest -m integration
Uses an in-memory Qdrant; no Docker / Ollama needed.
"""

from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "documents" / "2506.01954v1.pdf"


@pytest.fixture(scope="module")
def components(tmp_path_factory):
    from qdrant_client import QdrantClient

    from config import settings
    from pipeline.chunking import DocumentChunker
    from pipeline.embeddings import EmbeddingService
    from pipeline.ingestion.converter import DocumentConverterService
    from pipeline.ingestion.service import IngestionService
    from pipeline.retrieval import ContextBuilder, HybridRetriever, Reranker
    from pipeline.sparse import BM25SparseEncoder
    from pipeline.storage import QdrantStore
    from tests.fixtures import make_all

    settings.QDRANT_COLLECTION_PREFIX = "itest"
    embedder = EmbeddingService()
    sparse = BM25SparseEncoder()
    store = QdrantStore(embedder.embedding_dim, client=QdrantClient(":memory:"))
    service = IngestionService(store, embedder, sparse, DocumentChunker(embedder.tokenizer), DocumentConverterService())
    files = make_all(tmp_path_factory.mktemp("docs"))
    return {
        "service": service,
        "store": store,
        "files": files,
        "retriever": HybridRetriever(store, embedder, sparse),
        "reranker": Reranker(),
        "context": ContextBuilder(store, embedder.count_tokens, embedder.truncate_tokens),
    }


@pytest.fixture(scope="module")
def ingested(components):
    results = {name: components["service"].ingest_file(str(path)) for name, path in components["files"].items()}
    if PAPER.exists():
        results["paper"] = components["service"].ingest_file(str(PAPER))
    return results


def _ask(components, question):
    candidates, _ = components["retriever"].search([question])
    ranked = components["reranker"].rerank(candidates, top_k=3)
    return ranked, components["context"].build(ranked)


def test_all_formats_ingested(ingested):
    for name, result in ingested.items():
        assert result["status"] == "ingested", (name, result)
        assert result["child_chunks"] > 0


def test_reingest_is_skipped(components, ingested):
    result = components["service"].ingest_file(str(components["files"]["security.md"]))
    assert result["status"] == "unchanged"


def test_docx_table_and_image_text(components, ingested):
    ranked, blocks = _ask(components, "Nhân viên thâm niên trên 10 năm được nghỉ phép bao nhiêu ngày?")
    assert ranked[0]["metadata"]["source"] == "handbook.docx"
    assert "| Trên 10 năm" in blocks[0]["text"]

    ranked, _ = _ask(components, "Mã biểu mẫu đơn xin nghỉ phép là gì?")
    assert any("HR-07" in r["text"] for r in ranked)  # text that only exists inside the picture


def test_scanned_pdf_ocr(components, ingested):
    ranked, _ = _ask(components, "Phụ cấp lưu trú khi đi công tác là bao nhiêu?")
    assert ranked[0]["metadata"]["source"] == "scan.pdf"
    assert "500.000" in ranked[0]["text"]
    assert ranked[0]["metadata"]["page_start"] == 1


def test_html_main_content_only(components, ingested):
    ranked, _ = _ask(components, "Quản lý được hỗ trợ internet bao nhiêu?")
    assert ranked[0]["metadata"]["source"] == "remote.html"
    assert all("Mọi quyền được bảo lưu" not in r["text"] for r in ranked)  # footer removed


def test_spreadsheets_and_slides(components, ingested):
    ranked, _ = _ask(components, "Ai là trưởng phòng kỹ thuật?")
    assert ranked[0]["metadata"]["source"] == "departments.csv"
    ranked, _ = _ask(components, "Quý 2 đào tạo về chủ đề gì?")
    assert ranked[0]["metadata"]["source"] == "training.pptx"


@pytest.mark.skipif(not PAPER.exists(), reason="sample paper missing")
def test_pdf_tables_and_pages(components, ingested):
    ranked, blocks = _ask(components, "What accuracy does DRAG achieve on ARC-C with LLaMA-2-7B?")
    assert ranked[0]["metadata"]["source"] == "2506.01954v1.pdf"
    assert any("86.2" in b["text"] for b in blocks)
    assert ranked[0]["metadata"]["page_start"] >= 1
