"""Download / warm up every model the pipeline needs, so it can then run fully offline.

    python scripts/download_models.py

Loads the embedding model, the reranker, Docling's layout + TableFormer models
and the EasyOCR models by running the real components once on a generated
scanned page. Everything is cached under ~/.cache (Hugging Face) and ~/.EasyOCR.
After this, you may set HF_HUB_OFFLINE=1 to forbid any network access.
"""

from pathlib import Path
import logging
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("download_models")


def step(name, fn):
    started = time.perf_counter()
    log.info(f"==> {name}")
    fn()
    log.info(f"    done in {time.perf_counter() - started:.1f}s")


def main():
    from config import settings

    def embeddings():
        from pipeline.embeddings import EmbeddingService

        EmbeddingService().embed_queries(["warm up"])

    def reranker():
        if not settings.RERANKER_ENABLED:
            log.info("    reranker disabled, skipped")
            return
        from pipeline.retrieval import Reranker

        Reranker().rerank([{"query": "a", "context_text": "a", "text": "a"}], top_k=1)

    def docling_and_ocr():
        from pipeline.ingestion.converter import DocumentConverterService
        from tests.fixtures import make_docx, make_scanned_pdf

        converter = DocumentConverterService()
        with tempfile.TemporaryDirectory() as tmp:
            scan = make_scanned_pdf(Path(tmp) / "scan.pdf")  # layout + table + page OCR models
            converter.convert_file(str(scan), "pdf")
            docx = make_docx(Path(tmp) / "doc.docx")  # picture OCR reader
            converter.convert_file(str(docx), "docx")

    step(f"Embedding model: {settings.EMBEDDING_MODEL}", embeddings)
    step(f"Reranker: {settings.RERANKER_MODEL}", reranker)
    step(f"Docling layout/TableFormer + {settings.OCR_ENGINE} OCR ({settings.OCR_LANGS})", docling_and_ocr)
    log.info("All models are cached.")

    # The generator LLM is served by Ollama and pulled with its own CLI
    if settings.LLM_PROVIDER == "ollama" and settings.LLM_MODEL:
        from pipeline.llm_providers import check_ollama_model

        problem = check_ollama_model(settings.LLM_MODEL)
        log.info(f"Ollama LLM {settings.LLM_MODEL}: {problem or 'ready'}")
    else:
        log.info("The Ollama LLM is pulled separately: ollama pull <model>")


if __name__ == "__main__":
    main()
