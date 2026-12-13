"""Ingestion service: file/URL -> Docling -> chunks -> embeddings -> Qdrant.

- Idempotent: a document's id derives from its source (path / URL / upload
  name); unchanged content (same sha256) is skipped, changed content replaces
  the previous version.
- Long jobs (OCR of big scans) run in a background worker pool.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import hashlib
import logging
import os
import tempfile
import threading
import time
import traceback
import uuid

from config import settings
from pipeline.chunking import DocumentChunker, build_context_text
from pipeline.embeddings import EmbeddingService
from pipeline.ingestion.converter import ConversionResult, DocumentConverterService
from pipeline.ingestion.formats import detect_file_type, supported_extensions
from pipeline.ingestion.web import fetch_url
from pipeline.sparse import BM25SparseEncoder
from pipeline.storage import QdrantStore, stable_id

logger = logging.getLogger(__name__)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class IngestionService:
    def __init__(
        self,
        store: QdrantStore,
        embedder: EmbeddingService,
        sparse_encoder: BM25SparseEncoder,
        chunker: DocumentChunker,
        converter: DocumentConverterService,
    ):
        self.store = store
        self.embedder = embedder
        self.sparse_encoder = sparse_encoder
        self.chunker = chunker
        self.converter = converter

    # ------------------------------------------------------------ entry points
    def ingest_target(self, target: str, force: bool = False) -> List[Dict[str, Any]]:
        """Ingest a file, a directory (recursive) or an http(s) URL."""
        if target.startswith(("http://", "https://")):
            return [self.ingest_url(target, force=force)]
        path = os.path.abspath(os.path.expanduser(target))
        if os.path.isdir(path):
            return self.ingest_directory(path, force=force)
        return [self.ingest_file(path, force=force)]

    def ingest_directory(self, directory: str, recursive: bool = True, force: bool = False) -> List[Dict[str, Any]]:
        root = Path(directory)
        pattern = "**/*" if recursive else "*"
        files = sorted(
            p for p in root.glob(pattern)
            if p.is_file() and not p.name.startswith((".", "~$")) and detect_file_type(str(p))
        )
        logger.info(f"Ingesting directory {root}: {len(files)} supported files")
        return [self.ingest_file(str(p), force=force) for p in files]

    def ingest_file(self, path: str, source_name: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
        """Ingest one local file.

        source_name: logical name for uploads (temp paths are random); local files
        use their absolute path as identity.
        """
        started = time.perf_counter()
        display = source_name or os.path.basename(path)
        result: Dict[str, Any] = {"source": display, "status": "failed"}
        try:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"File not found: {path}")
            file_type = detect_file_type(source_name or path) or detect_file_type(path)
            if not file_type:
                raise ValueError(f"Unsupported file type '{Path(display).suffix}'. Supported: {', '.join(supported_extensions())}")
            size_mb = os.path.getsize(path) / (1024 * 1024)
            if size_mb > settings.INGEST_MAX_FILE_MB:
                raise ValueError(f"File is {size_mb:.1f} MB, above INGEST_MAX_FILE_MB={settings.INGEST_MAX_FILE_MB}")

            identity = f"upload:{source_name}" if source_name else f"file:{os.path.abspath(path)}"
            doc_id = stable_id("doc", identity)
            content_hash = sha256_file(path)
            result["doc_id"] = doc_id

            skip = self._check_existing(doc_id, content_hash, force)
            if skip:
                return {**result, **skip, "seconds": round(time.perf_counter() - started, 2)}

            conversion = self.converter.convert_file(path, file_type, name=display)
            record = {
                "doc_id": doc_id,
                "source": display,
                "source_path": None if source_name else os.path.abspath(path),
                "url": None,
                "file_type": file_type,
                "content_hash": content_hash,
                "size_bytes": os.path.getsize(path),
            }
            result.update(self._index(record, conversion))
        except Exception as e:
            logger.error(f"Ingestion failed for {display}: {e}")
            logger.debug(traceback.format_exc())
            result["error"] = str(e)
        result["seconds"] = round(time.perf_counter() - started, 2)
        return result

    def ingest_url(self, url: str, force: bool = False) -> Dict[str, Any]:
        """Ingest a web page (main content only) or a document served at a URL."""
        started = time.perf_counter()
        result: Dict[str, Any] = {"source": url, "status": "failed"}
        try:
            resource = fetch_url(url)
            doc_id = stable_id("doc", f"url:{url}")
            content_hash = sha256_bytes(resource.content)
            result["doc_id"] = doc_id
            skip = self._check_existing(doc_id, content_hash, force)
            if skip:
                return {**result, **skip, "seconds": round(time.perf_counter() - started, 2)}

            record = {
                "doc_id": doc_id,
                "source": url,
                "source_path": None,
                "url": resource.url,
                "content_hash": content_hash,
                "size_bytes": len(resource.content),
            }
            extension = resource.file_extension
            if extension:  # PDF / DOCX / ... served over HTTP
                with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as tmp:
                    tmp.write(resource.content)
                    tmp_path = tmp.name
                try:
                    file_type = detect_file_type(tmp_path)
                    conversion = self.converter.convert_file(tmp_path, file_type, name=os.path.basename(url) or url)
                finally:
                    os.remove(tmp_path)
                record["file_type"] = file_type
            elif resource.is_html:
                conversion = self.converter.convert_html_text(resource.text(), url=resource.url, name=url)
                record["file_type"] = "url"
            else:
                raise ValueError(f"Unsupported content type at URL: {resource.content_type or 'unknown'}")
            result.update(self._index(record, conversion))
        except Exception as e:
            logger.error(f"Ingestion failed for {url}: {e}")
            result["error"] = str(e)
        result["seconds"] = round(time.perf_counter() - started, 2)
        return result

    # ---------------------------------------------------------------- helpers
    def _check_existing(self, doc_id: str, content_hash: str, force: bool) -> Optional[Dict[str, Any]]:
        if force:
            return None
        existing = self.store.get_document(doc_id)
        if existing and existing.get("content_hash") == content_hash:
            return {
                "status": "unchanged",
                "child_chunks": existing.get("num_children", 0),
                "parent_chunks": existing.get("num_parents", 0),
            }
        return None

    def _index(self, record: Dict[str, Any], conversion: ConversionResult) -> Dict[str, Any]:
        doc_id = record["doc_id"]
        chunked = self.chunker.chunk(conversion.document)
        if not chunked.children:
            logger.warning(f"No text extracted from {record['source']}")
            return {"status": "empty", "child_chunks": 0, "parent_chunks": 0, "pages": conversion.num_pages}

        title = conversion.title or Path(record["source"]).stem
        common = {
            "doc_id": doc_id,
            "source": record["source"],
            "source_path": record.get("source_path"),
            "url": record.get("url"),
            "title": title,
            "file_type": record["file_type"],
        }
        content_hash = record["content_hash"]

        parents = []
        for p in chunked.parents:
            parents.append({
                "id": stable_id(doc_id, content_hash, "parent", p["parent_index"]),
                "payload": {**common, **p},
            })
        children = []
        for c in chunked.children:
            payload = {**common, **c, "parent_id": parents[c["parent_index"]]["id"]}
            # Always embed "document title > section path" with the chunk text
            payload["context_text"] = build_context_text(title, c["heading_path"], c["text"])
            children.append({"id": stable_id(doc_id, content_hash, "child", c["chunk_index"]), "payload": payload})

        started = time.perf_counter()
        texts = [c["payload"]["context_text"] for c in children]
        dense = self.embedder.embed_documents(texts, show_progress=len(texts) > 200)
        sparse = self.sparse_encoder.encode_documents(texts)
        embed_seconds = time.perf_counter() - started

        document = {
            **common,
            **{k: record.get(k) for k in ("content_hash", "size_bytes")},
            "num_pages": conversion.num_pages,
            "num_parents": len(parents),
            "num_children": len(children),
            "ocr_images": conversion.ocr_images,
            "conversion_seconds": round(conversion.seconds, 2),
            "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        # Replace any previous version of this document
        self.store.delete_document(doc_id)
        self.store.upsert_document(document, parents, children, dense, sparse)
        logger.info(
            f"Indexed {record['source']}: {len(parents)} parents / {len(children)} children "
            f"(convert {conversion.seconds:.1f}s, embed {embed_seconds:.1f}s)"
        )
        return {
            "status": "ingested",
            "title": title,
            "file_type": record["file_type"],
            "pages": conversion.num_pages,
            "parent_chunks": len(parents),
            "child_chunks": len(children),
            "ocr_images": conversion.ocr_images,
        }


class JobManager:
    """Tiny in-memory background job runner (jobs are lost on restart)."""

    def __init__(self, workers: int = 1, keep: int = 500):
        self._executor = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="ingest")
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._keep = keep

    def submit(self, description: str, fn: Callable[[], Any], cleanup: Optional[Callable[[], None]] = None) -> str:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "description": description,
            "status": "queued",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            if len(self._jobs) > self._keep:
                for old in list(self._jobs)[: len(self._jobs) - self._keep]:
                    if self._jobs[old]["status"] in ("done", "failed"):
                        del self._jobs[old]

        def run():
            job["status"] = "running"
            job["started_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                job["result"] = fn()
                job["status"] = "done"
            except Exception as e:
                logger.exception(f"Job {job_id} failed")
                job["status"] = "failed"
                job["error"] = str(e)
            finally:
                job["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                if cleanup:
                    try:
                        cleanup()
                    except Exception:
                        logger.warning(f"Cleanup failed for job {job_id}")

        self._executor.submit(run)
        return job_id

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())[-limit:]
        return [dict(j) for j in reversed(jobs)]

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
