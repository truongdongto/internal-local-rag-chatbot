"""FastAPI Application - Chatbot REST API"""

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional
import json
import logging
import os
import uuid

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import settings, split_csv
from pipeline.ingestion.formats import is_supported, supported_extensions
from pipeline.llm_providers import LLMConfigError, list_models

logging.basicConfig(level=settings.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("./data/uploads")

pipeline = None  # ChatbotPipeline, created in lifespan (or injected in tests)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    if pipeline is None:
        try:
            from pipeline import ChatbotPipeline

            pipeline = await run_in_threadpool(ChatbotPipeline)
            logger.info("Pipeline initialized successfully")
        except Exception:
            logger.exception("Error initializing pipeline")
            pipeline = None
    yield
    if pipeline is not None and hasattr(pipeline, "shutdown"):
        pipeline.shutdown()


app = FastAPI(
    title="Internal Chatbot API",
    description="RAG chatbot over internal documents (Docling ingestion, Qdrant hybrid search, Ollama or API LLMs)",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=split_csv(settings.CORS_ORIGINS) or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_pipeline():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return pipeline


# ==================== MODELS ====================

class Message(BaseModel):
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: Optional[datetime] = None


class QueryRequest(BaseModel):
    question: str
    conversation_history: Optional[List[Message]] = None
    user_id: Optional[str] = None
    provider: Optional[str] = Field(
        None, description="ollama | openai | openrouter | anthropic | gemini | openai_compatible "
                          "(only local providers when LLM_LOCAL_ONLY=true)"
    )
    model: Optional[str] = Field(None, description="Model id for the chosen provider (defaults from .env)")
    judge_mode: Optional[Literal["off", "async", "sync"]] = Field(
        None, description="LLM-as-judge for this request (default JUDGE_MODE): off | async | sync. "
                          "Ignored (always off) when JUDGE_ENABLED=false"
    )


class QueryResponse(BaseModel):
    response_id: Optional[str] = None  # pass it to POST /feedback
    answer: str
    sources: List[str]
    contexts: Optional[List[dict]] = None
    confidence: float
    quality_metrics: dict
    overall_quality_score: float
    evaluation: Optional[dict] = None
    execution_details: dict


class FeedbackRequest(BaseModel):
    response_id: Optional[str] = Field(None, description="response_id returned by /query or /query/stream")
    rating: Literal["up", "down", "cleared"] = Field(..., description="up = 👍, down = 👎, cleared = rating withdrawn")
    reason: Optional[str] = Field(None, description="e.g. incorrect | incomplete | missed_info | wrong_sources")
    comment: Optional[str] = None
    user_id: Optional[str] = None
    # Needed only when the response is no longer in memory (server restarted / too old)
    question: Optional[str] = None
    answer: Optional[str] = None


class IngestUrlRequest(BaseModel):
    url: str
    force: bool = False
    wait: bool = False


class StatusResponse(BaseModel):
    status: str
    components: dict
    vector_db: dict


# ==================== HELPERS ====================

def _save_upload(upload: UploadFile) -> Path:
    """Stream an upload to disk, enforcing MAX_UPLOAD_MB and the supported extensions."""
    name = os.path.basename(upload.filename or "") or "upload"
    if not is_supported(name):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{Path(name).suffix}'. Supported: {', '.join(supported_extensions())}",
        )
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    target = UPLOAD_DIR / f"{uuid.uuid4().hex}_{name}"
    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    with open(target, "wb") as out:
        while True:
            block = upload.file.read(1 << 20)
            if not block:
                break
            written += len(block)
            if written > limit:
                out.close()
                target.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"{name} exceeds MAX_UPLOAD_MB={settings.MAX_UPLOAD_MB}")
            out.write(block)
    return target


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning(f"Could not remove upload {path}")


def _ingest_uploads(p, files: List[UploadFile], wait: bool, force: bool) -> Dict[str, Any]:
    saved = []
    try:
        for upload in files:
            saved.append((_save_upload(upload), os.path.basename(upload.filename or "upload")))
    except HTTPException:
        for path, _ in saved:
            _remove(path)
        raise

    if wait:
        results = []
        for path, name in saved:
            try:
                results.append(p.ingest_file(str(path), source_name=name, force=force))
            finally:
                _remove(path)
        return {"status": "completed", "results": results}

    jobs = []
    for path, name in saved:
        job_id = p.jobs.submit(
            f"ingest {name}",
            lambda path=path, name=name: p.ingest_file(str(path), source_name=name, force=force),
            cleanup=lambda path=path: _remove(path),
        )
        jobs.append({"job_id": job_id, "file_name": name, "status_url": f"/ingest/jobs/{job_id}"})
    return {"status": "queued", "jobs": jobs}


def _history(request: QueryRequest) -> Optional[List[Dict[str, str]]]:
    return [{"role": m.role, "content": m.content} for m in request.conversation_history or []] or None


def _sse(event: Dict[str, Any]) -> str:
    """One Server-Sent Event: `event: <type>` + JSON data."""
    kind = event.get("type", "message")
    data = {k: v for k, v in event.items() if k != "type"}
    if kind == "final":
        data = QueryResponse(**event["result"]).model_dump()
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _legacy_response(result: Dict[str, Any], **extra) -> Dict[str, Any]:
    if result.get("status") == "failed":
        raise HTTPException(status_code=500, detail=f"Error ingesting: {result.get('error')}")
    chunks = result.get("child_chunks", 0)
    return {
        "status": "success",
        **extra,
        "chunks_added": chunks if result.get("status") == "ingested" else 0,
        "message": f"{result.get('status')}: {chunks} chunks",
        "result": result,
    }


# ==================== HEALTH / STATUS ====================

@app.get("/health")
def health_check():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return {"status": "healthy", "timestamp": datetime.now()}


@app.get("/status", response_model=StatusResponse)
def get_status(p=Depends(get_pipeline)):
    return StatusResponse(**p.get_status())


@app.get("/llm/providers")
def llm_providers(p=Depends(get_pipeline)):
    """Configured LLM providers + which model plays which role (generator / judge / rewriter)."""
    return {**p.llm_providers(), "roles": p.llm_roles()}


@app.get("/llm/models")
def llm_models(provider: Optional[str] = None, refresh: bool = False):
    """Model ids available for a configured provider (queried from the provider, cached)."""
    try:
        return {"provider": provider, "models": list_models(provider, refresh=refresh)}
    except LLMConfigError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ==================== QUERY ====================

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest, p=Depends(get_pipeline)):
    """Answer a question from the knowledge base.

    Optional `provider` / `model` select the generator for this request
    (e.g. {"provider": "openrouter", "model": "..."}); defaults come from .env.
    """
    try:
        result = p.query(
            user_question=request.question,
            conversation_history=_history(request),
            user_id=request.user_id,
            provider=request.provider,
            model=request.model,
            judge_mode=request.judge_mode,
        )
    except LLMConfigError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return QueryResponse(**result)


@app.post("/query/stream")
def query_stream(request: QueryRequest, p=Depends(get_pipeline)):
    """Same as /query, streamed as Server-Sent Events (text/event-stream):

    - `event: status` `{"stage": "retrieval" | "rerank" | "generation" | "judge", "message": ...}`
    - `event: token`  `{"text": "..."}`: answer text as the LLM generates it
    - `event: final`  the complete QueryResponse (always last). Its `answer` is post-processed
      (output guardrails + sources list): display it in place of the streamed tokens.
    """
    try:
        events = p.query_stream(
            request.question,
            conversation_history=_history(request),
            user_id=request.user_id,
            provider=request.provider,
            model=request.model,
            judge_mode=request.judge_mode,
        )
    except (LLMConfigError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    def body() -> Iterator[str]:
        for event in events:
            yield _sse(event)

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ==================== FEEDBACK ====================

@app.post("/feedback")
def submit_feedback(request: FeedbackRequest, p=Depends(get_pipeline)):
    """Rate an answer 👍/👎 (stored in FEEDBACK_PATH; compared with the LLM judge in GET /feedback)."""
    try:
        return p.submit_feedback(
            request.rating,
            response_id=request.response_id,
            reason=request.reason,
            comment=request.comment,
            user_id=request.user_id,
            question=request.question,
            answer=request.answer,
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e).strip("'\""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/feedback")
def list_feedback(limit: int = 50, p=Depends(get_pipeline)):
    """Feedback summary (satisfaction, reasons, per model, agreement with the LLM judge) + recent ratings."""
    return p.list_feedback(limit)


# ==================== EVALUATIONS (LLM-as-judge) ====================

@app.get("/evaluations")
def list_evaluations(limit: int = 50, p=Depends(get_pipeline)):
    """Recent judgments + aggregate quality (pass rate, average faithfulness / relevance / completeness)."""
    return p.list_evaluations(limit)


@app.get("/evaluations/{evaluation_id}")
def get_evaluation(evaluation_id: str, p=Depends(get_pipeline)):
    """Result of the LLM judge for one answer (status: pending | done | failed)."""
    record = p.get_evaluation(evaluation_id)
    if not record:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    return record


# ==================== INGESTION ====================

@app.post("/ingest/file")
def ingest_file(
    files: List[UploadFile] = File(..., description="One or more documents"),
    wait: bool = Query(False, description="Process synchronously instead of as a background job"),
    force: bool = Query(False, description="Re-index even if the content is unchanged"),
    p=Depends(get_pipeline),
):
    """Ingest documents of any supported format (PDF incl. scanned, DOCX, PPTX, XLSX, CSV, HTML, MD, TXT, images)."""
    return _ingest_uploads(p, files, wait=wait, force=force)


@app.post("/ingest/url")
def ingest_url(request: IngestUrlRequest, p=Depends(get_pipeline)):
    """Ingest a web page (main content) or a document served at a URL."""
    if not request.url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Only http(s) URLs are supported")
    if request.wait:
        return {"status": "completed", "results": [p.ingest_url(request.url, force=request.force)]}
    job_id = p.jobs.submit(f"ingest {request.url}", lambda: p.ingest_url(request.url, force=request.force))
    return {"status": "queued", "jobs": [{"job_id": job_id, "url": request.url, "status_url": f"/ingest/jobs/{job_id}"}]}


@app.get("/ingest/jobs")
def list_jobs(limit: int = 50, p=Depends(get_pipeline)):
    return {"jobs": p.jobs.list(limit)}


@app.get("/ingest/jobs/{job_id}")
def get_job(job_id: str, p=Depends(get_pipeline)):
    job = p.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


# Backward-compatible endpoints (synchronous, same response shape as before)
@app.post("/ingest/pdf")
def ingest_pdf(file: UploadFile = File(...), p=Depends(get_pipeline)):
    result = _ingest_uploads(p, [file], wait=True, force=False)["results"][0]
    return _legacy_response(result, file_name=file.filename)


@app.post("/ingest/docx")
def ingest_docx(file: UploadFile = File(...), p=Depends(get_pipeline)):
    result = _ingest_uploads(p, [file], wait=True, force=False)["results"][0]
    return _legacy_response(result, file_name=file.filename)


@app.post("/ingest/html")
def ingest_html(url: str, p=Depends(get_pipeline)):
    return _legacy_response(p.ingest_url(url), url=url)


# ==================== DOCUMENTS / ADMIN ====================

@app.get("/documents")
def list_documents(p=Depends(get_pipeline)):
    docs = p.list_documents()
    return {"count": len(docs), "documents": docs}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str, p=Depends(get_pipeline)):
    if not p.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/admin/clear-db")
def clear_database(p=Depends(get_pipeline)):
    if not p.clear_vector_db():
        raise HTTPException(status_code=500, detail="Failed to clear database")
    return {"status": "success", "message": "Database cleared"}


@app.get("/")
def root():
    return {
        "name": "Internal Chatbot API",
        "version": "2.0.0",
        "endpoints": {
            "query": "POST /query",
            "query_stream": "POST /query/stream (Server-Sent Events)",
            "feedback": "POST /feedback, GET /feedback",
            "ingest_file": "POST /ingest/file",
            "ingest_url": "POST /ingest/url",
            "ingest_jobs": "GET /ingest/jobs/{job_id}",
            "documents": "GET /documents, DELETE /documents/{doc_id}",
            "llm_providers": "GET /llm/providers",
            "llm_models": "GET /llm/models?provider=...",
            "web_ui": settings.UI_PATH if settings.UI_ENABLED else None,
            "evaluations": "GET /evaluations, GET /evaluations/{evaluation_id}",
            "status": "GET /status",
            "health": "GET /health",
        },
        "supported_extensions": supported_extensions(),
        "docs": "/docs",
    }


# ==================== WEB UI (Gradio) ====================

if settings.UI_ENABLED:
    import gradio as gr

    from web_ui import build_ui

    app = gr.mount_gradio_app(app, build_ui(lambda: pipeline), path=settings.UI_PATH)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.API_HOST, port=settings.API_PORT, log_level=settings.LOG_LEVEL.lower())
