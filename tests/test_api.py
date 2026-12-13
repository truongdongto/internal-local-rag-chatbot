"""API tests with a fake pipeline (no models, no Qdrant)."""

import io
import json
import time

import pytest
from fastapi.testclient import TestClient

import main
from pipeline.ingestion.service import JobManager
from pipeline.llm_providers import LLMConfigError


class FakePipeline:
    def __init__(self):
        self.jobs = JobManager(workers=1)
        self.ingested = []
        self.last_query = None

    def query(self, user_question, conversation_history=None, user_id=None, provider=None, model=None, judge_mode=None):
        if provider == "bogus":
            raise LLMConfigError("Unknown LLM provider 'bogus'")
        self.last_query = dict(q=user_question, history=conversation_history, provider=provider, model=model, judge_mode=judge_mode)
        return {
            "answer": "12 ngày",
            "sources": ["HR.pdf · p. 3"],
            "confidence": 0.9,
            "quality_metrics": {},
            "overall_quality_score": 0.8,
            "evaluation": {"method": "heuristic", "judge_mode": judge_mode or "async", "evaluation_id": "e1", "status": "pending"},
            "execution_details": {"provider": provider or "ollama", "model": model or "m"},
        }

    def query_stream(self, user_question, conversation_history=None, user_id=None, provider=None, model=None, judge_mode=None):
        if provider == "bogus":
            raise LLMConfigError("Unknown LLM provider 'bogus'")
        result = dict(self.query(user_question, conversation_history, user_id, provider, model, judge_mode), response_id="r1")

        def events():
            yield {"type": "status", "stage": "retrieval", "message": "Searching…"}
            yield {"type": "token", "text": "12 "}
            yield {"type": "token", "text": "ngày"}
            yield {"type": "final", "result": result}

        return events()

    def submit_feedback(self, rating, response_id=None, reason=None, comment=None, user_id=None, question=None, answer=None):
        if rating not in ("up", "down", "cleared"):
            raise ValueError("bad rating")
        if response_id != "r1" and not (question and answer):
            raise KeyError(f"Unknown response_id '{response_id}'")
        self.feedback = dict(rating=rating, response_id=response_id, reason=reason, comment=comment)
        return {"feedback_id": "f1", **self.feedback}

    def list_feedback(self, limit=50):
        return {"summary": {"ratings": 1}, "items": [self.feedback]}

    def ingest_file(self, path, source_name=None, force=False):
        with open(path, "rb") as fh:
            data = fh.read()
        self.ingested.append((source_name, data))
        return {"status": "ingested", "source": source_name, "child_chunks": 3, "parent_chunks": 1}

    def ingest_url(self, url, force=False):
        return {"status": "ingested", "source": url, "child_chunks": 2}

    def list_documents(self):
        return [{"doc_id": "d1", "source": "HR.pdf"}]

    def delete_document(self, doc_id):
        return doc_id == "d1"

    def llm_roles(self):
        return {"generator": {"available": True}, "judge": {"available": True}}

    def llm_providers(self):
        return {"default": {"provider": "ollama", "model": "m"}, "providers": []}

    def get_status(self):
        return {"status": "operational", "components": {}, "vector_db": {"child_chunks": 0}}

    def clear_vector_db(self):
        return True

    def get_evaluation(self, evaluation_id):
        return {"evaluation_id": "e1", "status": "done", "result": {"verdict": "pass"}} if evaluation_id == "e1" else None

    def list_evaluations(self, limit=50):
        return {"summary": {"judged": 1, "pass_rate": 1.0}, "items": []}


@pytest.fixture
def client(monkeypatch):
    fake = FakePipeline()
    monkeypatch.setattr(main, "pipeline", fake)
    return TestClient(main.app), fake  # no context manager: lifespan (model loading) is not run


def test_query_with_provider_override(client):
    c, fake = client
    resp = c.post("/query", json={
        "question": "Nghỉ phép bao nhiêu ngày?",
        "provider": "openrouter",
        "model": "some/model",
        "conversation_history": [{"role": "user", "content": "xin chào"}],
    })
    assert resp.status_code == 200
    assert resp.json()["answer"] == "12 ngày"
    assert fake.last_query["provider"] == "openrouter" and fake.last_query["model"] == "some/model"
    assert fake.last_query["history"] == [{"role": "user", "content": "xin chào"}]


def test_query_invalid_provider_is_400(client):
    c, _ = client
    resp = c.post("/query", json={"question": "x", "provider": "bogus"})
    assert resp.status_code == 400
    assert "bogus" in resp.json()["detail"]


def test_ingest_file_sync(client):
    c, fake = client
    resp = c.post("/ingest/file?wait=true", files=[("files", ("notes.md", io.BytesIO(b"# Hi"), "text/markdown"))])
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed" and body["results"][0]["status"] == "ingested"
    assert fake.ingested == [("notes.md", b"# Hi")]


def test_ingest_file_background_job(client):
    c, _ = client
    resp = c.post("/ingest/file", files=[("files", ("a.txt", io.BytesIO(b"hello"), "text/plain"))])
    job_id = resp.json()["jobs"][0]["job_id"]
    for _ in range(50):
        job = c.get(f"/ingest/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert job["status"] == "done"
    assert job["result"]["child_chunks"] == 3


def test_unsupported_extension_rejected(client):
    c, _ = client
    resp = c.post("/ingest/file?wait=true", files=[("files", ("virus.exe", io.BytesIO(b"x"), "application/octet-stream"))])
    assert resp.status_code == 415


def test_upload_size_limit(client, settings_override):
    settings_override(MAX_UPLOAD_MB=0)
    c, _ = client
    resp = c.post("/ingest/file?wait=true", files=[("files", ("big.txt", io.BytesIO(b"x" * 10), "text/plain"))])
    assert resp.status_code == 413


def test_legacy_pdf_endpoint_shape(client):
    c, _ = client
    resp = c.post("/ingest/pdf", files={"file": ("a.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf")})
    assert resp.status_code == 200
    assert resp.json()["chunks_added"] == 3


def test_documents_and_providers(client):
    c, _ = client
    assert c.get("/documents").json()["count"] == 1
    assert c.delete("/documents/d1").status_code == 200
    assert c.delete("/documents/nope").status_code == 404
    assert c.get("/llm/providers").json()["default"]["provider"] == "ollama"
    assert c.get("/status").json()["status"] == "operational"


def test_ingest_url_validation(client):
    c, _ = client
    assert c.post("/ingest/url", json={"url": "file:///etc/passwd"}).status_code == 400
    resp = c.post("/ingest/url", json={"url": "https://example.com", "wait": True})
    assert resp.json()["results"][0]["status"] == "ingested"


def test_query_judge_mode_and_evaluation_endpoints(client):
    c, fake = client
    resp = c.post("/query", json={"question": "x", "judge_mode": "sync"})
    assert resp.status_code == 200 and fake.last_query["judge_mode"] == "sync"
    assert resp.json()["evaluation"]["evaluation_id"] == "e1"
    assert c.post("/query", json={"question": "x", "judge_mode": "always"}).status_code == 422
    assert c.get("/evaluations/e1").json()["result"]["verdict"] == "pass"
    assert c.get("/evaluations/nope").status_code == 404
    assert c.get("/evaluations").json()["summary"]["pass_rate"] == 1.0


def _parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_query_stream_sse(client):
    c, fake = client
    resp = c.post("/query/stream", json={"question": "Nghỉ phép?", "conversation_history": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(resp.text)
    assert [kind for kind, _ in events] == ["status", "token", "token", "final"]
    assert "".join(data["text"] for kind, data in events if kind == "token") == "12 ngày"
    final = events[-1][1]
    assert final["response_id"] == "r1" and final["answer"] == "12 ngày" and final["sources"] == ["HR.pdf · p. 3"]
    assert fake.last_query["history"] == [{"role": "user", "content": "hi"}]


def test_query_stream_invalid_provider_is_400(client):
    c, _ = client
    assert c.post("/query/stream", json={"question": "x", "provider": "bogus"}).status_code == 400


def test_feedback_endpoints(client):
    c, fake = client
    resp = c.post("/feedback", json={"response_id": "r1", "rating": "down", "reason": "incomplete", "comment": "thiếu"})
    assert resp.status_code == 200 and resp.json()["feedback_id"] == "f1"
    assert fake.feedback["reason"] == "incomplete"
    assert c.post("/feedback", json={"response_id": "old", "rating": "up"}).status_code == 404
    assert c.post("/feedback", json={"response_id": "old", "rating": "up", "question": "q", "answer": "a"}).status_code == 200
    assert c.post("/feedback", json={"response_id": "r1", "rating": "meh"}).status_code == 422
    assert c.get("/feedback").json()["summary"]["ratings"] == 1
