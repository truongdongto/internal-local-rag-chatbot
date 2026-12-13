"""Gradio UI handlers with a fake pipeline (no models)."""

import json

import gradio as gr
import pandas as pd
import pytest

import web_ui
from pipeline.llm_providers import LLMConfigError
from web_ui import UIHandlers, build_ui, knowledge_base_summary, message_text, response_details, strip_sources

JUDGE_RESULT = {
    "verdict": "fail", "faithfulness": 0.25, "answer_relevance": 1.0, "completeness": 0.5,
    "unsupported_claims": ["15 days"], "missed_answer": False, "reasoning": "Context says 12 days.",
    "judge_provider": "openrouter", "judge_model": "judge-x", "latency_ms": 2100.0, "self_evaluation": False,
}


class FakePipeline:
    def __init__(self):
        self.queries = []
        self.ingested = []
        self.deleted = []
        self.docs = [
            {"doc_id": "d1", "title": "Handbook", "source": "handbook.docx", "file_type": "docx", "num_children": 4,
             "num_pages": 0, "ingested_at": "2026-12-09T09:00:00"},
            {"doc_id": "d2", "title": "Policy", "source": "policy.pdf", "file_type": "pdf", "num_children": 10,
             "num_pages": 3, "ingested_at": "2026-12-09T09:05:00"},
        ]
        self.evaluation_status = "pending"
        self.feedback = []

    def query_stream(self, question, conversation_history=None, user_id=None, provider=None, model=None, judge_mode=None):
        if provider == "bad":
            raise LLMConfigError("Provider 'bad' is not configured")  # raised eagerly, like the real pipeline
        result = self.query(question, conversation_history, user_id, provider, model, judge_mode)

        def events():
            yield {"type": "status", "stage": "retrieval", "message": "Searching the knowledge base…"}
            yield {"type": "status", "stage": "generation", "message": "Generating the answer…"}
            for token in ("Employees ", "get ", "15 days."):
                yield {"type": "token", "text": token}
            yield {"type": "final", "result": result}

        return events()

    def submit_feedback(self, rating, response_id=None, reason=None, comment=None, user_id=None,
                        question=None, answer=None, extra=None, source="api"):
        record = dict(rating=rating, response_id=response_id, reason=reason, question=question, answer=answer, extra=extra, source=source)
        self.feedback.append(record)
        return record

    def list_feedback(self, limit=50):
        return {"summary": {"ratings": len(self.feedback)}, "items": list(reversed(self.feedback))}

    def query(self, question, conversation_history=None, user_id=None, provider=None, model=None, judge_mode=None):
        self.queries.append(dict(question=question, history=conversation_history, provider=provider, model=model, judge_mode=judge_mode))
        return {
            "response_id": f"r{len(self.queries)}",
            "answer": "Employees get 15 days.\n\n---\n\n## Sources Referenced\n- handbook.docx\n",
            "sources": ["handbook.docx"],
            "contexts": [{"label": "handbook.docx · § Leave", "score": 0.91, "text": "| Seniority | Days |"}],
            "confidence": 0.91,
            "quality_metrics": {"num_sources_used": 1},
            "overall_quality_score": 0.6,
            "evaluation": {"method": "heuristic", "judge_mode": judge_mode, "evaluation_id": "e1", "status": "pending"},
            "execution_details": {
                "queries": [question], "provider": "openrouter", "model": "gen", "usage": {"input_tokens": 900},
                "retrieved": 12, "reranked_to": 5, "best_rerank_score": 0.97, "history_messages": 2, "streamed": True,
                "finish_reason": "stop", "truncated": False, "reasoning_tokens": 120,
                "timings_ms": {"llm_ms": 800, "llm_first_token_ms": 150, "total_ms": 1200},
            },
        }

    def get_evaluation(self, evaluation_id):
        if self.evaluation_status == "pending":
            self.evaluation_status = "done"  # finished on the next poll
            return {"evaluation_id": evaluation_id, "status": "pending"}
        return {"evaluation_id": evaluation_id, "status": "done", "result": JUDGE_RESULT}

    def ingest_file(self, path, source_name=None, force=False):
        self.ingested.append((path, source_name, force))
        return {"status": "ingested", "pages": 3, "parent_chunks": 2, "child_chunks": 5, "ocr_images": 1, "seconds": 1.5}

    def ingest_url(self, url, force=False):
        return {"status": "failed", "error": "404"}

    def list_documents(self):
        return list(self.docs)

    def delete_document(self, doc_id):
        before = len(self.docs)
        self.docs = [d for d in self.docs if d["doc_id"] != doc_id]
        self.deleted.append(doc_id)
        return len(self.docs) < before

    def list_evaluations(self, limit=50):
        return {"summary": {"total": 1, "judged": 1, "pass_rate": 0.0}, "items": []}

    def llm_roles(self):
        return {
            "generator": {"available": True, "provider": "openrouter", "model": "gen"},
            "judge": {"available": True, "provider": "openrouter", "model": "judge-x", "separate_from_generator": True},
            "query_rewriter": {"enabled": True, "provider": "openrouter", "model": "gen"},
        }

    def llm_providers(self):
        return {"providers": [], "fallbacks": []}

    def get_status(self):
        return {"status": "operational", "vector_db": {"documents": len(self.docs)}}


@pytest.fixture
def handlers(monkeypatch):
    monkeypatch.setattr(web_ui, "JUDGE_POLL_S", 0.01)
    monkeypatch.setattr(web_ui, "STREAM_UPDATE_S", 0.0)
    fake = FakePipeline()
    return UIHandlers(lambda: fake), fake


def test_helpers():
    assert message_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "ab"
    assert strip_sources("Answer.\n\n---\n\n## Sources Referenced\n- x") == "Answer."
    assert "empty" in knowledge_base_summary([])
    assert knowledge_base_summary(FakePipeline().docs).startswith("**2 document(s)** · 14 child chunks · 3 pages")


def test_conversation_and_async_judge_details(handlers):
    h, fake = handlers
    history = [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello\n\n---\n\n## Sources Referenced\n- a"}]},
    ]
    steps, shown = [], []
    for step in h.respond("How many leave days?", history, "openrouter", "gen", "async", {}):
        steps.append(step)
        shown.append(step[1][-1]["content"])  # what the chat displays at this step
    # placeholder, 2 status updates, 3 streamed tokens, final answer
    assert shown[:6] == [
        "_Searching the knowledge base…_", "_Searching the knowledge base…_", "_Generating the answer…_",
        "Employees  ▌", "Employees get  ▌", "Employees get 15 days. ▌",
    ]
    msg, chat, details_json, state, responses = steps[-1]
    assert msg == "" and chat[-1]["content"].startswith("Employees get 15 days.\n\n---")  # final = formatted answer
    assert details_json is state and details_json["response_id"] == "r1"
    assert responses == {3: details_json}  # assistant message index -> details (for feedback)
    assert details_json["generator"] == {
        "provider": "openrouter", "model": "gen", "latency_ms": 800, "time_to_first_token_ms": 150, "streamed": True,
        "finish_reason": "stop", "truncated": False, "reasoning_tokens": 120,
        "token_usage": {"input_tokens": 900}, "confidence": 0.91, "conversation_turns_used": 1,
    }
    assert details_json["retrieval"]["best_rerank_score"] == 0.97
    assert details_json["judge"]["status"] == "pending"
    assert fake.queries[0]["history"][1]["content"] == "Hello"  # sources footer stripped from history

    updated, new_state, evaluations = h.poll_judgment(state)
    assert updated["judge"]["status"] == "done" and updated["judge"]["result"]["verdict"] == "fail"
    assert updated["quality"]["method"] == "llm_judge"
    assert updated["quality"]["overall_quality_score"] == round(0.5 * 0.25 + 0.3 * 1.0 + 0.2 * 0.5, 4)
    assert evaluations["summary"]["judged"] == 1


def test_poll_without_pending_judgment_is_noop(handlers):
    h, _ = handlers
    assert all(isinstance(x, dict) and x.get("__type__") == "update" for x in h.poll_judgment({"judge": {"status": "off"}}))


def test_config_error_is_shown_in_chat(handlers):
    h, _ = handlers
    *_, last = list(h.respond("question", [], "bad", "x", "off"))
    assert "LLM configuration error" in last[1][-1]["content"] and last[2]["status"] == "error"


def test_empty_message_does_nothing(handlers):
    h, fake = handlers
    assert len(list(h.respond("   ", [], "openrouter", "gen", "off"))) == 1 and not fake.queries


def _like(index, liked):
    return gr.LikeData(None, {"index": index, "value": ["answer"], "liked": liked})


def test_feedback_thumbs_and_flags(handlers):
    h, fake = handlers
    *_, (_, chat, details, _, responses) = list(h.respond("How many leave days?", [], "openrouter", "gen", "async", {}))
    index = len(chat) - 1
    summary = h.on_feedback(responses, _like(index, True))
    assert fake.feedback[-1]["rating"] == "up" and fake.feedback[-1]["response_id"] == "r1"
    assert fake.feedback[-1]["extra"]["evaluation_id"] == "e1" and fake.feedback[-1]["source"] == "ui"
    assert summary["summary"]["ratings"] == 1
    h.on_feedback(responses, _like(index, False))
    assert fake.feedback[-1]["rating"] == "down" and fake.feedback[-1]["reason"] is None
    h.on_feedback(responses, _like([index, 0], "Wrong sources"))  # flag option -> down with a reason
    assert fake.feedback[-1]["rating"] == "down" and fake.feedback[-1]["reason"] == "Wrong sources"
    h.on_feedback(responses, _like(index, ""))  # un-selected
    assert fake.feedback[-1]["rating"] == "cleared"


def test_feedback_on_unknown_message_is_ignored(handlers):
    h, fake = handlers
    assert h.on_feedback({}, _like(0, True))["__type__"] == "update" and not fake.feedback


def test_ingest_files_and_url(handlers):
    h, fake = handlers
    status, table, kb, selector, summary = list(h.ingest(["/tmp/gradio/abc/handbook.docx"], "https://example.com/x", True))[-1]
    assert "1/2 processed successfully" in status and "1 failed" in status
    assert list(table["Status"]) == ["Ingested", "Failed"]
    assert fake.ingested == [("/tmp/gradio/abc/handbook.docx", "handbook.docx", True)]
    assert list(kb["Title"]) == ["Handbook", "Policy"]
    assert selector["choices"][0][1] == "d1" and "2 document(s)" in summary


def test_delete_multiple_and_stale_selection(handlers):
    h, fake = handlers
    kb, selector, summary, message = h.delete_documents(["d1", "gone-id"])
    assert fake.deleted == ["d1"]  # unknown id never reaches the store
    assert "Deleted 1 document(s): handbook.docx" in message and "no longer exist" in message
    assert list(kb["Source"]) == ["policy.pdf"] and selector["value"] == []
    kb, _, summary, _ = h.delete_documents("d2")  # single value also accepted
    assert kb.empty and "empty" in summary


def test_delete_with_nothing_selected(handlers):
    h, fake = handlers
    *_, message = h.delete_documents([])
    assert not fake.deleted


def test_delete_selector_accepts_ids_it_does_not_know():
    # Regression: a selection from a tab opened before a server restart must not be rejected by Gradio
    dropdown = gr.Dropdown(choices=[], value=[], multiselect=True, allow_custom_value=True)
    assert dropdown.preprocess(["07b93597-c7fb-5a47-bd43-9e113685f65f"]) == ["07b93597-c7fb-5a47-bd43-9e113685f65f"]


def test_export_details_writes_json(handlers):
    h, _ = handlers
    details = list(h.respond("How many leave days?", [], "openrouter", "gen", "async"))[-1][2]
    path = h.export_details(details, "openrouter", "gen", "async")
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    assert data["last_response"]["question"] == "How many leave days?"
    assert data["llm"]["roles"]["judge"]["model"] == "judge-x"
    assert data["llm"]["session_settings"]["judge_mode"] == "async"
    assert data["system"]["status"] == "operational"
    assert data["feedback"]["summary"]["ratings"] == 0


def test_on_load_and_blocks_build(handlers, monkeypatch, settings_override):
    h, _ = handlers
    settings_override(LLM_PROVIDER="openrouter", OPENROUTER_API_KEY="k", OLLAMA_MODEL="")
    assert web_ui.ui_providers() == ["openrouter"]  # local Ollama hidden unless selected in .env
    monkeypatch.setattr(web_ui, "list_models", lambda provider, refresh=False: ["gen", "other"])
    model_update, kb, selector, summary, llm, evaluations, feedback, system = h.on_load(None, None, "async")
    assert model_update["choices"] == ["gen", "other"]
    assert llm["roles"]["generator"]["model"] == "gen" and llm["session_settings"]["generator_model"] == "gen"
    assert isinstance(kb, pd.DataFrame) and system["status"] == "operational" and feedback["summary"]["ratings"] == 0
    assert build_ui(lambda: None) is not None



def test_local_only_ui_offers_only_local_providers(settings_override):
    settings_override(LLM_PROVIDER="ollama", OPENROUTER_API_KEY="k", OLLAMA_MODEL="", LLM_LOCAL_ONLY=True)
    assert web_ui.ui_providers() == ["ollama"]
    assert web_ui.default_provider() == "ollama"
    settings_override(LLM_LOCAL_ONLY=False)
    assert web_ui.ui_providers() == ["ollama", "openrouter"]


def test_judge_controls_hidden_when_judge_is_off(settings_override):
    settings_override(JUDGE_ENABLED=False, JUDGE_MODE="async")
    demo = build_ui(lambda: None)
    radios = [c for c in demo.blocks.values() if getattr(c, "label", None) == "LLM-as-judge mode"]
    assert radios and radios[0].visible is False and radios[0].value == "off"
