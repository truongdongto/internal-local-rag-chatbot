"""Gradio web UI for the RAG chatbot (mounted on the FastAPI app at UI_PATH, default /ui).

Tabs:
- Conversation : chat between the user and the generator LLM (answers are streamed;
                 rate each answer with 👍 / 👎 or a flag describing what was wrong)
- Documents    : upload & process files / URLs, browse and delete the knowledge base
- Details      : JSON views of the last response (retrieval, generator, judge, timings),
                 LLM configuration, evaluations, user feedback and system status;
                 generation settings; export as a .json file

The UI calls the in-process ChatbotPipeline directly (no HTTP hop).
"""

from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
import json
import logging
import os
import tempfile
import time

import gradio as gr
import pandas as pd

from config import settings
from pipeline.ingestion.formats import supported_extensions
from pipeline.llm_generation import strip_sources
from pipeline.llm_providers import PROVIDERS, LLMConfigError, is_local_provider, list_models, normalize_provider

logger = logging.getLogger(__name__)

JUDGE_POLL_S = 1.5
JUDGE_WAIT_S = 300
STREAM_UPDATE_S = 0.05  # minimum delay between two chat refreshes while tokens stream in
HISTORY_MESSAGES = 20  # previous chat messages sent with a question (the pipeline trims to CHAT_HISTORY_*)

# Thumbs map to up/down; the other options appear under a flag icon and count as 👎 with that reason
FEEDBACK_OPTIONS = ("Like", "Dislike", "Incorrect", "Incomplete", "Missed information", "Wrong sources")

INGEST_HEADERS = ["Document", "Status", "Pages", "Parent chunks", "Child chunks", "OCR images", "Seconds", "Error"]
DOC_HEADERS = ["Title", "Source", "Type", "Pages", "Child chunks", "Ingested at", "doc_id"]
STATUS_LABELS = {
    "ingested": "Ingested",
    "unchanged": "Unchanged (skipped)",
    "empty": "No text extracted",
    "failed": "Failed",
}


# ------------------------------------------------------------------ helpers
def message_text(content: Any) -> str:
    """Gradio 6 chat messages carry content as a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text") or "")
    if isinstance(content, (list, tuple)):
        return "".join(message_text(part) for part in content)
    return str(content or "")


def ui_providers() -> List[str]:
    """Configured providers; local Ollama is listed only when explicitly selected in .env.
    With LLM_LOCAL_ONLY=true, external API providers are not offered."""
    names = []
    for name, spec in PROVIDERS.items():
        if not spec.is_configured():
            continue
        if settings.LLM_LOCAL_ONLY and not is_local_provider(name):
            continue
        if name == "ollama" and not (settings.OLLAMA_MODEL or settings.LLM_PROVIDER == "ollama"):
            continue
        names.append(name)
    return names


def default_provider() -> Optional[str]:
    providers = ui_providers()
    try:
        name = normalize_provider(None)
    except LLMConfigError:
        name = None
    return name if name in providers else (providers[0] if providers else None)


def documents_frame(documents: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = [
        [
            d.get("title"), d.get("source"), d.get("file_type"), d.get("num_pages") or "",
            d.get("num_children"), (d.get("ingested_at") or "").replace("T", " ")[:19], d.get("doc_id"),
        ]
        for d in documents
    ]
    return pd.DataFrame(rows, columns=DOC_HEADERS)


def document_choices(documents: List[Dict[str, Any]]) -> List[tuple]:
    return [(f"{d.get('title') or d.get('source')}  ({d.get('source')})", d["doc_id"]) for d in documents]


def knowledge_base_summary(documents: List[Dict[str, Any]]) -> str:
    if not documents:
        return "**Knowledge base is empty.** Upload documents above to get started."
    chunks = sum(int(d.get("num_children") or 0) for d in documents)
    pages = sum(int(d.get("num_pages") or 0) for d in documents)
    return f"**{len(documents)} document(s)** · {chunks} child chunks · {pages} pages"


def response_details(question: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """Everything about one answer, for the Details tab / JSON export."""
    details = result.get("execution_details") or {}
    timings = details.get("timings_ms") or {}
    return {
        "status": "error" if details.get("stage") in ("error", "generation") and details.get("error") else "completed",
        "response_id": result.get("response_id"),
        "asked_at": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "rewritten_queries": details.get("queries"),
        "answer": result.get("answer"),
        "sources": result.get("sources"),
        "generator": {
            "provider": details.get("provider"),
            "model": details.get("model"),
            "latency_ms": timings.get("llm_ms"),
            "time_to_first_token_ms": timings.get("llm_first_token_ms"),
            "streamed": details.get("streamed"),
            "finish_reason": details.get("finish_reason"),
            "truncated": details.get("truncated"),
            "reasoning_tokens": details.get("reasoning_tokens"),
            "token_usage": details.get("usage"),
            "confidence": result.get("confidence"),
            "conversation_turns_used": (details.get("history_messages") or 0) // 2,
        },
        "judge": result.get("evaluation"),
        "quality": {
            "overall_quality_score": result.get("overall_quality_score"),
            "metrics": result.get("quality_metrics"),
            "issues": details.get("evaluation_issues"),
        },
        "retrieval": {
            "candidates": details.get("retrieved"),
            "reranked_to": details.get("reranked_to"),
            "best_rerank_score": details.get("best_rerank_score"),
            "context_blocks": result.get("contexts"),
        },
        "timings_ms": timings,
        "stage": details.get("stage"),
        "error_type": details.get("error_type"),
        "error": details.get("error"),
    }


# ---------------------------------------------------------------- handlers
class UIHandlers:
    """Event handlers (kept outside the layout so they can be unit-tested)."""

    def __init__(self, get_pipeline: Callable[[], Any]):
        self.get_pipeline = get_pipeline

    def need_pipeline(self):
        p = self.get_pipeline()
        if p is None:
            raise gr.Error("The pipeline is not ready (see the server log).")
        return p

    # ---------------- conversation
    def respond(self, message, history, provider, model, judge_mode, responses=None):
        """Stream the answer into the chat.

        Yields (textbox, chat history, last-response JSON, last-response state, per-message responses).
        `responses` maps the index of each assistant message to its details (used by feedback).
        """
        message = (message or "").strip()
        history = list(history or [])
        responses = dict(responses or {})
        if not message:
            yield "", history, gr.update(), gr.update(), responses
            return
        prior = [
            {"role": m.get("role"), "content": strip_sources(message_text(m.get("content")))}
            for m in history
            if m.get("role") in ("user", "assistant")
        ][-HISTORY_MESSAGES:]
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": "_Searching the knowledge base…_"},
        ]
        index = len(history) - 1
        yield "", history, {"status": "running", "question": message}, gr.update(), responses

        p = self.get_pipeline()
        if p is None:
            history[index] = {"role": "assistant", "content": "⚠️ The pipeline is not ready (see the server log)."}
            yield "", history, {"status": "error", "error": "pipeline not ready"}, None, responses
            return
        try:
            events = p.query_stream(
                message,
                conversation_history=prior or None,
                provider=provider or None,
                model=model or None,
                judge_mode=judge_mode,
            )
        except (LLMConfigError, ValueError) as e:
            history[index] = {"role": "assistant", "content": f"⚠️ LLM configuration error: {e}"}
            yield "", history, {"status": "error", "question": message, "error": str(e)}, None, responses
            return

        streamed, result, last_refresh = "", None, 0.0
        for event in events:
            kind = event.get("type")
            if kind == "token":
                streamed += event["text"]
                now = time.monotonic()
                if now - last_refresh >= STREAM_UPDATE_S:
                    last_refresh = now
                    history[index] = {"role": "assistant", "content": streamed + " ▌"}
                    yield "", history, gr.update(), gr.update(), responses
            elif kind == "status":
                note = f"_{event.get('message')}_"
                history[index] = {"role": "assistant", "content": f"{streamed}\n\n{note}" if streamed else note}
                yield "", history, {"status": "running", "stage": event.get("stage"), "question": message}, gr.update(), responses
            elif kind == "final":
                result = event["result"]

        if result is None:
            history[index] = {"role": "assistant", "content": "⚠️ The answer stream ended unexpectedly."}
            yield "", history, {"status": "error", "question": message, "error": "no final result"}, None, responses
            return
        history[index] = {"role": "assistant", "content": result["answer"]}
        details = response_details(message, result)
        responses[index] = details
        yield "", history, details, details, responses

    def on_feedback(self, responses, like_data: gr.LikeData):
        """👍 / 👎 / flag on an assistant message -> feedback log. Returns the feedback JSON for Details."""
        index = like_data.index[0] if isinstance(like_data.index, (list, tuple)) else like_data.index
        liked = like_data.liked
        if liked is True:
            rating, reason = "up", None
        elif liked is False:
            rating, reason = "down", None
        elif isinstance(liked, str) and liked:
            rating, reason = "down", liked  # flag options describe a problem
        else:
            rating, reason = "cleared", None  # the user un-selected their rating
        details = (responses or {}).get(index)
        if not details or not details.get("question"):
            gr.Warning("This message cannot be rated (it is not an answer from this session).")
            return gr.update()
        p = self.need_pipeline()
        generator = details.get("generator") or {}
        try:
            p.submit_feedback(
                rating,
                response_id=details.get("response_id"),
                reason=reason,
                question=details.get("question"),
                answer=details.get("answer"),
                extra={
                    "provider": generator.get("provider"),
                    "model": generator.get("model"),
                    "sources": details.get("sources"),
                    "evaluation_id": (details.get("judge") or {}).get("evaluation_id"),
                },
                source="ui",
            )
        except Exception as e:  # never break the chat because of feedback
            logger.warning(f"Feedback not saved: {e}")
            gr.Warning(f"Feedback not saved: {e}")
            return gr.update()
        if rating != "cleared":
            gr.Info("Thanks for your feedback!" if rating == "up" else f"Feedback saved{f': {reason}' if reason else ''}. Thank you!")
        return p.list_feedback(50)

    def poll_judgment(self, details):
        """After `respond`: wait for a background (async) judgment and merge it into the details."""
        judge = (details or {}).get("judge") or {}
        evaluation_id = judge.get("evaluation_id")
        p = self.get_pipeline()
        if not evaluation_id or judge.get("status") != "pending" or p is None:
            return gr.update(), gr.update(), gr.update()
        deadline = time.time() + JUDGE_WAIT_S
        record = None
        while time.time() < deadline:
            record = p.get_evaluation(evaluation_id)
            if record and record.get("status") != "pending":
                break
            time.sleep(JUDGE_POLL_S)
        updated = dict(details)
        if record and record.get("status") != "pending":
            updated["judge"] = {**judge, "status": record["status"], "result": record.get("result"), "error": record.get("error")}
            result = record.get("result")
            if result:
                updated["quality"] = {
                    **(details.get("quality") or {}),
                    "overall_quality_score": round(
                        0.5 * result["faithfulness"] + 0.3 * result["answer_relevance"] + 0.2 * result["completeness"], 4
                    ),
                    "method": "llm_judge",
                }
        else:
            updated["judge"] = {**judge, "status": "pending", "note": f"judge did not finish within {JUDGE_WAIT_S}s"}
        return updated, updated, p.list_evaluations(50)

    # ---------------- settings
    def on_provider_change(self, provider):
        models = list_models(provider) if provider else []
        return gr.update(choices=models, value=models[0] if models else None)

    def refresh_models(self, provider):
        models = list_models(provider, refresh=True) if provider else []
        return gr.update(choices=models, value=models[0] if models else None)

    # ---------------- documents
    def _knowledge_base(self, p):
        documents = p.list_documents()
        return (
            documents_frame(documents),
            gr.update(choices=document_choices(documents), value=[]),
            knowledge_base_summary(documents),
        )

    def ingest(self, files, url, force):
        """Yields (status, results table, knowledge-base table, delete selector, knowledge-base summary)."""
        p = self.need_pipeline()
        targets = [("file", f) for f in (files or [])]
        if url and url.strip():
            targets.append(("url", url.strip()))
        rows: List[List[Any]] = []
        if not targets:
            yield "Select at least one file or enter a URL.", pd.DataFrame(rows, columns=INGEST_HEADERS), gr.update(), gr.update(), gr.update()
            return
        for i, (kind, target) in enumerate(targets, 1):
            name = os.path.basename(target) if kind == "file" else target
            yield (
                f"⏳ Processing **{name}** ({i}/{len(targets)})… scanned PDFs / OCR can take a few minutes.",
                pd.DataFrame(rows, columns=INGEST_HEADERS), gr.update(), gr.update(), gr.update(),
            )
            result = p.ingest_file(target, source_name=name, force=force) if kind == "file" else p.ingest_url(target, force=force)
            rows.append([
                name, STATUS_LABELS.get(result.get("status"), result.get("status")), result.get("pages") or "",
                result.get("parent_chunks", 0), result.get("child_chunks", 0), result.get("ocr_images", 0),
                result.get("seconds"), result.get("error", ""),
            ])
        failed = sum(1 for row in rows if row[1] == STATUS_LABELS["failed"])
        status = f"✅ Done: {len(targets) - failed}/{len(targets)} processed successfully." + (f" ⚠️ {failed} failed." if failed else "")
        yield (status, pd.DataFrame(rows, columns=INGEST_HEADERS), *self._knowledge_base(p))

    def refresh_documents(self):
        return self._knowledge_base(self.need_pipeline())

    def delete_documents(self, doc_ids):
        """Delete the selected documents. Ids are checked against the store, so a stale
        selection (e.g. a browser tab opened before a server restart) cannot break it."""
        p = self.need_pipeline()
        if isinstance(doc_ids, str):
            doc_ids = [doc_ids]
        doc_ids = [d for d in (doc_ids or []) if d]
        if not doc_ids:
            gr.Warning("Select at least one document to delete.")
            return (*self._knowledge_base(p), gr.update())
        known = {d["doc_id"]: d for d in p.list_documents()}
        deleted, missing = [], []
        for doc_id in doc_ids:
            if doc_id in known and p.delete_document(doc_id):
                deleted.append(known[doc_id].get("source") or doc_id)
            else:
                missing.append(doc_id)
        message = f"🗑️ Deleted {len(deleted)} document(s): {', '.join(deleted)}" if deleted else "Nothing was deleted."
        if missing:
            message += f" · {len(missing)} selected document(s) no longer exist (list refreshed)."
            gr.Warning("Some selected documents no longer exist; the list has been refreshed.")
        return (*self._knowledge_base(p), message)

    # ---------------- details
    def refresh_details(self, provider, model, judge_mode):
        p = self.need_pipeline()
        return self._llm_info(p, provider, model, judge_mode), p.list_evaluations(50), p.list_feedback(50), p.get_status()

    @staticmethod
    def _llm_info(p, provider, model, judge_mode) -> Dict[str, Any]:
        return {
            "session_settings": {"generator_provider": provider, "generator_model": model, "judge_mode": judge_mode},
            "roles": p.llm_roles(),
            "providers": p.llm_providers(),
        }

    def export_details(self, last_details, provider, model, judge_mode):
        p = self.need_pipeline()
        payload = {
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "last_response": last_details,
            "llm": self._llm_info(p, provider, model, judge_mode),
            "evaluations": p.list_evaluations(200),
            "feedback": p.list_feedback(200),
            "system": p.get_status(),
        }
        path = os.path.join(tempfile.gettempdir(), f"rag_details_{datetime.now():%Y%m%d_%H%M%S}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
        return path

    def on_load(self, provider, model, judge_mode):
        provider = provider or default_provider()
        models = list_models(provider) if provider else []
        model_update = gr.update(choices=models, value=models[0] if models else None)
        p = self.get_pipeline()
        if p is None:
            empty = pd.DataFrame(columns=DOC_HEADERS)
            return model_update, empty, gr.update(choices=[], value=[]), "⚠️ The pipeline is not ready.", {}, {}, {}, {}
        selected_model = models[0] if models else model
        return (
            model_update,
            *self._knowledge_base(p),
            self._llm_info(p, provider, selected_model, judge_mode),
            p.list_evaluations(50),
            p.list_feedback(50),
            p.get_status(),
        )


# ---------------------------------------------------------------------- UI
def build_ui(get_pipeline: Callable[[], Any]) -> gr.Blocks:
    h = UIHandlers(get_pipeline)
    extensions = supported_extensions()

    # analytics off: the UI sends no usage data to Gradio's servers (everything stays local)
    with gr.Blocks(title="Internal Knowledge Chatbot", analytics_enabled=False) as demo:
        gr.Markdown("# Internal Knowledge Chatbot (RAG)")
        last_details = gr.State(None)
        responses = gr.State({})  # assistant message index -> answer details (for feedback)

        # ------------------------------------------------ Conversation
        with gr.Tab("Conversation"):
            chatbot = gr.Chatbot(label="Conversation", height=620, feedback_options=FEEDBACK_OPTIONS)
            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Ask a question about the documents in the knowledge base…",
                    show_label=False, scale=8, lines=1, autofocus=True,
                )
                send = gr.Button("Send", variant="primary", scale=1)
                clear = gr.Button("Clear", scale=1)

        # ------------------------------------------------ Documents
        with gr.Tab("Documents"):
            with gr.Row():
                with gr.Column(scale=2):
                    files = gr.File(label=f"Upload documents ({', '.join(extensions)})", file_count="multiple", file_types=extensions)
                    url = gr.Textbox(label="Or a web page / document URL", placeholder="https://…")
                    force = gr.Checkbox(label="Re-process even if the document is unchanged", value=False)
                    ingest_btn = gr.Button("Process documents", variant="primary")
                with gr.Column(scale=3):
                    ingest_status = gr.Markdown()
                    ingest_table = gr.Dataframe(headers=INGEST_HEADERS, interactive=False, label="Processing results")

            gr.Markdown("## Knowledge base")
            kb_summary = gr.Markdown()
            kb_table = gr.Dataframe(headers=DOC_HEADERS, interactive=False, wrap=True)
            with gr.Row():
                delete_select = gr.Dropdown(
                    choices=[], value=[], multiselect=True, allow_custom_value=True,
                    label="Select documents to delete", scale=4,
                )
                delete_btn = gr.Button("Delete selected", variant="stop", scale=1)
                refresh_kb_btn = gr.Button("Refresh", scale=1)
            delete_status = gr.Markdown()

        # ------------------------------------------------ Details
        with gr.Tab("Details"):
            with gr.Accordion("Generation settings (this browser session)", open=False):
                with gr.Row():
                    provider_dd = gr.Dropdown(choices=ui_providers(), value=default_provider(), label="Generator provider")
                    model_dd = gr.Dropdown(choices=[], value=None, allow_custom_value=True, label="Generator model")
                    refresh_models_btn = gr.Button("Reload model list", size="sm")
                # Hidden when the judge is turned off (JUDGE_ENABLED=false)
                judge_mode = gr.Radio(
                    ["off", "async", "sync"], value=settings.JUDGE_MODE if settings.JUDGE_ENABLED else "off",
                    label="LLM-as-judge mode", visible=settings.JUDGE_ENABLED,
                    info="async: answer first, score later · sync: score before answering · off: no judge",
                )
            with gr.Row():
                refresh_details_btn = gr.Button("Refresh")
                export_btn = gr.Button("Export all details as JSON")
            export_file = gr.File(label="Exported JSON", interactive=False)
            last_json = gr.JSON(label="Last response: question, rewritten queries, retrieval, generator, judge, timings")
            with gr.Row():
                llm_json = gr.JSON(label="LLM configuration (generator / judge / query rewriter / providers)")
                eval_json = gr.JSON(label="LLM-as-judge evaluations (summary + recent)", visible=settings.JUDGE_ENABLED)
            feedback_json = gr.JSON(label="User feedback 👍/👎 (satisfaction, reasons, agreement with the LLM judge)")
            system_json = gr.JSON(label="System status (vector DB, pipeline components)")

        # ------------------------------------------------ events
        for trigger in (msg.submit, send.click):
            trigger(
                h.respond, [msg, chatbot, provider_dd, model_dd, judge_mode, responses],
                [msg, chatbot, last_json, last_details, responses],
                concurrency_limit=4,
            ).then(h.poll_judgment, [last_details], [last_json, last_details, eval_json], concurrency_limit=None)
        chatbot.like(h.on_feedback, [responses], [feedback_json])
        clear.click(lambda: ([], "", {}), None, [chatbot, msg, responses])

        kb_outputs = [kb_table, delete_select, kb_summary]
        ingest_btn.click(h.ingest, [files, url, force], [ingest_status, ingest_table, *kb_outputs], concurrency_limit=1)
        refresh_kb_btn.click(h.refresh_documents, None, kb_outputs)
        delete_btn.click(h.delete_documents, [delete_select], [*kb_outputs, delete_status])

        provider_dd.change(h.on_provider_change, [provider_dd], [model_dd])
        refresh_models_btn.click(h.refresh_models, [provider_dd], [model_dd])
        refresh_details_btn.click(
            h.refresh_details, [provider_dd, model_dd, judge_mode], [llm_json, eval_json, feedback_json, system_json]
        )
        export_btn.click(h.export_details, [last_details, provider_dd, model_dd, judge_mode], [export_file])

        demo.load(
            h.on_load, [provider_dd, model_dd, judge_mode],
            [model_dd, *kb_outputs, llm_json, eval_json, feedback_json, system_json],
        )
    return demo
