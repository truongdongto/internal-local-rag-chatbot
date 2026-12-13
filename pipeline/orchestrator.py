"""Main Pipeline Orchestrator - ingestion + query pipeline."""

from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple
import logging
import os
import random
import threading
import time
import uuid

from config import settings
from pipeline.chunking import DocumentChunker
from pipeline.embeddings import EmbeddingService
from pipeline.feedback import FeedbackStore
from pipeline.guardrails import AuditLog, InputGuardrails, OutputGuardrails, ResponseEvaluator
from pipeline.ingestion.converter import DocumentConverterService
from pipeline.ingestion.formats import supported_extensions
from pipeline.ingestion.service import IngestionService, JobManager
from pipeline.judge import JudgeRunner, LLMJudge
from pipeline.llm_generation import (
    LLMGenerator,
    PromptConstructor,
    ResponsePostProcessor,
    describe_llm_error,
    detect_language,
    no_answer_message,
    strip_sources,
)
from pipeline.llm_providers import available_providers, check_ollama_model, ollama_preload, resolve_model
from pipeline.retrieval import ContextBuilder, HybridRetriever, QueryOptimizer, Reranker
from pipeline.sparse import BM25SparseEncoder
from pipeline.storage import QdrantStore

logger = logging.getLogger(__name__)


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


class ChatbotPipeline:
    """Complete end-to-end RAG pipeline."""

    def __init__(self, clear_on_startup: bool = False, start_auto_ingest: bool = True):
        # Models & storage
        self.embedder = EmbeddingService()
        self.sparse_encoder = BM25SparseEncoder()
        self.store = QdrantStore(self.embedder.embedding_dim)

        # Ingestion
        self.converter = DocumentConverterService()
        self.chunker = DocumentChunker(self.embedder.tokenizer)
        self.ingestion = IngestionService(self.store, self.embedder, self.sparse_encoder, self.chunker, self.converter)
        self.jobs = JobManager(workers=settings.INGEST_WORKERS)

        # Retrieval & generation
        self.query_optimizer = QueryOptimizer()
        self.retriever = HybridRetriever(self.store, self.embedder, self.sparse_encoder)
        self.reranker = Reranker()
        self.context_builder = ContextBuilder(
            self.store,
            count_tokens=self.embedder.count_tokens,
            truncate_tokens=self.embedder.truncate_tokens,
            max_tokens=settings.LLM_CONTEXT_MAX_TOKENS,
            label_fn=PromptConstructor.build_citation_label,
        )
        self.llm_generator = LLMGenerator(count_tokens=self.embedder.count_tokens)
        self.post_processor = ResponsePostProcessor()

        # Guardrails
        self.input_guardrails = InputGuardrails()
        self.output_guardrails = OutputGuardrails()
        self.evaluator = ResponseEvaluator()
        self.audit_log = AuditLog()

        # LLM-as-judge (sync / background); results also go to the audit log
        self.judge = LLMJudge(truncate_tokens=self.embedder.truncate_tokens)
        self.judge_runner = JudgeRunner(self.judge, on_result=self.audit_log.log_judgment)
        self._log_llm_roles()
        self._check_local_llm()

        # User feedback (👍/👎) + recent answers it can refer to (by response_id)
        self.feedback = FeedbackStore()
        self._responses: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._responses_lock = threading.Lock()

        if clear_on_startup:
            self.clear_vector_db()
        if start_auto_ingest and settings.AUTO_INGEST_ON_START:
            self.start_auto_ingest()
        logger.info("ChatBot pipeline initialized")

    # ======================================================== INGESTION
    def start_auto_ingest(self) -> List[str]:
        """Queue background ingestion of INGEST_PATHS / INGEST_URLS (unchanged files are skipped)."""
        targets = settings.auto_ingest_paths + settings.auto_ingest_urls
        job_ids = []
        for target in targets:
            if not target.startswith(("http://", "https://")) and not os.path.exists(os.path.expanduser(target)):
                logger.warning(f"Auto-ingest target not found: {target}")
                continue
            job_ids.append(self.jobs.submit(f"auto-ingest {target}", lambda t=target: self.ingestion.ingest_target(t)))
        if job_ids:
            logger.info(f"Auto-ingest queued {len(job_ids)} job(s)")
        return job_ids

    def ingest_file(self, file_path: str, source_name: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
        return self.ingestion.ingest_file(file_path, source_name=source_name, force=force)

    def ingest_url(self, url: str, force: bool = False) -> Dict[str, Any]:
        return self.ingestion.ingest_url(url, force=force)

    def ingest_target(self, target: str, force: bool = False) -> List[Dict[str, Any]]:
        return self.ingestion.ingest_target(target, force=force)

    # Backward-compatible helpers (return the number of child chunks)
    def ingest_pdf(self, file_path: str) -> int:
        return self.ingest_file(file_path).get("child_chunks", 0)

    def ingest_word(self, file_path: str) -> int:
        return self.ingest_file(file_path).get("child_chunks", 0)

    def ingest_html(self, source: str, from_url: bool = False) -> int:
        result = self.ingest_url(source) if from_url else self.ingest_file(source)
        return result.get("child_chunks", 0)

    # ============================================================ QUERY
    def _no_answer(self, question: str, stage: str, details: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "answer": no_answer_message(question),
            "sources": [],
            "confidence": 0.0,
            "quality_metrics": {"num_sources_used": 0, "is_no_info_response": True},
            "overall_quality_score": 0.0,
            "execution_details": {"stage": stage, **details},
        }

    @staticmethod
    def _status(stage: str, message: str) -> Dict[str, Any]:
        return {"type": "status", "stage": stage, "message": message}

    @staticmethod
    def _contexts(context_blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "label": b.get("label"),
                "source": (b.get("metadata") or {}).get("source"),
                "page_start": (b.get("metadata") or {}).get("page_start"),
                "page_end": (b.get("metadata") or {}).get("page_end"),
                "score": round(float(b.get("score", 0.0)), 4),
                "text": b.get("text", "")[:1500],
            }
            for b in context_blocks
        ]

    @staticmethod
    def _resolve_request(provider: Optional[str], model: Optional[str], judge_mode: Optional[str]) -> Tuple[str, str, str]:
        provider_name, model_name = resolve_model(provider, model)
        judge_mode = (judge_mode or settings.JUDGE_MODE or "off").lower()
        if judge_mode not in ("off", "async", "sync"):
            raise ValueError(f"Invalid judge_mode '{judge_mode}' (off | async | sync)")
        if not settings.JUDGE_ENABLED:  # turned off: per-request judge_mode is ignored
            judge_mode = "off"
        return provider_name, model_name, judge_mode

    def query(
        self,
        user_question: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        user_id: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        judge_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Full query pipeline, answer returned at once. Raises LLMConfigError for an invalid provider/model.

        conversation_history: previous {"role", "content"} messages (oldest first); used to rewrite
        follow-up questions and given to the generator as conversation memory.
        judge_mode overrides JUDGE_MODE for this request: off | async | sync.
        """
        result: Dict[str, Any] = {}
        events = self.query_stream(
            user_question, conversation_history, user_id, provider, model, judge_mode, stream_tokens=False
        )
        for event in events:
            if event["type"] == "final":
                result = event["result"]
        return result

    def query_stream(
        self,
        user_question: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        user_id: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        judge_mode: Optional[str] = None,
        stream_tokens: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        """Validate the request now (raises LLMConfigError / ValueError), then return an event iterator:

        {"type": "status", "stage": ..., "message": ...}   progress (retrieval, rerank, generation, judge)
        {"type": "token", "text": ...}                      answer text as the LLM generates it
        {"type": "final", "result": {...}}                  always last: the dict query() returns

        The final answer is post-processed (output guardrails, sources list), so a client
        should display it in place of the concatenated tokens.
        """
        provider_name, model_name, judge_mode = self._resolve_request(provider, model, judge_mode)
        return self._query_events(
            user_question, conversation_history, user_id, provider_name, model_name, judge_mode, stream_tokens
        )

    def _query_events(
        self,
        user_question: str,
        conversation_history: Optional[List[Dict[str, str]]],
        user_id: Optional[str],
        provider_name: str,
        model_name: str,
        judge_mode: str,
        stream_tokens: bool,
    ) -> Iterator[Dict[str, Any]]:
        response_id = uuid.uuid4().hex[:16]
        total_started = time.perf_counter()
        timings: Dict[str, float] = {}

        def final(result: Dict[str, Any]) -> Dict[str, Any]:
            return self._finalize(response_id, user_question, user_id, result)

        try:
            # ----- Input guardrails
            input_violations: Dict[str, Any] = {}
            sanitized_query = " ".join(user_question.split())
            if settings.ENABLE_INPUT_VALIDATION:
                is_valid, sanitized_query, input_violations = self.input_guardrails.validate(user_question)
                if not is_valid:
                    yield final({
                        "answer": "I cannot process this request. Please rephrase your question.",
                        "sources": [],
                        "confidence": 0.0,
                        "quality_metrics": {},
                        "overall_quality_score": 0.0,
                        "execution_details": {
                            "stage": "input_validation", "violations": input_violations,
                            "provider": provider_name, "model": model_name,
                        },
                    })
                    return

            # ----- Query optimization (follow-ups -> standalone question)
            yield self._status("retrieval", "Searching the knowledge base…")
            started = time.perf_counter()
            queries = self.query_optimizer.optimize(sanitized_query, conversation_history) or [sanitized_query]
            timings["rewrite_ms"] = _ms(started)
            main_query = queries[0] if len(queries) == 1 else sanitized_query

            # ----- Hybrid retrieval (dense + BM25, RRF in Qdrant)
            candidates, retrieval_timings = self.retriever.search(queries)
            timings.update(retrieval_timings)
            base_details = {"queries": queries, "provider": provider_name, "model": model_name}
            if not candidates:
                timings["total_ms"] = _ms(total_started)
                yield final(self._no_answer(sanitized_query, "retrieval", {**base_details, "retrieved": 0, "timings_ms": timings}))
                return

            # ----- Reranking + relevance gate
            yield self._status("rerank", "Ranking the most relevant passages…")
            started = time.perf_counter()
            reranked = self.reranker.rerank(candidates, top_k=settings.TOP_K_RESULTS)
            timings["rerank_ms"] = _ms(started)
            # Relevance gate on the best reranker score (the final order also uses the hybrid rank)
            best = max((c["rerank_score"] for c in reranked if c.get("rerank_score") is not None), default=None)
            if self.reranker.enabled and (best is None or best < settings.RERANK_MIN_SCORE):
                timings["total_ms"] = _ms(total_started)
                yield final(self._no_answer(
                    sanitized_query,
                    "relevance_gate",
                    {**base_details, "retrieved": len(candidates), "best_rerank_score": best, "timings_ms": timings},
                ))
                return

            # ----- Context (parents, token budget)
            started = time.perf_counter()
            context_blocks = self.context_builder.build(reranked)
            timings["context_ms"] = _ms(started)

            # ----- Generation (streamed token by token, or at once)
            yield self._status("generation", "Generating the answer…")
            started = time.perf_counter()
            generation: Optional[Dict[str, Any]] = None
            try:
                if stream_tokens:
                    for event in self.llm_generator.stream(
                        main_query, context_blocks, provider=provider_name, model=model_name, history=conversation_history
                    ):
                        if event["type"] == "token":
                            yield event
                        else:
                            generation = event["generation"]
                else:
                    generation = self.llm_generator.generate(
                        main_query, context_blocks, provider=provider_name, model=model_name, history=conversation_history
                    )
                if generation is None:
                    raise RuntimeError("The LLM stream ended without a result")
            except Exception as e:
                # Rate limits / timeouts / auth errors: tell the user what happened instead of a generic apology
                failure = describe_llm_error(e, sanitized_query, f"{provider_name}:{model_name}")
                logger.error(f"LLM generation failed ({failure['kind']}): {failure['detail']}")
                self.audit_log.log_error("LLM Error", failure["detail"], {"query": user_question, "kind": failure["kind"]})
                timings["llm_ms"] = _ms(started)
                timings["total_ms"] = _ms(total_started)
                yield final({
                    "answer": failure["message"],
                    "sources": [],
                    "contexts": self._contexts(context_blocks),
                    "confidence": 0.0,
                    "quality_metrics": {},
                    "overall_quality_score": 0.0,
                    "evaluation": {"method": "none", "judge_mode": judge_mode, "status": "skipped"},
                    "execution_details": {
                        **base_details,
                        "stage": "generation",
                        "error_type": failure["kind"],
                        "error": failure["detail"],
                        "retrieved": len(candidates),
                        "context_blocks": len(context_blocks),
                        "timings_ms": timings,
                    },
                })
                return
            timings["llm_ms"] = generation["latency_ms"]
            first_token_ms = generation["generation_metadata"].get("time_to_first_token_ms")
            if first_token_ms is not None:
                timings["llm_first_token_ms"] = first_token_ms
            response, sources = generation["response"], generation["sources"]

            # ----- Output guardrails
            output_violations: Dict[str, Any] = {}
            if settings.ENABLE_OUTPUT_FILTER:
                response, output_violations = self.output_guardrails.filter_output(response)
                if self.output_guardrails.check_prompt_injection_in_output(response):
                    output_violations["prompt_injection_in_output"] = True
            is_length_ok, response = self.output_guardrails.validate_length(response)
            if not is_length_ok:
                output_violations["response_length_exceeded"] = True

            # ----- Evaluation, formatting, audit
            evaluation = self.evaluator.evaluate(response, context_blocks, main_query)
            if judge_mode == "sync" and context_blocks:
                yield self._status("judge", "Evaluating the answer (LLM-as-judge)…")
            judgment = self._judge(judge_mode, main_query, response, context_blocks, user_id, (provider_name, model_name))
            if judgment and judgment.get("evaluation_id"):
                evaluation["evaluation_id"] = judgment["evaluation_id"]
                if judgment["status"] == "done":
                    evaluation = {**self.evaluator.apply_judge(evaluation, judgment), "evaluation_id": judgment["evaluation_id"]}
                timings["judge_ms"] = (judgment.get("result") or {}).get("latency_ms", 0.0)
            language = generation.get("language") or detect_language(main_query)
            formatted = self.post_processor.ensure_proper_formatting(response, language)
            formatted = self.post_processor.add_source_summary(formatted, sources, language)

            violations = {}
            if input_violations:
                violations["input"] = input_violations
            if output_violations:
                violations["output"] = output_violations
            self.audit_log.log_interaction(
                query=user_question,
                response=formatted,
                search_results=context_blocks,
                evaluation=evaluation,
                guardrail_violations=violations,
                user_id=user_id,
            )

            timings["total_ms"] = _ms(total_started)
            yield final({
                "answer": formatted,
                "sources": sources,
                "contexts": self._contexts(context_blocks),
                "confidence": float(generation["confidence"]),
                "quality_metrics": evaluation["quality_metrics"],
                "overall_quality_score": evaluation["overall_score"],
                "evaluation": self._public_evaluation(judge_mode, judgment, evaluation),
                "execution_details": {
                    **base_details,
                    "model": generation["model"],
                    "retrieved": len(candidates),
                    "reranked_to": len(reranked),
                    "best_rerank_score": best,
                    "context_blocks": len(context_blocks),
                    "history_messages": generation["generation_metadata"].get("history_messages", 0),
                    "streamed": bool(generation["generation_metadata"].get("streamed")),
                    "finish_reason": generation["generation_metadata"].get("finish_reason"),
                    "truncated": bool(generation["generation_metadata"].get("truncated")),
                    "reasoning_tokens": generation["generation_metadata"].get("reasoning_tokens"),
                    "usage": generation["usage"],
                    "has_input_violations": bool(input_violations),
                    "has_output_violations": bool(output_violations),
                    "evaluation_issues": evaluation.get("issues", []),
                    "timings_ms": timings,
                },
            })
        except Exception as e:
            logger.error(f"Error in query pipeline: {e}", exc_info=True)
            self.audit_log.log_error("Pipeline Error", str(e), {"query": user_question})
            yield final({
                "answer": "I apologize, but I encountered an error processing your request. Please try again.",
                "sources": [],
                "confidence": 0.0,
                "quality_metrics": {},
                "overall_quality_score": 0.0,
                "execution_details": {"stage": "error", "error": str(e), "provider": provider_name, "model": model_name},
            })

    def _finalize(self, response_id: str, question: str, user_id: Optional[str], result: Dict[str, Any]) -> Dict[str, Any]:
        """Attach the response_id and remember the answer so feedback can refer to it."""
        result["response_id"] = response_id
        details = result.get("execution_details") or {}
        record = {
            "response_id": response_id,
            "answered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "user_id": user_id,
            "question": question,
            "answer": strip_sources(result.get("answer", "")),
            "sources": result.get("sources") or [],
            "provider": details.get("provider"),
            "model": details.get("model"),
            "stage": details.get("stage") or "answered",
            "queries": details.get("queries"),
            "best_rerank_score": details.get("best_rerank_score"),
            "evaluation_id": (result.get("evaluation") or {}).get("evaluation_id"),
        }
        with self._responses_lock:
            self._responses[response_id] = record
            while len(self._responses) > settings.RESPONSE_CACHE_SIZE:
                self._responses.popitem(last=False)
        return {"type": "final", "result": result}

    # ======================================================== FEEDBACK
    def get_response(self, response_id: str) -> Optional[Dict[str, Any]]:
        with self._responses_lock:
            record = self._responses.get(response_id)
            return dict(record) if record else None

    def submit_feedback(
        self,
        rating: str,
        response_id: Optional[str] = None,
        reason: Optional[str] = None,
        comment: Optional[str] = None,
        user_id: Optional[str] = None,
        question: Optional[str] = None,
        answer: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
        source: str = "api",
    ) -> Dict[str, Any]:
        """Record a 👍 ("up") / 👎 ("down") rating (or "cleared") for an answer.

        The answer is looked up by response_id among recent responses; when it is no longer
        in memory (e.g. after a restart) question + answer (+ extra fields) must be given.
        Raises KeyError for an unknown response without question/answer, ValueError for a bad rating.
        """
        response = self.get_response(response_id) if response_id else None
        if response is None:
            if not (question and answer):
                raise KeyError(f"Unknown response_id '{response_id}': it expired, pass question and answer")
            response = {**(extra or {}), "response_id": response_id, "question": question, "answer": strip_sources(answer)}

        judge = None
        evaluation_id = response.get("evaluation_id")
        if evaluation_id:
            record = self.judge_runner.get(evaluation_id)
            if record and record.get("status") == "done":
                r = record["result"]
                judge = {k: r.get(k) for k in ("verdict", "faithfulness", "answer_relevance", "completeness", "missed_answer", "judge_model")}
        return self.feedback.add({
            **response,
            "rating": rating,
            "reason": reason,
            "comment": (comment or "").strip() or None,
            "user_id": user_id or response.get("user_id"),
            "judge": judge,
            "source": source,
        })

    def list_feedback(self, limit: int = 50) -> Dict[str, Any]:
        return self.feedback.recent(limit)

    # ====================================================== EVALUATION
    def _judge(
        self,
        mode: str,
        question: str,
        answer: str,
        context_blocks: List[Dict[str, Any]],
        user_id: Optional[str],
        generator: Tuple[str, str],
    ) -> Optional[Dict[str, Any]]:
        """Run / schedule the LLM judge for a generated answer (None when skipped)."""
        if mode == "off" or not context_blocks:
            return None
        judge_status = self.judge.status()
        if not judge_status["available"]:
            return {"status": "unavailable", "error": judge_status["reason"]}
        if settings.JUDGE_SAMPLE_RATE < 1.0 and random.random() >= settings.JUDGE_SAMPLE_RATE:
            return None
        meta = {"user_id": user_id, "provider": generator[0], "model": generator[1]}
        if mode == "sync":
            return self.judge_runner.run_sync(question, answer, context_blocks, meta)
        return self.judge_runner.submit(question, answer, context_blocks, meta)

    @staticmethod
    def _public_evaluation(mode: str, judgment: Optional[Dict[str, Any]], evaluation: Dict[str, Any]) -> Dict[str, Any]:
        info: Dict[str, Any] = {"method": evaluation.get("method", "heuristic"), "judge_mode": mode}
        if judgment:
            info.update(evaluation_id=judgment.get("evaluation_id"), status=judgment["status"])
            if judgment["status"] == "pending":
                info["status_url"] = f"/evaluations/{judgment['evaluation_id']}"
            if judgment.get("result"):
                info["judge"] = judgment["result"]
            if judgment.get("error"):
                info["error"] = judgment["error"]
        else:
            info["status"] = "skipped" if mode != "off" else ("off" if settings.JUDGE_ENABLED else "disabled")
        return info

    def get_evaluation(self, evaluation_id: str) -> Optional[Dict[str, Any]]:
        return self.judge_runner.get(evaluation_id)

    def list_evaluations(self, limit: int = 50) -> Dict[str, Any]:
        return self.judge_runner.recent(limit)

    # ========================================================== UTILITIES
    def get_status(self) -> Dict[str, Any]:
        try:
            stats = self.store.stats()
            status = "operational"
        except Exception as e:
            stats, status = {"error": str(e)}, "degraded"
        return {
            "status": status,
            "vector_db": stats,
            "components": {
                "ingestion": f"Docling + {settings.OCR_ENGINE} OCR ({','.join(settings.ocr_langs)})",
                "supported_extensions": supported_extensions(),
                "chunking": f"Hybrid structure-aware (child {settings.CHILD_MAX_TOKENS} / parent {settings.PARENT_MAX_TOKENS} tokens)",
                "embedding": f"{settings.EMBEDDING_MODEL} ({self.embedder.embedding_dim}d, {self.embedder.device})",
                "retrieval": "Qdrant hybrid: dense + BM25 sparse, RRF fusion",
                "reranking": settings.RERANKER_MODEL if self.reranker.enabled else "disabled",
                "llm_roles": self.llm_roles(),
                "guardrails": {"input": settings.ENABLE_INPUT_VALIDATION, "output": settings.ENABLE_OUTPUT_FILTER},
                "evaluation": (
                    {"llm_judge": "enabled", "judge_mode": settings.JUDGE_MODE, "sample_rate": settings.JUDGE_SAMPLE_RATE}
                    if settings.JUDGE_ENABLED
                    else {"llm_judge": "disabled (JUDGE_ENABLED=false)", "method": "heuristic"}
                ),
                "local_only": settings.LLM_LOCAL_ONLY,
                "conversation_memory": {"turns": settings.CHAT_HISTORY_TURNS, "max_tokens": settings.CHAT_HISTORY_MAX_TOKENS},
                "llm_output": {"max_tokens": settings.LLM_MAX_TOKENS, "reasoning_effort": settings.LLM_REASONING_EFFORT or "provider default"},
                "feedback_log": settings.FEEDBACK_PATH,
            },
        }

    def llm_roles(self) -> Dict[str, Any]:
        """Which LLM plays which role (generator / judge / query rewriter)."""
        roles: Dict[str, Any] = {}
        try:
            provider, model = resolve_model(None, None)
            roles["generator"] = {"available": True, "provider": provider, "model": model}
        except Exception as e:
            roles["generator"] = {"available": False, "reason": str(e)}
        generator = (roles["generator"].get("provider"), roles["generator"].get("model")) if roles["generator"]["available"] else None
        roles["judge"] = self.judge.status(generator)
        roles["query_rewriter"] = {
            "enabled": self.query_optimizer.enabled,
            "provider": self.query_optimizer.provider,
            "model": self.query_optimizer.model or (roles["generator"].get("model") if self.query_optimizer.provider == settings.LLM_PROVIDER else None),
        }
        return roles

    def _log_llm_roles(self) -> None:
        roles = self.llm_roles()
        gen, judge = roles["generator"], roles["judge"]
        logger.info(f"Generator LLM: {gen.get('provider')}:{gen.get('model')}" if gen["available"] else f"Generator LLM not configured: {gen['reason']}")
        if not judge.get("enabled", True):
            logger.info("LLM-as-judge: off (JUDGE_ENABLED=false)")
        elif not judge["available"]:
            logger.warning(f"LLM-as-judge unavailable: {judge['reason']}")
        elif judge.get("separate_from_generator") is False:
            logger.warning("Judge and generator are the SAME model: evaluations will be self-evaluations (biased)")
        else:
            logger.info(f"Judge LLM: {judge['provider']}:{judge['model']}")

    def _check_local_llm(self) -> None:
        """Local generator (Ollama): warn when it cannot work, check the prompt fits, preload the model."""
        try:
            provider, model = resolve_model(None, None)
        except Exception:
            return  # already logged by _log_llm_roles
        if provider != "ollama":
            return
        needed = (
            self.embedder.count_tokens(PromptConstructor.SYSTEM_PROMPT) + settings.LLM_CONTEXT_MAX_TOKENS
            + settings.CHAT_HISTORY_MAX_TOKENS + 500 + settings.LLM_MAX_TOKENS  # 500: question, labels, language rule
        )
        if needed > settings.OLLAMA_NUM_CTX:
            logger.warning(
                f"OLLAMA_NUM_CTX={settings.OLLAMA_NUM_CTX} may be too small: a full prompt + answer needs ~{needed} tokens "
                "and Ollama silently drops the start of the prompt (the instructions). Raise OLLAMA_NUM_CTX or lower "
                "LLM_CONTEXT_MAX_TOKENS / CHAT_HISTORY_MAX_TOKENS / LLM_MAX_TOKENS."
            )
        problem = check_ollama_model(model)
        if problem:
            logger.warning(f"Local generator not ready: {problem}")
        elif settings.OLLAMA_PRELOAD:
            threading.Thread(target=ollama_preload, args=(model,), name="ollama-preload", daemon=True).start()
            logger.info(f"Loading local model {model} into Ollama in the background")

    def llm_providers(self) -> Dict[str, Any]:
        return available_providers()

    def list_documents(self) -> List[Dict[str, Any]]:
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> bool:
        if not self.store.get_document(doc_id):
            return False
        self.store.delete_document(doc_id)
        return True

    def clear_vector_db(self) -> bool:
        try:
            self.store.clear()
            logger.info("Vector database cleared")
            return True
        except Exception as e:
            logger.error(f"Error clearing vector database: {e}")
            return False

    def shutdown(self) -> None:
        self.jobs.shutdown()
        self.judge_runner.shutdown()
