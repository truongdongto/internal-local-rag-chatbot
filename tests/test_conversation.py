"""Conversation memory, streaming generation and the streamed query pipeline (no models)."""

from collections import OrderedDict
import threading

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel, GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage

from pipeline import llm_providers
from pipeline.feedback import FeedbackStore
from pipeline.llm_generation import LLMGenerator, PromptConstructor, strip_sources
from pipeline.llm_providers import LLMConfigError

CONTEXT = [{"text": "Nhân viên được nghỉ 12 ngày phép mỗi năm.", "score": 0.9,
            "metadata": {"source": "HR.pdf", "page_start": 3}, "label": "HR.pdf · p. 3"}]
ANSWER_WITH_SOURCES = "Bạn được nghỉ 12 ngày.\n\n---\n\n## Nguồn tham khảo\n- HR.pdf · p. 3\n"


@pytest.fixture(autouse=True)
def llm_settings(settings_override):
    llm_providers._cache.clear()
    settings_override(
        LLM_PROVIDER="ollama", LLM_MODEL="m", OLLAMA_MODEL="", LLM_FALLBACK_PROVIDER="", LLM_FALLBACK_MODEL="",
        JUDGE_PROVIDER="", JUDGE_MODEL="", CHAT_HISTORY_TURNS=3, CHAT_HISTORY_MAX_TOKENS=1500,
        ENABLE_INPUT_VALIDATION=True, ENABLE_OUTPUT_FILTER=True, RERANKER_ENABLED=True, RERANK_MIN_SCORE=0.1,
        JUDGE_MODE="off",
    )
    yield
    llm_providers._cache.clear()


# ------------------------------------------------------------ history messages
def test_strip_sources_keeps_markdown_rules():
    text = "Part 1\n\n---\n\nPart 2" + "\n\n---\n\n## Sources Referenced\n- a.pdf\n"
    assert strip_sources(text) == "Part 1\n\n---\n\nPart 2"
    assert strip_sources(ANSWER_WITH_SOURCES) == "Bạn được nghỉ 12 ngày."
    assert strip_sources("no sources") == "no sources"


def test_history_pairs_turns_and_drops_errors():
    history = [
        {"role": "user", "content": "Nghỉ phép bao nhiêu ngày?"},
        {"role": "assistant", "content": ANSWER_WITH_SOURCES},
        {"role": "user", "content": "Còn công tác phí?"},
        {"role": "assistant", "content": "⚠️ Model x is being rate-limited (HTTP 429)."},  # error turn dropped
        {"role": "user", "content": "dangling question without answer"},  # dropped
    ]
    messages = PromptConstructor.build_history_messages(history)
    assert [type(m) for m in messages] == [HumanMessage, AIMessage]
    assert messages[0].content == "Nghỉ phép bao nhiêu ngày?"
    assert messages[1].content == "Bạn được nghỉ 12 ngày."  # sources list removed


def test_history_keeps_newest_turns_within_limits():
    history = []
    for i in range(5):
        history += [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": f"answer {i}"}]
    messages = PromptConstructor.build_history_messages(history, max_turns=2)
    assert [m.content for m in messages] == ["question 3", "answer 3", "question 4", "answer 4"]  # oldest first
    count = lambda text: len(text.split())  # noqa: E731
    messages = PromptConstructor.build_history_messages(history, count_tokens=count, max_turns=5, max_tokens=8)
    assert [m.content for m in messages] == ["question 3", "answer 3", "question 4", "answer 4"]  # 4 tokens per turn
    assert PromptConstructor.build_history_messages(history, max_turns=0) == []
    assert PromptConstructor.build_history_messages(None) == []


def test_history_truncates_a_single_long_answer():
    long_answer = "word " * 2000
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": long_answer}]
    messages = PromptConstructor.build_history_messages(history, count_tokens=lambda t: len(t.split()), max_tokens=100)
    assert len(messages) == 2 and messages[1].content.endswith("…") and len(messages[1].content) < len(long_answer)


# ------------------------------------------------------------------ generator
class RecordingModel(FakeListChatModel):
    """Fake chat model that remembers the messages it received."""

    seen: list = []

    def _call(self, messages, *args, **kwargs):
        RecordingModel.seen.append(messages)
        return super()._call(messages, *args, **kwargs)


def test_generator_sends_history_between_system_and_question(monkeypatch):
    RecordingModel.seen = []
    model = RecordingModel(responses=["12 ngày."])
    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: model)
    history = [{"role": "user", "content": "Chính sách nghỉ phép?"}, {"role": "assistant", "content": ANSWER_WITH_SOURCES}]
    out = LLMGenerator().generate("Thế còn nhân viên mới?", CONTEXT, history=history)
    messages = RecordingModel.seen[0]
    assert [type(m) for m in messages] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
    assert "[CONTEXT]" in messages[-1].content and "Thế còn nhân viên mới?" in messages[-1].content
    assert out["generation_metadata"]["history_messages"] == 2 and out["generation_metadata"]["streamed"] is False


def test_generator_stream_yields_tokens_then_result(monkeypatch):
    model = GenericFakeChatModel(messages=iter([AIMessage(content="Nhân viên được nghỉ 12 ngày.")]))
    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: model)
    events = list(LLMGenerator().stream("Nghỉ phép bao nhiêu ngày?", CONTEXT))
    tokens = [e["text"] for e in events if e["type"] == "token"]
    assert len(tokens) > 1 and "".join(tokens) == "Nhân viên được nghỉ 12 ngày."
    done = events[-1]
    assert done["type"] == "done"
    generation = done["generation"]
    assert generation["response"] == "Nhân viên được nghỉ 12 ngày." and generation["sources"] == ["HR.pdf · p. 3"]
    assert generation["generation_metadata"]["streamed"] is True
    assert generation["generation_metadata"]["time_to_first_token_ms"] is not None


def test_generator_stream_without_context_skips_llm(monkeypatch):
    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: pytest.fail("LLM must not be called"))
    events = list(LLMGenerator().stream("Bao nhiêu?", []))
    assert len(events) == 1 and events[0]["generation"]["generation_metadata"]["skipped"] == "no_context"


class FailingModel(GenericFakeChatModel):
    def _stream(self, *args, **kwargs):
        raise RuntimeError("429 Too Many Requests")
        yield  # pragma: no cover


def test_stream_falls_back_when_main_model_fails_before_first_token(monkeypatch):
    main = FailingModel(messages=iter([]))
    backup = GenericFakeChatModel(messages=iter([AIMessage(content="from fallback")]))
    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: main.with_fallbacks([backup]))
    events = list(LLMGenerator().stream("q", CONTEXT))
    assert events[-1]["generation"]["response"] == "from fallback"


# ---------------------------------------------------------- streamed pipeline
class Stub:
    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class FakeRetriever:
    def __init__(self, candidates):
        self.candidates = candidates

    def search(self, queries):
        return [dict(c, metadata=dict(c["metadata"])) for c in self.candidates], {"embed_ms": 1.0, "vector_search_ms": 2.0}


class FakeReranker:
    enabled = True

    def __init__(self, score=0.9):
        self.score = score

    def rerank(self, candidates, top_k):
        for c in candidates:
            c["rerank_score"] = self.score
        return candidates[:top_k]


class FakeContextBuilder:
    def build(self, ranked):
        return [dict(CONTEXT[0], score=r["rerank_score"]) for r in ranked[:1]]


class NoopAudit:
    def __getattr__(self, name):
        return lambda *a, **k: None


CANDIDATE = {"child_id": "c1", "parent_id": "p1", "text": "12 ngày", "context_text": "12 ngày", "query": "q",
             "retrieval_score": 0.5, "metadata": {"source": "HR.pdf", "page_start": 3, "page_end": 3}}


def make_pipeline(tmp_path, monkeypatch, answer="Nhân viên được nghỉ 12 ngày.", rerank_score=0.9, seen_history=None):
    from pipeline.guardrails import InputGuardrails, OutputGuardrails, ResponseEvaluator
    from pipeline.judge import JudgeRunner, LLMJudge
    from pipeline.llm_generation import ResponsePostProcessor
    from pipeline.orchestrator import ChatbotPipeline

    def fake_get(*args, **kwargs):
        return GenericFakeChatModel(messages=iter([AIMessage(content=answer)]))

    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", fake_get)
    generator = LLMGenerator()
    if seen_history is not None:
        original = generator._prepare

        def spy(question, blocks, provider, model, history):
            seen_history.append(history)
            return original(question, blocks, provider, model, history)

        generator._prepare = spy

    p = ChatbotPipeline.__new__(ChatbotPipeline)
    judge = LLMJudge()
    p.__dict__.update(
        input_guardrails=InputGuardrails(), output_guardrails=OutputGuardrails(), evaluator=ResponseEvaluator(),
        audit_log=NoopAudit(), query_optimizer=Stub(optimize=lambda q, h=None: [q]),
        retriever=FakeRetriever([CANDIDATE]), reranker=FakeReranker(rerank_score), context_builder=FakeContextBuilder(),
        llm_generator=generator, post_processor=ResponsePostProcessor(), judge=judge, judge_runner=JudgeRunner(judge),
        feedback=FeedbackStore(str(tmp_path / "feedback.jsonl")), _responses=OrderedDict(), _responses_lock=threading.Lock(),
    )
    return p


def test_query_stream_events_and_final(tmp_path, monkeypatch):
    seen = []
    p = make_pipeline(tmp_path, monkeypatch, seen_history=seen)
    history = [{"role": "user", "content": "Chính sách nghỉ phép?"}, {"role": "assistant", "content": "Có."}]
    events = list(p.query_stream("Nghỉ phép bao nhiêu ngày?", conversation_history=history))
    kinds = [e["type"] for e in events]
    assert kinds[0] == "status" and kinds[-1] == "final" and kinds.count("final") == 1
    assert [e["stage"] for e in events if e["type"] == "status"] == ["retrieval", "rerank", "generation"]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Nhân viên được nghỉ 12 ngày."
    result = events[-1]["result"]
    assert result["answer"].startswith("Nhân viên được nghỉ 12 ngày.") and "## Nguồn tham khảo" in result["answer"]
    details = result["execution_details"]
    assert details["streamed"] is True and details["history_messages"] == 2
    assert result["contexts"][0]["source"] == "HR.pdf" and "llm_first_token_ms" in details["timings_ms"]
    assert seen == [history]  # conversation memory reaches the generator
    assert p.get_response(result["response_id"])["answer"] == "Nhân viên được nghỉ 12 ngày."


def test_query_returns_the_final_result_without_streaming(tmp_path, monkeypatch):
    p = make_pipeline(tmp_path, monkeypatch)
    result = p.query("Nghỉ phép bao nhiêu ngày?")
    assert result["response_id"] and result["execution_details"]["streamed"] is False


def test_invalid_provider_raises_before_streaming(tmp_path, monkeypatch):
    p = make_pipeline(tmp_path, monkeypatch)
    with pytest.raises(LLMConfigError):
        p.query_stream("q", provider="bogus")
    with pytest.raises(ValueError):
        p.query_stream("q", judge_mode="sometimes")


def test_relevance_gate_answers_not_found_without_tokens(tmp_path, monkeypatch):
    p = make_pipeline(tmp_path, monkeypatch, rerank_score=0.01)
    events = list(p.query_stream("Giá cổ phiếu hôm nay?"))
    assert not [e for e in events if e["type"] == "token"]
    result = events[-1]["result"]
    assert result["execution_details"]["stage"] == "relevance_gate" and result["response_id"]
    assert result["execution_details"]["best_rerank_score"] == 0.01


def test_llm_failure_mid_pipeline_gives_final_error_message(tmp_path, monkeypatch):
    p = make_pipeline(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "pipeline.llm_generation.get_chat_model", lambda *a, **k: FailingModel(messages=iter([]))
    )
    result = list(p.query_stream("Nghỉ phép bao nhiêu ngày?"))[-1]["result"]
    assert result["execution_details"]["error_type"] == "rate_limited" and result["answer"].startswith("⚠️")


def test_feedback_by_response_id_and_after_restart(tmp_path, monkeypatch):
    p = make_pipeline(tmp_path, monkeypatch)
    result = p.query("Nghỉ phép bao nhiêu ngày?")
    record = p.submit_feedback("down", response_id=result["response_id"], reason="Incomplete", comment=" thiếu ý ")
    assert record["question"] == "Nghỉ phép bao nhiêu ngày?" and record["answer"] == "Nhân viên được nghỉ 12 ngày."
    assert record["reason"] == "Incomplete" and record["comment"] == "thiếu ý" and record["sources"] == ["HR.pdf · p. 3"]
    with pytest.raises(KeyError):
        p.submit_feedback("up", response_id="expired")
    restored = p.submit_feedback("up", response_id="expired", question="Q?", answer="A.\n\n---\n\n## Sources Referenced\n- x",
                                 extra={"model": "gen"})
    assert restored["answer"] == "A." and restored["model"] == "gen"
    with pytest.raises(ValueError):
        p.submit_feedback("meh", response_id=result["response_id"])
    summary = p.list_feedback()["summary"]
    assert summary["ratings"] == 2 and summary["up"] == 1 and summary["reasons"] == {"Incomplete": 1}


# ------------------------------------------------------------ query rewriting
def test_rewriter_budget_and_warning_when_reasoning_model_returns_nothing(monkeypatch, settings_override, caplog):
    from pipeline.retrieval import QueryOptimizer

    settings_override(QUERY_REWRITE_ENABLED=True, QUERY_REWRITE_PROVIDER="", QUERY_REWRITE_MODEL="", QUERY_REWRITE_MAX_TOKENS=1024)
    seen = {}

    class Empty:
        def invoke(self, prompt):
            return AIMessage(content="", response_metadata={"finish_reason": "length"})

    def fake_get(provider, model, temperature=None, max_tokens=None, with_fallback=True):
        seen["max_tokens"] = max_tokens
        return Empty()

    monkeypatch.setattr("pipeline.retrieval.get_chat_model", fake_get)
    history = [{"role": "user", "content": "How many epochs?"}, {"role": "assistant", "content": "150."}]
    with caplog.at_level("WARNING"):
        assert QueryOptimizer().optimize("On which GPUs?", history) == ["On which GPUs?"]
    assert seen["max_tokens"] == 1024
    assert "finish_reason=length" in caplog.text and "QUERY_REWRITE_MAX_TOKENS" in caplog.text


def test_rewriter_reads_content_blocks(monkeypatch):
    from pipeline.retrieval import QueryOptimizer

    class Blocks:
        def invoke(self, prompt):
            return AIMessage(content=[{"type": "thinking", "thinking": "..."},
                                      {"type": "text", "text": '{"queries": ["Which GPUs were used to train GraphGPO?"]}'}])

    monkeypatch.setattr("pipeline.retrieval.get_chat_model", lambda *a, **k: Blocks())
    history = [{"role": "user", "content": "How many epochs?"}, {"role": "assistant", "content": "150."}]
    assert QueryOptimizer().optimize("On which GPUs?", history) == ["Which GPUs were used to train GraphGPO?"]


def test_empty_truncated_answer_reports_the_token_limit_not_not_found(tmp_path, monkeypatch):
    from langchain_core.messages import AIMessageChunk

    p = make_pipeline(tmp_path, monkeypatch)

    class Exhausted:  # all output tokens spent on reasoning: no text at all
        def stream(self, messages):
            yield AIMessageChunk(content="", response_metadata={"finish_reason": "length"},
                                 usage_metadata={"input_tokens": 1, "output_tokens": 2000, "total_tokens": 2001,
                                                 "output_token_details": {"reasoning": 2000}})

    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: Exhausted())
    result = list(p.query_stream("what are the variants of lstm?"))[-1]["result"]
    details = result["execution_details"]
    assert details["stage"] == "generation" and details["error_type"] == "truncated"
    assert "LLM_MAX_TOKENS" in result["answer"] and "could not find" not in result["answer"]
