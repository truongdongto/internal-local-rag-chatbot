import time

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from pipeline.guardrails import ResponseEvaluator
from pipeline.judge import JudgeRunner, JudgeVerdict, LLMJudge, _parse_json_verdict

CONTEXT = [{"label": "HR.pdf · p. 3", "text": "Nhân viên được nghỉ phép 12 ngày mỗi năm.", "score": 0.9, "metadata": {}}]


@pytest.fixture(autouse=True)
def judge_settings(settings_override):
    settings_override(LLM_PROVIDER="ollama", LLM_MODEL="generator-model", OLLAMA_MODEL="",
                      JUDGE_PROVIDER="", JUDGE_MODEL="judge-model", LLM_FALLBACK_PROVIDER="")


class StructuredStub:
    """Chat model stub that supports with_structured_output (like Ollama/OpenAI/Claude)."""

    def __init__(self, verdict: JudgeVerdict):
        self.verdict = verdict
        self.messages = None

    def with_structured_output(self, schema):
        assert schema is JudgeVerdict
        stub = self

        class Runnable:
            def invoke(self, messages):
                stub.messages = messages
                return stub.verdict

        return Runnable()


def _verdict(**kw):
    base = dict(reasoning="The answer matches the context.", unsupported_claims=[], missed_answer=False, faithfulness=5, answer_relevance=5, completeness=4)
    base.update(kw)
    return JudgeVerdict(**base)


def test_structured_judgment_pass(monkeypatch):
    stub = StructuredStub(_verdict())
    seen = {}

    def fake_get(provider, model, **kw):
        seen.update(provider=provider, model=model, **kw)
        return stub

    monkeypatch.setattr("pipeline.judge.get_chat_model", fake_get)
    result = LLMJudge().judge("Nghỉ phép bao nhiêu ngày?", "12 ngày mỗi năm.", CONTEXT)
    assert result["verdict"] == "pass"
    assert result["faithfulness"] == 1.0 and result["completeness"] == 0.75
    assert result["output_method"] == "structured"
    assert seen["temperature"] == 0.0 and seen["with_fallback"] is False
    prompt = stub.messages[1].content
    assert "Nhân viên được nghỉ phép 12 ngày" in prompt and "12 ngày mỗi năm." in prompt


def test_judge_provider_is_configurable(monkeypatch, settings_override):
    settings_override(ANTHROPIC_API_KEY="k", JUDGE_PROVIDER="anthropic", JUDGE_MODEL="claude-sonnet-5-5")
    seen = {}
    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda p, m, **kw: seen.update(p=p, m=m) or StructuredStub(_verdict()))
    LLMJudge().judge("q", "a", CONTEXT)
    assert seen == {"p": "anthropic", "m": "claude-sonnet-5-5"}


def test_json_text_fallback(monkeypatch):
    fake = FakeListChatModel(responses=[
        '```json\n{"reasoning": "claim about 15 days not in context", "unsupported_claims": ["15 ngày"], '
        '"missed_answer": false, "faithfulness": 2, "answer_relevance": 5, "completeness": 3}\n```'
    ])
    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda *a, **k: fake)
    result = LLMJudge().judge("q", "15 ngày", CONTEXT)
    assert result["output_method"] == "json_text"
    assert result["verdict"] == "fail"
    assert result["unsupported_claims"] == ["15 ngày"]
    assert result["faithfulness"] == 0.25


def test_missed_answer_fails(monkeypatch):
    monkeypatch.setattr("pipeline.judge.get_chat_model",
                        lambda *a, **k: StructuredStub(_verdict(missed_answer=True, faithfulness=4)))
    assert LLMJudge().judge("q", "không tìm thấy", CONTEXT)["verdict"] == "fail"


def test_parse_rejects_non_json():
    with pytest.raises(ValueError):
        _parse_json_verdict("I think it is fine.")


def test_context_is_truncated(monkeypatch):
    stub = StructuredStub(_verdict())
    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda *a, **k: stub)
    judge = LLMJudge(max_context_tokens=3, truncate_tokens=lambda text, n: " ".join(text.split()[:n]))
    judge.judge("q", "a", CONTEXT)
    assert "12 ngày" not in stub.messages[1].content


def test_runner_async_and_summary(monkeypatch):
    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda *a, **k: StructuredStub(_verdict()))
    seen = []
    runner = JudgeRunner(LLMJudge(), keep=10, on_result=seen.append)
    record = runner.submit("q", "a", CONTEXT, {"user_id": "u1", "provider": "ollama", "model": "m"})
    assert record["status"] == "pending"
    for _ in range(100):
        if runner.get(record["evaluation_id"])["status"] != "pending":
            break
        time.sleep(0.02)
    done = runner.get(record["evaluation_id"])
    assert done["status"] == "done" and done["result"]["verdict"] == "pass" and done["user_id"] == "u1"
    assert seen and seen[0]["evaluation_id"] == record["evaluation_id"]
    summary = runner.recent()["summary"]
    assert summary["judged"] == 1 and summary["pass_rate"] == 1.0 and summary["avg_faithfulness"] == 1.0


def test_runner_failure_is_recorded(monkeypatch):
    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda *a, **k: FakeListChatModel(responses=["no json here"]))
    runner = JudgeRunner(LLMJudge())
    record = runner.run_sync("q", "a", CONTEXT, {})
    assert record["status"] == "failed" and "no JSON" in record["error"]
    assert runner.recent()["summary"]["failed"] == 1


def test_runner_keeps_bounded_history(monkeypatch):
    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda *a, **k: StructuredStub(_verdict()))
    runner = JudgeRunner(LLMJudge(), keep=3)
    ids = [runner.run_sync("q", "a", CONTEXT, {})["evaluation_id"] for _ in range(5)]
    assert runner.get(ids[0]) is None and runner.get(ids[-1]) is not None


def test_apply_judge_replaces_heuristics():
    heuristic = ResponseEvaluator.evaluate("Nhân viên được nghỉ 12 ngày mỗi năm theo quy định.", CONTEXT, "nghỉ phép")
    assert heuristic["method"] == "heuristic"
    record = {"result": {"verdict": "fail", "faithfulness": 0.25, "answer_relevance": 1.0, "completeness": 0.5,
                         "unsupported_claims": ["15 ngày"], "missed_answer": False}}
    merged = ResponseEvaluator.apply_judge(heuristic, record)
    assert merged["method"] == "llm_judge"
    assert merged["truth_boundness_score"] == 0.25 and merged["relevance_score"] == 1.0
    assert merged["overall_score"] == round(0.5 * 0.25 + 0.3 * 1.0 + 0.2 * 0.5, 4)
    assert merged["confidence_score"] == heuristic["confidence_score"]
    assert merged["quality_metrics"]["judge_verdict"] == "fail"
    assert "1 unsupported claim(s)" in merged["issues"]
    assert ResponseEvaluator.apply_judge(heuristic, {"status": "pending"}) is heuristic


def test_orchestrator_judge_routing(monkeypatch, settings_override):
    from pipeline.orchestrator import ChatbotPipeline

    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda *a, **k: StructuredStub(_verdict()))
    pipe = ChatbotPipeline.__new__(ChatbotPipeline)  # no models needed for routing
    pipe.judge = LLMJudge()
    pipe.judge_runner = JudgeRunner(pipe.judge)
    gen = ("ollama", "generator-model")

    assert pipe._judge("off", "q", "a", CONTEXT, None, gen) is None
    assert pipe._judge("sync", "q", "a", [], None, gen) is None  # nothing to judge without context
    sync = pipe._judge("sync", "q", "a", CONTEXT, "u", gen)
    assert sync["status"] == "done"
    info = ChatbotPipeline._public_evaluation("sync", sync, {"method": "llm_judge"})
    assert info["judge"]["verdict"] == "pass" and "status_url" not in info

    pending = pipe._judge("async", "q", "a", CONTEXT, "u", gen)
    info = ChatbotPipeline._public_evaluation("async", {**pending, "status": "pending"}, {"method": "heuristic"})
    assert info["status_url"] == f"/evaluations/{pending['evaluation_id']}"

    settings_override(JUDGE_SAMPLE_RATE=0.0)
    assert pipe._judge("sync", "q", "a", CONTEXT, None, gen) is None


def test_not_found_answer_judged_unfaithful_is_a_missed_answer(monkeypatch):
    from pipeline.llm_generation import NO_ANSWER_MESSAGES

    monkeypatch.setattr("pipeline.judge.get_chat_model",
                        lambda *a, **k: StructuredStub(_verdict(faithfulness=1, completeness=5, missed_answer=False)))
    result = LLMJudge().judge("q", NO_ANSWER_MESSAGES["vi"], CONTEXT)
    assert result["missed_answer"] is True and result["raw_scores"]["completeness"] == 1 and result["verdict"] == "fail"


def test_correct_not_found_answer_passes(monkeypatch):
    from pipeline.llm_generation import NO_ANSWER_MESSAGES

    monkeypatch.setattr("pipeline.judge.get_chat_model",
                        lambda *a, **k: StructuredStub(_verdict(faithfulness=5, answer_relevance=4, completeness=5)))
    result = LLMJudge().judge("q", NO_ANSWER_MESSAGES["en"], CONTEXT)
    assert result["missed_answer"] is False and result["verdict"] == "pass"


def test_judge_requires_its_own_model(settings_override):
    from pipeline.llm_providers import LLMConfigError

    settings_override(JUDGE_MODEL="")
    judge = LLMJudge()
    with pytest.raises(LLMConfigError, match="JUDGE_MODEL"):
        judge.resolved()  # never falls back to the generator model
    assert not judge.status()["available"] and judge.status()["enabled"] is True


def test_judge_status_reports_separation():
    status = LLMJudge().status(generator=("ollama", "generator-model"))
    assert status == {"available": True, "enabled": True, "provider": "ollama", "model": "judge-model",
                      "separate_from_generator": True}
    assert LLMJudge().status(generator=("ollama", "judge-model"))["separate_from_generator"] is False


def test_self_evaluation_flag(monkeypatch):
    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda *a, **k: StructuredStub(_verdict()))
    assert LLMJudge().judge("q", "a", CONTEXT, generator=("ollama", "generator-model"))["self_evaluation"] is False
    assert LLMJudge().judge("q", "a", CONTEXT, generator=("ollama", "judge-model"))["self_evaluation"] is True


def test_unconfigured_judge_is_reported_not_raised(settings_override):
    from pipeline.orchestrator import ChatbotPipeline

    settings_override(JUDGE_MODEL="")
    pipe = ChatbotPipeline.__new__(ChatbotPipeline)
    pipe.judge = LLMJudge()
    pipe.judge_runner = JudgeRunner(pipe.judge)
    record = pipe._judge("async", "q", "a", CONTEXT, None, ("ollama", "generator-model"))
    assert record["status"] == "unavailable" and "JUDGE_MODEL" in record["error"]
    info = ChatbotPipeline._public_evaluation("async", record, {"method": "heuristic"})
    assert info["status"] == "unavailable" and info["evaluation_id"] is None


# ------------------------------------------------- provider compatibility (OpenRouter upstreams)
class ProviderError(Exception):
    def __init__(self, status_code, message="Provider returned error"):
        super().__init__(message)
        self.status_code = status_code


class CompatStub:
    """Structured output either works, or fails with a provider error; plain invoke returns `text`."""

    def __init__(self, structured_error=None, text='{"reasoning": "Context says 12 days, answer says 12.", '
                 '"faithfulness": 5, "answer_relevance": 5, "completeness": 5}', finish_reason="stop"):
        self.structured_error = structured_error
        self.text = text
        self.finish_reason = finish_reason
        self.methods = []
        self.plain_calls = 0

    def with_structured_output(self, schema, method="function_calling"):
        self.methods.append(method)
        stub = self

        class Runnable:
            def invoke(self, messages):
                if stub.structured_error:
                    raise stub.structured_error
                return _verdict()

        return Runnable()

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        self.plain_calls += 1
        return AIMessage(content=self.text, response_metadata={"finish_reason": self.finish_reason})


def test_json_schema_output_is_preferred(monkeypatch):
    stub = CompatStub()
    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda *a, **k: stub)
    result = LLMJudge().judge("Nghỉ phép bao nhiêu ngày?", "12 ngày.", CONTEXT)
    assert stub.methods == ["json_schema"] and result["output_method"] == "structured" and stub.plain_calls == 0


def test_rejected_structured_request_falls_back_to_json_text(monkeypatch):
    # e.g. Meta upstream: "only "auto" is supported for tool_choice" -> HTTP 400
    stub = CompatStub(structured_error=ProviderError(400))
    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda *a, **k: stub)
    result = LLMJudge().judge("Nghỉ phép bao nhiêu ngày?", "12 ngày.", CONTEXT)
    assert result["output_method"] == "json_text" and result["verdict"] == "pass" and stub.plain_calls == 1


def test_rate_limit_is_not_retried_as_plain_text(monkeypatch):
    stub = CompatStub(structured_error=ProviderError(429, "Too Many Requests"))
    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda *a, **k: stub)
    with pytest.raises(ProviderError):
        LLMJudge().judge("q", "a", CONTEXT)
    assert stub.plain_calls == 0


def test_empty_answer_from_reasoning_model_explains_the_token_budget(monkeypatch):
    from langchain_core.exceptions import OutputParserException

    stub = CompatStub(structured_error=OutputParserException("Invalid json output: "), text="", finish_reason="length")
    monkeypatch.setattr("pipeline.judge.get_chat_model", lambda *a, **k: stub)
    with pytest.raises(ValueError, match="JUDGE_MAX_TOKENS"):
        LLMJudge().judge("q", "a", CONTEXT)


def test_disabled_judge_never_runs(monkeypatch, settings_override):
    from pipeline.orchestrator import ChatbotPipeline

    def no_llm(*a, **k):
        raise AssertionError("the judge LLM must not be built when JUDGE_ENABLED=false")

    monkeypatch.setattr("pipeline.judge.get_chat_model", no_llm)
    monkeypatch.setattr("pipeline.orchestrator.resolve_model", lambda p, m: ("ollama", "generator-model"))
    settings_override(JUDGE_ENABLED=False, JUDGE_MODE="sync")
    status = LLMJudge().status(generator=("ollama", "generator-model"))
    assert status["available"] is False and status["enabled"] is False and "JUDGE_ENABLED" in status["reason"]

    # per-request judge_mode is ignored: always off
    for requested in (None, "async", "sync"):
        assert ChatbotPipeline._resolve_request(None, None, requested)[2] == "off"
    with pytest.raises(ValueError):
        ChatbotPipeline._resolve_request(None, None, "bogus")
    pipe = ChatbotPipeline.__new__(ChatbotPipeline)
    pipe.judge = LLMJudge()
    pipe.judge_runner = JudgeRunner(pipe.judge)
    assert pipe._judge("off", "q", "a", CONTEXT, None, ("ollama", "generator-model")) is None
    assert ChatbotPipeline._public_evaluation("off", None, {"method": "heuristic"})["status"] == "disabled"


def test_enabled_judge_keeps_per_request_mode(monkeypatch, settings_override):
    from pipeline.orchestrator import ChatbotPipeline

    monkeypatch.setattr("pipeline.orchestrator.resolve_model", lambda p, m: ("ollama", "generator-model"))
    settings_override(JUDGE_ENABLED=True, JUDGE_MODE="async")
    assert ChatbotPipeline._resolve_request(None, None, None)[2] == "async"
    assert ChatbotPipeline._resolve_request(None, None, "sync")[2] == "sync"
    assert ChatbotPipeline._public_evaluation("off", None, {"method": "heuristic"})["status"] == "off"
