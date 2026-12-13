import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from pipeline import llm_providers
from pipeline.llm_generation import NO_ANSWER_MESSAGE, LLMGenerator, PromptConstructor, ResponsePostProcessor
from pipeline.llm_providers import LLMConfigError, get_chat_model, resolve_model


@pytest.fixture(autouse=True)
def clean_cache():
    llm_providers._cache.clear()
    yield
    llm_providers._cache.clear()


@pytest.fixture
def base_settings(settings_override):
    return settings_override(
        LLM_PROVIDER="ollama",
        LLM_MODEL="qwen2.5:3b-instruct-q4_K_M",
        OLLAMA_MODEL="",
        OPENAI_API_KEY="",
        OPENAI_MODEL="",
        OPENAI_BASE_URL="",
        OPENROUTER_API_KEY="",
        OPENROUTER_MODEL="",
        ANTHROPIC_API_KEY="",
        ANTHROPIC_MODEL="",
        GOOGLE_API_KEY="",
        GEMINI_MODEL="",
        OPENAI_COMPATIBLE_BASE_URL="",
        OPENAI_COMPATIBLE_MODEL="",
        LLM_FALLBACK_PROVIDER="",
        LLM_FALLBACK_MODEL="",
        LLM_NUM_GPU=None,
    )


def test_default_provider_and_model(base_settings):
    assert resolve_model() == ("ollama", "qwen2.5:3b-instruct-q4_K_M")


def test_unknown_provider(base_settings):
    with pytest.raises(LLMConfigError, match="Unknown LLM provider"):
        resolve_model("foo")


def test_missing_api_key(base_settings):
    with pytest.raises(LLMConfigError, match="ANTHROPIC_API_KEY"):
        resolve_model("anthropic", "claude-haiku-5-5")


def test_missing_model(base_settings, settings_override):
    settings_override(OPENAI_API_KEY="sk-test")
    with pytest.raises(LLMConfigError, match="No model"):
        resolve_model("openai")


def test_aliases(base_settings, settings_override):
    settings_override(ANTHROPIC_API_KEY="k", ANTHROPIC_MODEL="claude-haiku-5-5", GOOGLE_API_KEY="g", GEMINI_MODEL="gem")
    assert resolve_model("claude") == ("anthropic", "claude-haiku-5-5")
    assert resolve_model("google") == ("gemini", "gem")


def test_ollama_model_kwargs(base_settings, settings_override):
    settings_override(OLLAMA_THINK="false")
    llm = get_chat_model("ollama", "qwen2.5:3b-instruct-q4_K_M", temperature=0.1, max_tokens=300)
    assert type(llm).__name__ == "ChatOllama"
    assert llm.num_ctx == base_settings.OLLAMA_NUM_CTX
    assert llm.num_predict == 300
    assert llm.temperature == 0.1
    assert llm.reasoning is False  # no hidden "thinking" before the answer


@pytest.mark.parametrize(
    "provider,setting,cls",
    [
        ("openai", "OPENAI_API_KEY", "ChatOpenAI"),
        ("openrouter", "OPENROUTER_API_KEY", "ChatOpenRouter"),
        ("anthropic", "ANTHROPIC_API_KEY", "ChatAnthropic"),
        ("gemini", "GOOGLE_API_KEY", "ChatGoogleGenerativeAI"),
    ],
)
def test_api_providers_build(base_settings, settings_override, provider, setting, cls):
    settings_override(**{setting: "test-key"})
    llm = get_chat_model(provider, "some-model")
    assert type(llm).__name__ == cls


def test_openai_compatible_uses_base_url(base_settings, settings_override):
    settings_override(OPENAI_COMPATIBLE_BASE_URL="http://localhost:1234/v1", OPENAI_COMPATIBLE_MODEL="local-model")
    llm = get_chat_model("openai_compatible")
    assert type(llm).__name__ == "ChatOpenAI"
    assert "localhost:1234" in str(llm.openai_api_base)


def test_reasoning_models_skip_temperature(base_settings):
    kwargs = llm_providers._provider_kwargs("openai", "o3-mini", 0.2, 100)
    assert "temperature" not in kwargs
    kwargs = llm_providers._provider_kwargs("anthropic", "claude-haiku-5-5", 0.2, None)
    assert kwargs["temperature"] == 0.2 and kwargs["max_tokens"] == 1024


def test_models_are_cached(base_settings):
    assert get_chat_model("ollama") is get_chat_model("ollama")


def test_fallback_wrapping(base_settings, settings_override):
    settings_override(OPENAI_API_KEY="k", OPENAI_MODEL="m", LLM_FALLBACK_PROVIDER="ollama")
    llm = get_chat_model("openai")
    assert type(llm).__name__ == "RunnableWithFallbacks"


def test_available_providers_hides_secrets(base_settings, settings_override, monkeypatch):
    settings_override(OPENAI_API_KEY="sk-secret-value", OPENAI_MODEL="m")
    monkeypatch.setattr(llm_providers, "ollama_models", lambda timeout=2.0: ["qwen2.5:3b-instruct-q4_K_M"])
    info = llm_providers.available_providers()
    assert "sk-secret-value" not in str(info)
    names = {p["name"]: p for p in info["providers"]}
    assert names["openai"]["configured"] and not names["anthropic"]["configured"]
    assert names["ollama"]["reachable"]


# ------------------------------------------------------------------ generator
CONTEXT = [
    {
        "parent_id": "p1",
        "text": "Nhân viên được nghỉ phép 12 ngày mỗi năm.",
        "score": 0.9,
        "metadata": {"source": "HR.pdf", "file_type": "pdf", "page_start": 3, "page_end": 4, "heading_path": ["Chính sách", "Nghỉ phép"]},
    }
]


def test_citation_label():
    label = PromptConstructor.build_citation_label(CONTEXT[0]["metadata"])
    assert label == "HR.pdf · p. 3–4 · § Nghỉ phép"


def test_generator_uses_selected_model(base_settings, monkeypatch):
    fake = FakeListChatModel(responses=["Nhân viên được nghỉ 12 ngày."])
    seen = {}

    def fake_get(provider, model, *a, **k):
        seen["args"] = (provider, model)
        return fake

    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", fake_get)
    out = LLMGenerator().generate("Nghỉ phép bao nhiêu ngày?", CONTEXT)
    assert out["response"] == "Nhân viên được nghỉ 12 ngày."
    assert out["sources"] == ["HR.pdf · p. 3–4 · § Nghỉ phép"]
    assert out["provider"] == "ollama"
    assert seen["args"] == ("ollama", "qwen2.5:3b-instruct-q4_K_M")
    assert out["confidence"] == 0.9


def test_generator_no_context_skips_llm(base_settings, monkeypatch):
    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: pytest.fail("LLM must not be called"))
    out = LLMGenerator().generate("?", [])
    assert out["response"] == NO_ANSWER_MESSAGE


def test_generator_invalid_provider_raises(base_settings):
    with pytest.raises(LLMConfigError):
        LLMGenerator().generate("q", CONTEXT, provider="anthropic", model="x")


def test_content_blocks_are_flattened():
    assert LLMGenerator._extract_text([{"type": "text", "text": "a"}, {"type": "thinking", "thinking": "x"}, "b"]) == "ab"


def test_sources_not_added_to_no_answer():
    assert ResponsePostProcessor.add_source_summary(NO_ANSWER_MESSAGE, ["a"]) == NO_ANSWER_MESSAGE


# ------------------------------------------------------------------ language
from pipeline.llm_generation import NO_ANSWER_MESSAGES, detect_language, is_no_answer  # noqa: E402


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Nhân viên được nghỉ phép bao nhiêu ngày?", "vi"),
        ("Bao nhiêu ngày?", "vi"),  # only shared diacritics (ê, à)
        ("DRAG dùng những loại distillation nào?", "vi"),
        ("What accuracy does DRAG achieve on ARC-C?", "en"),
        ("Où est le café ? Ça va", "en"),  # French: not Vietnamese
        ("", "en"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_vietnamese_question_gets_vietnamese_instructions():
    prompt = PromptConstructor.build_user_prompt("Nghỉ phép bao nhiêu ngày?", "ctx")
    assert "Trả lời bằng tiếng Việt" in prompt
    assert NO_ANSWER_MESSAGES["vi"] in prompt
    prompt_en = PromptConstructor.build_user_prompt("How many leave days?", "ctx")
    assert "same language as the QUESTION" in prompt_en and NO_ANSWER_MESSAGES["en"] in prompt_en


def test_vietnamese_no_context_answer(base_settings, monkeypatch):
    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: pytest.fail("LLM must not be called"))
    out = LLMGenerator().generate("Chính sách nghỉ thai sản là gì?", [])
    assert out["response"] == NO_ANSWER_MESSAGES["vi"] and out["language"] == "vi"
    assert is_no_answer(out["response"])


def test_vietnamese_post_processing_headings():
    text = ResponsePostProcessor.add_source_summary("Được nghỉ 12 ngày.", ["HR.pdf · p. 3"], "vi")
    assert "## Nguồn tham khảo" in text
    assert ResponsePostProcessor.add_source_summary(NO_ANSWER_MESSAGES["vi"], ["a"], "vi") == NO_ANSWER_MESSAGES["vi"]



# ------------------------------------------------------------------ model listing
class _Resp:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_list_models_openrouter_filters_text_models(base_settings, settings_override, monkeypatch):
    settings_override(OPENROUTER_API_KEY="k", OPENROUTER_MODEL="vendor/default")
    llm_providers._models_cache.clear()
    payload = {"data": [
        {"id": "vendor/chat", "architecture": {"output_modalities": ["text"]}},
        {"id": "vendor/image-gen", "architecture": {"output_modalities": ["image"]}},
        {"id": "vendor/default", "architecture": {"output_modalities": ["text"]}},
    ]}
    monkeypatch.setattr(llm_providers.requests, "get", lambda *a, **k: _Resp(payload))
    assert llm_providers.list_models("openrouter") == ["vendor/default", "vendor/chat"]


def test_list_models_unconfigured_or_failing(base_settings, settings_override, monkeypatch):
    llm_providers._models_cache.clear()
    assert llm_providers.list_models("anthropic") == []  # no key -> not configured
    settings_override(ANTHROPIC_API_KEY="k", ANTHROPIC_MODEL="claude-sonnet-5-5")

    def boom(*a, **k):
        raise ConnectionError("offline")

    monkeypatch.setattr(llm_providers.requests, "get", boom)
    assert llm_providers.list_models("anthropic") == ["claude-sonnet-5-5"]  # default still offered


def test_default_provider_is_local_ollama(settings_override):
    settings_override(LLM_PROVIDER="")
    assert llm_providers.normalize_provider(None) == "ollama"


def test_openrouter_timeout_is_converted_to_milliseconds(base_settings, settings_override):
    # Regression: ChatOpenRouter takes `timeout` in ms; passing seconds gave a 120 ms timeout.
    settings_override(OPENROUTER_API_KEY="k", LLM_TIMEOUT_S=120)
    llm = get_chat_model("openrouter", "vendor/model")
    assert llm.request_timeout == 120_000


# ------------------------------------------------------------------ fallbacks & errors
def test_fallback_models_list_excludes_main_and_judge(base_settings, settings_override):
    settings_override(
        LLM_PROVIDER="openrouter", LLM_MODEL="a/main:free", OPENROUTER_API_KEY="k",
        LLM_FALLBACK_PROVIDER="", LLM_FALLBACK_MODEL="b/one:free, a/main:free, j/judge:free, c/two:free",
        JUDGE_PROVIDER="", JUDGE_MODEL="j/judge:free",
    )
    fbs = llm_providers.fallback_models(exclude=("openrouter", "a/main:free"))
    assert fbs == [("openrouter", "b/one:free"), ("openrouter", "c/two:free")]  # judge never used as generator
    llm = get_chat_model("openrouter", "a/main:free")
    assert type(llm).__name__ == "RunnableWithFallbacks" and len(llm.fallbacks) == 2


def test_no_fallbacks_by_default(base_settings):
    assert llm_providers.fallback_models() == []


class RateLimited(Exception):
    status_code = 429


@pytest.mark.parametrize(
    "error,kind",
    [
        (RateLimited("Provider returned error"), "rate_limited"),
        (type("TooManyRequestsResponseError", (Exception,), {})("Provider returned error"), "rate_limited"),
        (TimeoutError("The read operation timed out"), "timeout"),
        (Exception("401 Unauthorized"), "auth"),
        (ValueError("boom"), "llm_error"),
    ],
)
def test_describe_llm_error(error, kind):
    from pipeline.llm_generation import describe_llm_error

    info = describe_llm_error(error, "Nghỉ phép bao nhiêu ngày?", "openrouter:x")
    assert info["kind"] == kind
    if kind == "rate_limited":
        assert "giới hạn tốc độ" in info["message"] and "openrouter:x" in info["message"]
    assert describe_llm_error(error, "How many days?", "m")["message"].startswith("⚠️ ")


# ------------------------------------------------------------ reasoning effort
def test_reasoning_effort_is_sent_where_supported(base_settings, settings_override):
    settings_override(LLM_REASONING_EFFORT="low", OPENROUTER_API_KEY="k", OPENAI_API_KEY="k")
    assert llm_providers._provider_kwargs("openrouter", "meta/muse", 0.2, 100)["reasoning"] == {"effort": "low"}
    assert llm_providers._provider_kwargs("openai", "o3-mini", 0.2, 100)["reasoning_effort"] == "low"
    assert "reasoning_effort" not in llm_providers._provider_kwargs("openai", "gpt-4o", 0.2, 100)  # not a reasoning model
    settings_override(OLLAMA_THINK="")  # Ollama follows OLLAMA_THINK, never LLM_REASONING_EFFORT
    assert "reasoning" not in llm_providers._provider_kwargs("ollama", "qwen", 0.2, 100)


def test_reasoning_effort_default_and_validation(base_settings, settings_override):
    settings_override(LLM_REASONING_EFFORT="", OPENROUTER_API_KEY="k")
    assert "reasoning" not in llm_providers._provider_kwargs("openrouter", "meta/muse", 0.2, 100)
    settings_override(LLM_REASONING_EFFORT="extreme")
    with pytest.raises(LLMConfigError, match="LLM_REASONING_EFFORT"):
        llm_providers.reasoning_effort()


# ------------------------------------------------------- truncated / empty answers
from langchain_core.messages import AIMessage, AIMessageChunk  # noqa: E402

from pipeline.llm_generation import LLMOutputError, describe_llm_error  # noqa: E402

USAGE = {"input_tokens": 1348, "output_tokens": 2000, "total_tokens": 3348, "output_token_details": {"reasoning": 1886}}


class FixedModel:
    """Returns one message (invoke) or its text as chunks (stream), with the given finish reason."""

    def __init__(self, text, finish="stop"):
        self.text, self.finish = text, finish

    def invoke(self, messages):
        return AIMessage(content=self.text, response_metadata={"finish_reason": self.finish}, usage_metadata=USAGE)

    def stream(self, messages):
        words = self.text.split(" ") if self.text else []
        for word in words[:-1]:
            yield AIMessageChunk(content=word + " ")
        yield AIMessageChunk(content=words[-1] if words else "", response_metadata={"finish_reason": self.finish},
                             usage_metadata=USAGE)


def test_truncated_answer_gets_a_warning_not_a_not_found(base_settings, monkeypatch):
    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: FixedModel("Variants: peephole, coupled", "length"))
    out = LLMGenerator().generate("what are the variants of lstm?", CONTEXT)
    assert out["response"].startswith("Variants: peephole, coupled") and "LLM_MAX_TOKENS" in out["response"]
    meta = out["generation_metadata"]
    assert meta["truncated"] is True and meta["finish_reason"] == "length" and meta["reasoning_tokens"] == 1886


def test_streamed_truncated_answer_gets_the_warning_too(base_settings, monkeypatch):
    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: FixedModel("Các biến thể gồm peephole", "length"))
    done = list(LLMGenerator().stream("Các biến thể của LSTM là gì?", CONTEXT))[-1]["generation"]
    assert done["generation_metadata"]["truncated"] is True and "Câu trả lời bị cắt" in done["response"]


def test_empty_answer_raises_instead_of_not_found(base_settings, monkeypatch):
    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: FixedModel("", "length"))
    with pytest.raises(LLMOutputError) as error:
        LLMGenerator().generate("what are the variants of lstm?", CONTEXT)
    assert error.value.kind == "truncated" and "reasoning tokens=1886" in str(error.value)
    described = describe_llm_error(error.value, "Các biến thể của LSTM là gì?", "openrouter:m")
    assert described["kind"] == "truncated" and "LLM_MAX_TOKENS" in described["message"] and "suy luận" in described["message"]

    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: FixedModel("", "stop"))
    with pytest.raises(LLMOutputError) as error:
        LLMGenerator().generate("q?", CONTEXT)
    assert error.value.kind == "empty_response"


def test_complete_answer_is_untouched(base_settings, monkeypatch):
    monkeypatch.setattr("pipeline.llm_generation.get_chat_model", lambda *a, **k: FixedModel("12 ngày.", "stop"))
    out = LLMGenerator().generate("Nghỉ phép bao nhiêu ngày?", CONTEXT)
    assert out["response"] == "12 ngày." and out["generation_metadata"]["truncated"] is False


def test_token_counting_does_not_warn_on_long_texts():
    from pipeline.embeddings import EmbeddingService

    class Tok:
        def __init__(self):
            self.kwargs = []

        def encode(self, text, **kwargs):
            self.kwargs.append(kwargs)
            return list(range(len(text.split())))

        def decode(self, ids, skip_special_tokens=True):
            return " ".join("w" for _ in ids)

    service = EmbeddingService.__new__(EmbeddingService)
    tok = Tok()
    service.model = type("M", (), {"tokenizer": tok})()
    assert service.count_tokens("a " * 1600) == 1600
    assert service.truncate_tokens("a " * 1600, 10).endswith("…")
    assert all(k.get("verbose") is False for k in tok.kwargs)



# ------------------------------------------------------------ local-only mode / Ollama
@pytest.mark.parametrize(
    "value,expected",
    [("false", False), ("off", False), ("true", True), ("", None), ("low", "low"), ("HIGH", "high")],
)
def test_ollama_think_values(settings_override, value, expected):
    settings_override(OLLAMA_THINK=value)
    assert llm_providers.ollama_think() == expected


def test_ollama_think_default_and_invalid(base_settings, settings_override):
    settings_override(OLLAMA_THINK="")
    assert get_chat_model("ollama", "qwen3.5:4b").reasoning is None  # model default
    settings_override(OLLAMA_THINK="maybe")
    with pytest.raises(LLMConfigError, match="OLLAMA_THINK"):
        get_chat_model("ollama", "other-model")


def test_local_only_blocks_external_api_providers(base_settings, settings_override):
    settings_override(LLM_LOCAL_ONLY=True, OPENROUTER_API_KEY="k", OPENROUTER_MODEL="vendor/m")
    assert resolve_model(None, None) == ("ollama", "qwen2.5:3b-instruct-q4_K_M")
    with pytest.raises(LLMConfigError, match="LLM_LOCAL_ONLY"):
        resolve_model("openrouter", "vendor/m")
    # a local OpenAI-compatible server (LM Studio, vLLM...) is allowed, a remote one is not
    settings_override(OPENAI_COMPATIBLE_BASE_URL="http://127.0.0.1:1234/v1", OPENAI_COMPATIBLE_MODEL="local-m")
    assert resolve_model("openai_compatible") == ("openai_compatible", "local-m")
    settings_override(OPENAI_COMPATIBLE_BASE_URL="https://api.groq.com/openai/v1")
    with pytest.raises(LLMConfigError, match="LLM_LOCAL_ONLY"):
        resolve_model("openai_compatible")


def test_local_only_drops_api_fallbacks(base_settings, settings_override):
    settings_override(LLM_LOCAL_ONLY=True, OPENROUTER_API_KEY="k", LLM_FALLBACK_PROVIDER="openrouter",
                      LLM_FALLBACK_MODEL="vendor/a:free")
    assert llm_providers.fallback_models() == []
    llm = get_chat_model()
    assert type(llm).__name__ == "ChatOllama"  # not wrapped with an API fallback


def test_available_providers_report_local_only(base_settings, settings_override, monkeypatch):
    monkeypatch.setattr(llm_providers, "ollama_models", lambda timeout=2.0: ["qwen3.5:4b"])
    settings_override(LLM_LOCAL_ONLY=True, OPENROUTER_API_KEY="k")
    info = llm_providers.available_providers()
    by_name = {p["name"]: p for p in info["providers"]}
    assert info["local_only"] is True
    assert by_name["ollama"]["local"] and by_name["ollama"]["allowed"]
    assert by_name["openrouter"]["configured"] and not by_name["openrouter"]["allowed"]


def test_check_ollama_model(monkeypatch):
    monkeypatch.setattr(llm_providers, "ollama_models", lambda timeout=2.0: None)
    assert "not reachable" in llm_providers.check_ollama_model("qwen3.5:4b")
    monkeypatch.setattr(llm_providers, "ollama_models", lambda timeout=2.0: ["qwen3.5:4b", "llama3:latest"])
    assert llm_providers.check_ollama_model("qwen3.5:4b") is None
    assert llm_providers.check_ollama_model("llama3") is None  # :latest is implied
    assert "ollama pull qwen3:8b" in llm_providers.check_ollama_model("qwen3:8b")


def test_ollama_errors_explain_the_fix():
    import ollama

    down = describe_llm_error(
        ConnectionError("Failed to connect to Ollama. Please check that Ollama is downloaded, running and accessible."),
        "Nghỉ phép bao nhiêu ngày?", "qwen3.5:4b",
    )
    assert down["kind"] == "local_unavailable" and "Ollama" in down["message"]
    missing = describe_llm_error(
        ollama.ResponseError("model 'qwen3.5:4b' not found", 404), "How many days off?", "qwen3.5:4b"
    )
    assert missing["kind"] == "model_not_found" and "ollama pull qwen3.5:4b" in missing["message"]
