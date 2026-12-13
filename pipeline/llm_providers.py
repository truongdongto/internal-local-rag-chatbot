"""LLM provider registry + chat-model factory.

Two generation modes behind one interface (LangChain ``BaseChatModel``):
- offline: local models served by Ollama (``langchain-ollama``)
- API: OpenAI, OpenRouter, Anthropic (Claude), Google Gemini, or any
  OpenAI-compatible endpoint (Groq, DeepSeek, Together, vLLM, LM Studio, ...)

The default provider/model come from settings; every call can override them
(``/query`` accepts ``provider`` and ``model``). Instances are cached.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse
import logging
import threading
import time

import requests
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from config import settings

logger = logging.getLogger(__name__)


class LLMConfigError(ValueError):
    """Unknown provider, missing API key or missing model name."""


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    kind: str  # "local" | "api"
    langchain_provider: str  # model_provider passed to init_chat_model
    is_configured: Callable[[], bool]
    default_model: Callable[[], str]
    description: str


def _default_for(provider: str, specific: str) -> str:
    """Per-provider default model; falls back to LLM_MODEL when it is the default provider."""
    if specific:
        return specific
    if settings.LLM_PROVIDER == provider:
        return settings.LLM_MODEL
    return ""


PROVIDERS: Dict[str, ProviderSpec] = {
    "ollama": ProviderSpec(
        name="ollama",
        kind="local",
        langchain_provider="ollama",
        is_configured=lambda: bool(settings.OLLAMA_BASE_URL),
        default_model=lambda: _default_for("ollama", settings.OLLAMA_MODEL),
        description="Local models via Ollama (offline)",
    ),
    "openai": ProviderSpec(
        name="openai",
        kind="api",
        langchain_provider="openai",
        is_configured=lambda: bool(settings.OPENAI_API_KEY),
        default_model=lambda: _default_for("openai", settings.OPENAI_MODEL),
        description="OpenAI API",
    ),
    "openrouter": ProviderSpec(
        name="openrouter",
        kind="api",
        langchain_provider="openrouter",
        is_configured=lambda: bool(settings.OPENROUTER_API_KEY),
        default_model=lambda: _default_for("openrouter", settings.OPENROUTER_MODEL),
        description="OpenRouter (hundreds of hosted models)",
    ),
    "anthropic": ProviderSpec(
        name="anthropic",
        kind="api",
        langchain_provider="anthropic",
        is_configured=lambda: bool(settings.ANTHROPIC_API_KEY),
        default_model=lambda: _default_for("anthropic", settings.ANTHROPIC_MODEL),
        description="Anthropic Claude API",
    ),
    "gemini": ProviderSpec(
        name="gemini",
        kind="api",
        langchain_provider="google_genai",
        is_configured=lambda: bool(settings.GOOGLE_API_KEY),
        default_model=lambda: _default_for("gemini", settings.GEMINI_MODEL),
        description="Google Gemini API",
    ),
    "openai_compatible": ProviderSpec(
        name="openai_compatible",
        kind="api",
        langchain_provider="openai",
        is_configured=lambda: bool(settings.OPENAI_COMPATIBLE_BASE_URL),
        default_model=lambda: _default_for("openai_compatible", settings.OPENAI_COMPATIBLE_MODEL),
        description="Any OpenAI-compatible endpoint (Groq, DeepSeek, vLLM, LM Studio, ...)",
    ),
}

PROVIDER_ALIASES = {
    "claude": "anthropic",
    "google": "gemini",
    "google_genai": "gemini",
    "local": "ollama",
    "compatible": "openai_compatible",
}

# Models that reject a custom temperature (OpenAI reasoning models)
_NO_TEMPERATURE_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def normalize_provider(provider: Optional[str]) -> str:
    name = (provider or settings.LLM_PROVIDER or "ollama").strip().lower()
    name = PROVIDER_ALIASES.get(name, name)
    if name not in PROVIDERS:
        raise LLMConfigError(f"Unknown LLM provider '{provider}'. Supported: {', '.join(PROVIDERS)}")
    return name


_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1", "0.0.0.0")


def is_local_provider(name: str) -> bool:
    """True when the provider runs on this machine (Ollama, or an OpenAI-compatible server on localhost)."""
    if PROVIDERS[name].kind == "local":
        return True
    if name == "openai_compatible":
        host = (urlparse(settings.OPENAI_COMPATIBLE_BASE_URL).hostname or "").lower()
        return host in _LOOPBACK_HOSTS
    return False


def resolve_model(provider: Optional[str] = None, model: Optional[str] = None) -> Tuple[str, str]:
    """Return (provider, model) after applying defaults and validating configuration."""
    name = normalize_provider(provider)
    spec = PROVIDERS[name]
    if settings.LLM_LOCAL_ONLY and not is_local_provider(name):
        raise LLMConfigError(
            f"Provider '{name}' is an external API and LLM_LOCAL_ONLY=true: use a local provider "
            "(ollama) or set LLM_LOCAL_ONLY=false in .env"
        )
    if not spec.is_configured():
        hint = {
            "openai": "OPENAI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GOOGLE_API_KEY",
            "openai_compatible": "OPENAI_COMPATIBLE_BASE_URL",
            "ollama": "OLLAMA_BASE_URL",
        }[name]
        raise LLMConfigError(f"Provider '{name}' is not configured: set {hint} in .env")
    resolved = (model or "").strip() or spec.default_model()
    if not resolved:
        raise LLMConfigError(
            f"No model given for provider '{name}': pass 'model' or set {name.upper()}_MODEL in .env"
        )
    return name, resolved


REASONING_EFFORTS = ("low", "medium", "high")


def reasoning_effort() -> str:
    """LLM_REASONING_EFFORT, validated (empty = provider default)."""
    effort = (settings.LLM_REASONING_EFFORT or "").strip().lower()
    if effort and effort not in REASONING_EFFORTS:
        raise LLMConfigError(f"LLM_REASONING_EFFORT must be one of {', '.join(REASONING_EFFORTS)} or empty (got {effort!r})")
    return effort


_THINK_VALUES = {"true": True, "on": True, "yes": True, "false": False, "off": False, "no": False}


def ollama_think() -> Optional[Union[bool, str]]:
    """OLLAMA_THINK as passed to Ollama's `think`: True / False / 'low'|'medium'|'high' / None (model default)."""
    value = (settings.OLLAMA_THINK or "").strip().lower()
    if not value:
        return None
    if value in _THINK_VALUES:
        return _THINK_VALUES[value]
    if value in REASONING_EFFORTS:
        return value
    raise LLMConfigError(f"OLLAMA_THINK must be true, false, low, medium, high or empty (got {value!r})")


def _provider_kwargs(provider: str, model: str, temperature: Optional[float], max_tokens: Optional[int]) -> Dict[str, Any]:
    timeout = settings.LLM_TIMEOUT_S
    retries = settings.LLM_MAX_RETRIES
    effort = reasoning_effort()
    kwargs: Dict[str, Any] = {}
    if temperature is not None and not (
        provider in ("openai", "openrouter") and model.split("/")[-1].startswith(_NO_TEMPERATURE_PREFIXES)
    ):
        kwargs["temperature"] = temperature

    if provider == "ollama":
        kwargs.update(
            base_url=settings.OLLAMA_BASE_URL,
            num_ctx=settings.OLLAMA_NUM_CTX,
            num_predict=max_tokens if max_tokens else -1,
            keep_alive=settings.OLLAMA_KEEP_ALIVE,
        )
        think = ollama_think()
        if think is not None:  # False: no hidden "thinking" before the answer (much faster on a CPU)
            kwargs["reasoning"] = think
        if settings.LLM_NUM_GPU is not None:
            kwargs["num_gpu"] = settings.LLM_NUM_GPU
    elif provider == "openai":
        # stream_usage: token usage is also reported when answers are streamed
        kwargs.update(api_key=settings.OPENAI_API_KEY, timeout=timeout, max_retries=retries, stream_usage=True)
        if effort and model.split("/")[-1].startswith(_NO_TEMPERATURE_PREFIXES):  # reasoning models only
            kwargs["reasoning_effort"] = effort
        if settings.OPENAI_BASE_URL:
            kwargs["base_url"] = settings.OPENAI_BASE_URL
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
    elif provider == "openai_compatible":
        kwargs.update(
            base_url=settings.OPENAI_COMPATIBLE_BASE_URL,
            # Local OpenAI-compatible servers usually accept any key
            api_key=settings.OPENAI_COMPATIBLE_API_KEY or "not-needed",
            timeout=timeout,
            max_retries=retries,
        )
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
    elif provider == "openrouter":
        # ChatOpenRouter's `timeout` is in MILLISECONDS (maps to the SDK's timeout_ms),
        # unlike the other providers which take seconds.
        kwargs.update(api_key=settings.OPENROUTER_API_KEY, timeout=int(timeout * 1000), max_retries=retries)
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        if effort:  # ignored by OpenRouter for models without reasoning
            kwargs["reasoning"] = {"effort": effort}
    elif provider == "anthropic":
        kwargs.update(api_key=settings.ANTHROPIC_API_KEY, timeout=timeout, max_retries=retries)
        kwargs["max_tokens"] = max_tokens or 1024  # required by the Anthropic API
    elif provider == "gemini":
        kwargs.update(google_api_key=settings.GOOGLE_API_KEY, timeout=timeout, max_retries=retries)
        if max_tokens:
            kwargs["max_output_tokens"] = max_tokens
    return kwargs


_cache: Dict[Tuple, BaseChatModel] = {}
_cache_lock = threading.Lock()


def _build(provider: str, model: str, temperature: Optional[float], max_tokens: Optional[int]) -> BaseChatModel:
    spec = PROVIDERS[provider]
    kwargs = _provider_kwargs(provider, model, temperature, max_tokens)
    try:
        return init_chat_model(model, model_provider=spec.langchain_provider, **kwargs)
    except ImportError as e:
        raise LLMConfigError(f"Provider '{provider}' needs an extra package: {e}") from e


def get_chat_model(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    with_fallback: bool = True,
):
    """Return a (cached) chat model.

    temperature / max_tokens default to LLM_TEMPERATURE / LLM_MAX_TOKENS.
    With LLM_FALLBACK_MODEL (comma-separated list) the model is wrapped with
    ``with_fallbacks``: when a call fails (rate limit 429, timeout, provider
    error...) the next fallback model is tried, in order.
    """
    name, resolved = resolve_model(provider, model)
    temperature = settings.LLM_TEMPERATURE if temperature is None else temperature
    max_tokens = settings.LLM_MAX_TOKENS if max_tokens is None else max_tokens

    fallbacks = tuple(fallback_models(exclude=(name, resolved))) if with_fallback else ()
    key = (name, resolved, temperature, max_tokens, reasoning_effort(), ollama_think(), fallbacks)
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None:
            return cached
        llm = _build(name, resolved, temperature, max_tokens)
        if fallbacks:
            llm = llm.with_fallbacks([_build(p, m, temperature, max_tokens) for p, m in fallbacks])
        _cache[key] = llm
        logger.info(
            f"LLM ready: provider={name} model={resolved}"
            + (f" (fallbacks: {', '.join(f'{p}:{m}' for p, m in fallbacks)})" if fallbacks else "")
        )
        return llm


def fallback_models(exclude: Optional[Tuple[str, str]] = None) -> List[Tuple[str, str]]:
    """Generator fallbacks from LLM_FALLBACK_PROVIDER + LLM_FALLBACK_MODEL (comma-separated).

    The judge model is never used as a generator fallback, so generator and
    judge stay two different LLMs.
    """
    if not (settings.LLM_FALLBACK_PROVIDER or settings.LLM_FALLBACK_MODEL):
        return []
    provider = settings.LLM_FALLBACK_PROVIDER or settings.LLM_PROVIDER
    judge = None
    if settings.JUDGE_MODEL:
        try:
            judge = resolve_model(settings.JUDGE_PROVIDER or None, settings.JUDGE_MODEL)
        except LLMConfigError:
            pass
    result: List[Tuple[str, str]] = []
    for model in [m.strip() for m in settings.LLM_FALLBACK_MODEL.split(",") if m.strip()] or [None]:
        try:
            candidate = resolve_model(provider, model)
        except LLMConfigError as e:
            logger.warning(f"Ignoring LLM fallback {provider}:{model}: {e}")
            continue
        if candidate == exclude or candidate in result:
            continue
        if candidate == judge:
            logger.warning(f"Ignoring LLM fallback {candidate[0]}:{candidate[1]}: it is the judge model")
            continue
        result.append(candidate)
    return result


_EXCLUDE_NON_CHAT = (
    "embedding", "whisper", "tts", "dall-e", "moderation", "davinci", "babbage",
    "image", "audio", "realtime", "transcribe", "search", "computer-use",
)
_models_cache: Dict[str, Tuple[float, List[str]]] = {}
MODELS_CACHE_TTL_S = 600


def _fetch_models(name: str, timeout: float) -> List[str]:
    if name == "ollama":
        return ollama_models(timeout) or []
    if name in ("openai", "openai_compatible"):
        if name == "openai":
            base, key = settings.OPENAI_BASE_URL or "https://api.openai.com/v1", settings.OPENAI_API_KEY
        else:
            base, key = settings.OPENAI_COMPATIBLE_BASE_URL, settings.OPENAI_COMPATIBLE_API_KEY
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        resp = requests.get(f"{base.rstrip('/')}/models", headers=headers, timeout=timeout)
        resp.raise_for_status()
        ids = [m["id"] for m in resp.json().get("data", [])]
        return [i for i in ids if not any(x in i.lower() for x in _EXCLUDE_NON_CHAT)] if name == "openai" else ids
    if name == "openrouter":
        resp = requests.get("https://openrouter.ai/api/v1/models", timeout=timeout)
        resp.raise_for_status()
        models = []
        for m in resp.json().get("data", []):
            outputs = (m.get("architecture") or {}).get("output_modalities") or ["text"]
            if "text" in outputs:
                models.append(m["id"])
        return models
    if name == "anthropic":
        resp = requests.get(
            "https://api.anthropic.com/v1/models?limit=100",
            headers={"x-api-key": settings.ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01"},
            timeout=timeout,
        )
        resp.raise_for_status()
        return [m["id"] for m in resp.json().get("data", [])]
    if name == "gemini":
        resp = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000",
            headers={"x-goog-api-key": settings.GOOGLE_API_KEY},
            timeout=timeout,
        )
        resp.raise_for_status()
        return [
            m["name"].split("/", 1)[-1]
            for m in resp.json().get("models", [])
            if "generateContent" in (m.get("supportedGenerationMethods") or [])
        ]
    return []


def list_models(provider: Optional[str] = None, timeout: float = 8.0, refresh: bool = False) -> List[str]:
    """Model ids available for a configured provider (cached 10 min). Empty list on error.

    The provider's default model (from .env) is always listed first.
    """
    name = normalize_provider(provider)
    spec = PROVIDERS[name]
    if not spec.is_configured():
        return []
    cached = _models_cache.get(name)
    if cached and not refresh and time.time() - cached[0] < MODELS_CACHE_TTL_S:
        models = cached[1]
    else:
        try:
            models = sorted(set(_fetch_models(name, timeout)))
            _models_cache[name] = (time.time(), models)
        except Exception as e:
            logger.warning(f"Could not list models for {name}: {e}")
            models = cached[1] if cached else []
    default = spec.default_model()
    return ([default] if default else []) + [m for m in models if m != default]


def ollama_models(timeout: float = 2.0) -> Optional[List[str]]:
    """Names of models pulled in Ollama, or None if the server is unreachable."""
    try:
        resp = requests.get(f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        return [m.get("name", "") for m in resp.json().get("models", [])]
    except Exception:
        return None


def ollama_has_model(model: str, pulled: List[str]) -> bool:
    """`qwen3.5` matches the pulled `qwen3.5:latest`."""
    return model in pulled or (":" not in model and f"{model}:latest" in pulled)


def check_ollama_model(model: str) -> Optional[str]:
    """None when Ollama is reachable and `model` is pulled, otherwise a message saying how to fix it."""
    pulled = ollama_models()
    if pulled is None:
        return (
            f"Ollama is not reachable at {settings.OLLAMA_BASE_URL}: open the Ollama app (or run `ollama serve`)"
        )
    if not ollama_has_model(model, pulled):
        return f"Model '{model}' is not pulled in Ollama: run `ollama pull {model}`"
    return None


def ollama_preload(model: str, timeout: float = 600.0) -> bool:
    """Load `model` into RAM now (an empty request), so the first question does not wait for it."""
    try:
        resp = requests.post(
            f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/generate",
            json={"model": model, "keep_alive": settings.OLLAMA_KEEP_ALIVE, "options": {"num_ctx": settings.OLLAMA_NUM_CTX}},
            timeout=timeout,
        )
        resp.raise_for_status()
        return True
    except Exception as e:
        logger.warning(f"Could not preload Ollama model {model}: {e}")
        return False


def available_providers() -> Dict[str, Any]:
    """Public description of providers (never includes secrets)."""
    try:
        default_provider = normalize_provider(None)
    except LLMConfigError:
        default_provider = settings.LLM_PROVIDER
    items = []
    for name, spec in PROVIDERS.items():
        entry: Dict[str, Any] = {
            "name": name,
            "kind": spec.kind,
            "description": spec.description,
            "configured": spec.is_configured(),
            "local": is_local_provider(name),
            "allowed": is_local_provider(name) or not settings.LLM_LOCAL_ONLY,
            "default_model": spec.default_model() or None,
            "is_default": name == default_provider,
        }
        if name == "ollama":
            models = ollama_models()
            entry["reachable"] = models is not None
            entry["models"] = models or []
        items.append(entry)
    return {
        "default": {"provider": default_provider, "model": settings.LLM_MODEL},
        "local_only": settings.LLM_LOCAL_ONLY,
        "fallbacks": [{"provider": p, "model": m} for p, m in fallback_models()],
        "providers": items,
    }
