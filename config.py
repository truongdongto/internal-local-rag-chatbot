"""Application settings (loaded from environment variables / .env)."""

from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


def split_csv(value: Optional[str]) -> List[str]:
    """Split a comma-separated setting into a clean list."""
    return [item.strip() for item in (value or "").split(",") if item.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore",  # old/unused variables in .env (REDIS_*, CHROMA_*...) are ignored
    )

    # ------------------------------------------------------------------ API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    MAX_UPLOAD_MB: int = 200
    CORS_ORIGINS: str = "*"
    UI_ENABLED: bool = True  # Gradio web UI mounted on the API server
    UI_PATH: str = "/ui"

    # ------------------------------------------------------- LLM generation
    # Provider: ollama | openai | openrouter | anthropic | gemini | openai_compatible
    # Generator LLM. Defaults to a local model served by Ollama (nothing leaves the machine).
    LLM_PROVIDER: str = "ollama"
    LLM_MODEL: str = ""  # required: model id of the generator (e.g. qwen3.5:4b for Ollama)
    # true = only local providers (ollama, or openai_compatible on localhost) may be used, by any
    # role (generator, query rewriter, fallbacks, judge): documents and questions never leave the machine.
    LLM_LOCAL_ONLY: bool = False
    LLM_TEMPERATURE: float = 0.2
    # Output budget per answer. A local model without "thinking" needs ~1024. Reasoning models
    # (API, or Ollama with OLLAMA_THINK on) spend part of it before writing the answer (often
    # 1-2k tokens): give them ~8000, or the answer is truncated or empty.
    LLM_MAX_TOKENS: int = 1024
    # Reasoning effort for models that support it (OpenRouter `reasoning.effort`, OpenAI o-series / gpt-5
    # `reasoning_effort`): low | medium | high; empty = the provider's default. Applies to every LLM call
    # (generator, query rewriter, judge). "low" = fewer thinking tokens, faster answers.
    LLM_REASONING_EFFORT: str = ""
    LLM_TIMEOUT_S: float = 120.0
    LLM_MAX_RETRIES: int = 2
    # Optional automatic fallback (e.g. API provider fails -> local Ollama)
    LLM_FALLBACK_PROVIDER: str = ""
    LLM_FALLBACK_MODEL: str = ""
    # Token budget for the retrieved context packed into the prompt. On a CPU a local model reads
    # ~50-100 prompt tokens/s: every 1000 context tokens add ~10-20 s before the first answer token.
    LLM_CONTEXT_MAX_TOKENS: int = 3000

    # Conversation memory: previous turns given to the generator (so follow-ups keep their context)
    CHAT_HISTORY_TURNS: int = 3  # user/assistant exchanges, newest first (0 = no memory)
    CHAT_HISTORY_MAX_TOKENS: int = 1500  # token budget for those turns (oldest dropped first)

    # Query rewriting (follow-up -> standalone question, multi-part split)
    QUERY_REWRITE_ENABLED: bool = True
    QUERY_REWRITE_PROVIDER: str = ""  # empty -> LLM_PROVIDER
    QUERY_REWRITE_MODEL: str = ""  # empty -> the generator model (a small/cheap model is enough)
    # Output budget of the rewrite call. Reasoning models spend most of it "thinking" before
    # answering: too small a budget returns an empty answer and the follow-up is not rewritten.
    QUERY_REWRITE_MAX_TOKENS: int = 1024
    LLM_FOR_OPTIMIZATION: str = ""  # legacy name, kept for backward compatibility

    # Ollama (offline)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = ""  # default model when provider=ollama is chosen per request
    # Context window of the model in Ollama. Must hold the whole prompt (system prompt + context +
    # history + question) plus the answer: Ollama silently drops the start of a longer prompt.
    OLLAMA_NUM_CTX: int = 8192
    OLLAMA_KEEP_ALIVE: str = "30m"  # how long the model stays in RAM after the last request
    # "Thinking" of hybrid models (Qwen3 / Qwen3.5, DeepSeek-R1...): false | true | low | medium | high,
    # empty = the model's default. false = answer directly: on a CPU thinking adds minutes per answer.
    OLLAMA_THINK: str = "false"
    OLLAMA_PRELOAD: bool = True  # load the generator model in the background at startup (faster 1st answer)
    LLM_NUM_GPU: Optional[int] = None  # Ollama num_gpu (layers offloaded to GPU)

    # API providers (only providers with a key are enabled)
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = ""
    OPENAI_MODEL: str = ""
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_MODEL: str = ""
    ANTHROPIC_API_KEY: str = ""
    ANTHROPIC_MODEL: str = ""
    GOOGLE_API_KEY: str = ""
    GEMINI_MODEL: str = ""
    # Any OpenAI-compatible endpoint (Groq, DeepSeek, Together, vLLM, LM Studio, ...)
    OPENAI_COMPATIBLE_BASE_URL: str = ""
    OPENAI_COMPATIBLE_API_KEY: str = ""
    OPENAI_COMPATIBLE_MODEL: str = ""

    # ----------------------------------------------------------- Embeddings
    EMBEDDING_MODEL: str = "Qwen/Qwen3-Embedding-0.6B"
    EMBEDDING_DIMENSION: int = 1024  # Qwen3-Embedding-0.6B native size (Matryoshka: 32..1024; smaller = less storage)
    # Task instruction for queries of instruction-aware models (Qwen3-Embedding, E5-instruct...), sent as
    # "Instruct: <instruction>\nQuery:<question>". Written in English even for Vietnamese questions (as the
    # model authors recommend). Empty = the model's default instruction. Documents get no instruction.
    EMBEDDING_QUERY_INSTRUCTION: str = (
        "Given a question about internal documents (in Vietnamese or English), "
        "retrieve the passages that contain the answer"
    )
    EMBEDDING_MAX_SEQ_LENGTH: int = 512
    EMBEDDING_BATCH_SIZE: int = 16
    EMBEDDING_DEVICE: str = "auto"  # auto | cpu | mps | cuda

    # ------------------------------------------------------------- Chunking
    CHILD_MAX_TOKENS: int = 256  # retrieval unit (embedded + BM25 indexed)
    PARENT_MAX_TOKENS: int = 1024  # context unit sent to the LLM
    PARENT_MIN_TOKENS: int = 128  # tiny sections are merged with their neighbour

    # ------------------------------------------------------------ Ingestion
    OCR_ENGINE: str = "easyocr"  # easyocr | tesseract | rapidocr
    OCR_LANGS: str = "vi,en"
    OCR_FORCE_FULL_PAGE: bool = False  # OCR every PDF page even if it has a text layer
    OCR_IMAGES_IN_DOCS: bool = True  # OCR pictures embedded in DOCX/PPTX/XLSX
    OCR_MIN_IMAGE_PX: int = 48  # skip images whose shorter side is smaller (icons, bullets)
    OCR_MIN_CHARS: int = 6  # ignore OCR output shorter than this
    TABLE_MODE: str = "accurate"  # accurate | fast
    INGEST_NUM_THREADS: int = 4
    INGEST_MAX_PAGES: int = 0  # 0 = no limit
    INGEST_MAX_FILE_MB: int = 200
    DOCUMENT_TIMEOUT_S: float = 0  # 0 = no timeout
    INGEST_WORKERS: int = 1  # background ingestion worker threads
    URL_FETCH_TIMEOUT_S: float = 20.0
    URL_MAX_MB: int = 20

    # Auto-ingest on startup (comma-separated files, directories or URLs)
    AUTO_INGEST_ON_START: bool = False
    INGEST_PATHS: str = ""
    INGEST_URLS: str = ""
    # Legacy per-format lists (still honoured, merged into INGEST_PATHS)
    INGEST_PDF_PATHS: str = ""
    INGEST_DOCX_PATHS: str = ""
    INGEST_HTML_PATHS: str = ""

    # --------------------------------------------------------------- Qdrant
    QDRANT_URL: str = "http://localhost:6333"  # empty -> embedded local mode (QDRANT_PATH)
    QDRANT_API_KEY: str = ""
    QDRANT_PREFER_GRPC: bool = True
    QDRANT_GRPC_PORT: int = 6334
    QDRANT_PATH: str = "./data/qdrant_local"
    QDRANT_COLLECTION_PREFIX: str = "rag"
    QDRANT_QUANTIZATION: bool = True  # int8 scalar quantization kept in RAM for search, originals used to rescore
    QDRANT_ON_DISK_VECTORS: bool = True  # original vectors on disk (memory-mapped): RAM holds only the int8 copy
    QDRANT_VECTOR_DATATYPE: str = "float16"  # storage type of the original vectors: float32 | float16
    QDRANT_HNSW_M: int = 16
    QDRANT_HNSW_EF_CONSTRUCT: int = 128
    QDRANT_HNSW_EF: int = 128
    QDRANT_TIMEOUT_S: int = 30
    UPSERT_BATCH: int = 128

    # ------------------------------------------------------------ Retrieval
    RETRIEVAL_PREFETCH_K: int = 40  # candidates per dense / sparse branch
    RERANK_CANDIDATES: int = 8  # fused candidates passed to the reranker (CPU cost grows linearly)
    TOP_K_RESULTS: int = 8  # child chunks kept after reranking (the context token budget may keep fewer)
    RERANKER_ENABLED: bool = True
    # Qwen3-Reranker-* (instruction-aware, scored from the "yes" probability of a small LLM) or any
    # sentence-transformers CrossEncoder (e.g. BAAI/bge-reranker-v2-m3)
    RERANKER_MODEL: str = "Qwen/Qwen3-Reranker-0.6B"
    RERANKER_MAX_LENGTH: int = 512  # tokens per (query, passage) pair, prompt template included
    RERANKER_INSTRUCTION: str = ""  # Qwen3-Reranker task instruction; empty = EMBEDDING_QUERY_INSTRUCTION
    RERANKER_BATCH_SIZE: int = 8
    RERANK_MIN_SCORE: float = 0.1  # best reranker score below this -> "not found", LLM is not called
    # Final order = weighted reciprocal-rank fusion of the reranker rank and the hybrid search rank:
    #   w / (k + rerank_rank) + (1 - w) / (k + hybrid_rank)
    # so a passage the hybrid search ranks at the top is not buried by the reranker. w = 1: reranker order only.
    RERANK_FUSION_WEIGHT: float = 0.5
    RERANK_FUSION_K: int = 5  # small k = the top positions of each ranking weigh more

    # ------------------------------------------------- LLM-as-judge evaluation
    # false = the judge is turned off entirely: no judge LLM call, judge_mode of requests is
    # ignored, the judge controls are hidden in the UI. Only the heuristic evaluation remains.
    JUDGE_ENABLED: bool = False
    # Default mode when JUDGE_ENABLED=true:
    # off   : heuristic evaluation only
    # async : answer returned immediately, judged in a background worker (GET /evaluations/{id})
    # sync  : judged before the answer is returned (adds one LLM call of latency)
    JUDGE_MODE: str = "async"
    # The judge is a SEPARATE LLM from the generator: JUDGE_MODEL must be set explicitly
    # (it never falls back to the generator model).
    JUDGE_PROVIDER: str = ""  # empty -> LLM_PROVIDER
    JUDGE_MODEL: str = ""  # required for LLM-as-judge; should differ from the generator model
    JUDGE_SAMPLE_RATE: float = 1.0  # fraction of generated answers that are judged
    JUDGE_MAX_CONTEXT_TOKENS: int = 8000  # >= LLM_CONTEXT_MAX_TOKENS: the judge must see what the generator saw
    JUDGE_MAX_TOKENS: int = 4096  # reasoning models "think" before answering: a small budget returns nothing
    JUDGE_KEEP_RESULTS: int = 1000  # judgments kept in memory for the API

    # --------------------------------------------------------- User feedback
    FEEDBACK_PATH: str = "./data/feedback.jsonl"  # 👍/👎 ratings (JSON lines, survives restarts)
    RESPONSE_CACHE_SIZE: int = 500  # recent answers kept in memory so feedback can cite a response_id

    # ----------------------------------------------------------- Guardrails
    ENABLE_INPUT_VALIDATION: bool = True
    ENABLE_OUTPUT_FILTER: bool = True
    MAX_INPUT_LENGTH: int = 5000
    MAX_OUTPUT_LENGTH: int = 5000

    # -------------------------------------------------------------- Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"

    # -------------------------------------------------------------- Helpers
    @property
    def ocr_langs(self) -> List[str]:
        return split_csv(self.OCR_LANGS)

    @property
    def auto_ingest_paths(self) -> List[str]:
        paths: List[str] = []
        for value in (self.INGEST_PATHS, self.INGEST_PDF_PATHS, self.INGEST_DOCX_PATHS, self.INGEST_HTML_PATHS):
            paths.extend(split_csv(value))
        return list(dict.fromkeys(paths))

    @property
    def auto_ingest_urls(self) -> List[str]:
        return split_csv(self.INGEST_URLS)


settings = Settings()
