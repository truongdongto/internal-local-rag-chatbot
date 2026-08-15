from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

class Settings(BaseSettings):
    """Application settings"""
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore"  # tránh lỗi nếu .env có biến thừa không khai báo
    )

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    
    # LLM
    LLM_MODEL: str
    LLM_FOR_OPTIMIZATION: str # Use instruction model for better optimized response
    LLM_TEMPERATURE: float
    LLM_MAX_TOKENS: int
    LLM_NUM_GPU: int
    
    # Auto-ingest settings (comma-separated absolute paths or URLs)
    INGEST_PDF_PATHS: Optional[str] = ""
    INGEST_DOCX_PATHS: Optional[str] = ""
    INGEST_HTML_PATHS: Optional[str] = ""
    INGEST_URLS: Optional[str] = ""
    AUTO_INGEST_ON_START: bool = False
    
    # Embeddings
    EMBEDDING_MODEL: str
    EMBEDDING_DIMENSION: int = 512
    
    # Vector Database
    VECTOR_DB_TYPE: str = "chroma"
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    
    # Retrieval
    TOP_K_RESULTS: int = 5
    SIMILARITY_THRESHOLD: float = 0.5
    
    # Guardrails
    ENABLE_INPUT_VALIDATION: bool = True
    ENABLE_OUTPUT_FILTER: bool = True
    MAX_INPUT_LENGTH: int = 5000
    MAX_OUTPUT_LENGTH: int = 5000
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"

settings = Settings()
