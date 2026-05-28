from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocIntel Agent"
    app_version: str = "2.0.0"
    environment: str = Field(default="development", alias="ENVIRONMENT")
    debug: bool = Field(default=False, alias="DEBUG")

    # LLM — provider-agnostic: works with Ollama, vLLM, llama.cpp, or OpenAI
    llm_base_url: str = Field(
        default="http://localhost:11434/v1",
        alias="LLM_BASE_URL",
    )
    llm_model: str = Field(default="qwen3:14b", alias="LLM_MODEL")
    llm_api_key: str = Field(default="ollama", alias="LLM_API_KEY")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=4096, alias="LLM_MAX_TOKENS")
    llm_request_timeout: int = Field(default=120, alias="LLM_REQUEST_TIMEOUT")

    # Planner LLM — optional smaller model for structured JSON planning step
    planner_model: str = Field(default="", alias="PLANNER_MODEL")
    planner_json_retries: int = Field(default=2, alias="PLANNER_JSON_RETRIES")

    # Embeddings
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )
    chunk_size: int = Field(default=800, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")
    retrieval_top_k: int = Field(default=5, alias="RETRIEVAL_TOP_K")
    retrieval_score_threshold: float = Field(
        default=0.30, alias="RETRIEVAL_SCORE_THRESHOLD"
    )
    min_relevant_docs: int = Field(default=2, alias="MIN_RELEVANT_DOCS")

    # Storage
    chroma_persist_dir: Path = Field(
        default=BASE_DIR / "data" / "vectorstore",
        alias="CHROMA_PERSIST_DIR",
    )
    upload_dir: Path = Field(default=BASE_DIR / "data" / "uploads", alias="UPLOAD_DIR")
    max_upload_mb: int = Field(default=25, alias="MAX_UPLOAD_MB")

    # Agent behaviour
    agent_max_iterations: int = Field(default=5, alias="AGENT_MAX_ITERATIONS")
    session_ttl_minutes: int = Field(default=60, alias="SESSION_TTL_MINUTES")
    rate_limit_per_minute: int = Field(default=30, alias="RATE_LIMIT_PER_MINUTE")

    # Web scraper
    scraper_timeout: int = Field(default=30, alias="SCRAPER_TIMEOUT")
    scraper_max_pages: int = Field(default=20, alias="SCRAPER_MAX_PAGES")
    scraper_user_agent: str = Field(
        default="DocIntelBot/2.0 (research-assistant)",
        alias="SCRAPER_USER_AGENT",
    )

    # API
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_base_url: str = Field(default="http://localhost:8000", alias="API_BASE_URL")
    cors_origins: str = Field(default="*", alias="CORS_ORIGINS")


@lru_cache
def get_settings() -> Settings:
    return Settings()
