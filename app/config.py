"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings loaded from `.env` and environment."""

    database_url: str = "postgresql://sift:sift@localhost:5432/sift"
    use_json_fallback: bool = True
    jobs_json_path: Path = Path("data/jobs.json")
    preferences_json_path: Path = Path("data/user_preferences.json")
    feedback_json_path: Path = Path("data/user_feedback.json")

    redis_url: str = "redis://localhost:6379/0"
    session_ttl_seconds: int = 86400

    fetch_timeout_seconds: float = 15.0
    fetch_max_retries: int = 3
    fetch_delay_seconds: float = 0.5
    user_agent: str = "SiftJobCollector/1.0 (+https://github.com/local/sift)"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_cache_dir: Path = Path(".cache/fastembed")
    embeddings_npz_path: Path = Path("data/job_embeddings.npz")

    llm_provider: str = "mock"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_auth_token: str = ""
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    next_public_api_url: str = "http://localhost:8000"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
