"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration. All values come from env vars or .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/ai_visibility"
    database_url_sync: str = "postgresql://postgres:postgres@localhost:5432/ai_visibility"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # LLM keys
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # LLM model identifiers (pinned for reproducibility)
    openai_model: str = "gpt-4o"
    anthropic_model: str = "claude-sonnet-4-20250514"

    # Analysis defaults
    default_runs_per_prompt: int = 3
    llm_timeout_seconds: int = 60
    llm_max_retries: int = 3

    # Application
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000


settings = Settings()
