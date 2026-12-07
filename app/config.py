from pathlib import Path
import secrets
from typing import Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Production RAG Service"
    data_dir: Path = Field(default=Path("data"))
    embedding_model: str = "intfloat/e5-small-v2"
    embedding_provider: str = "local"
    cohere_api_key: str | None = None
    cohere_embedding_model: str = "embed-multilingual-light-v3.0"
    embedding_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-20b"
    web_search_enabled: bool = False
    web_search_provider: str = "tavily"
    tavily_api_key: str | None = None
    web_search_max_results: int = Field(default=5, ge=1, le=10)
    web_search_timeout_seconds: float = Field(default=10.0, gt=0, le=30)
    web_search_max_retries: int = Field(default=1, ge=0, le=3)
    web_search_max_tool_calls: int = Field(default=2, ge=1, le=3)
    gemini_input_cost_per_million: float | None = Field(default=None, ge=0)
    gemini_output_cost_per_million: float | None = Field(default=None, ge=0)
    jwt_secret_key: str = Field(
        default_factory=lambda: secrets.token_urlsafe(48),
        min_length=32,
    )
    jwt_access_token_minutes: int = Field(default=60, gt=0, le=1440)
    llm_temperature: float = Field(default=0.0, ge=0, le=2)
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    provider_max_retries: int = Field(default=2, ge=0, le=5)
    max_upload_mb: int = 25
    max_question_chars: int = 2000
    top_k: int = 5
    min_retrieval_score: float | None = Field(default=0.84, ge=-1, le=1)
    max_requests_per_minute: int = Field(default=60, gt=0)
    chunk_size: int = 500
    chunk_overlap: int = 100

    @model_validator(mode="after")
    def validate_web_search_configuration(self) -> Self:
        if not self.web_search_enabled:
            return self
        if self.web_search_provider.casefold() != "tavily":
            raise ValueError("WEB_SEARCH_PROVIDER must be 'tavily'")
        if not self.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is required when WEB_SEARCH_ENABLED=true"
            )
        if not self.tavily_api_key:
            raise ValueError(
                "TAVILY_API_KEY is required when WEB_SEARCH_ENABLED=true"
            )
        return self


settings = Settings()
