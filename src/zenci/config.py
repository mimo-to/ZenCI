import json
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def parse_extra_headers(raw: str | None) -> dict[str, str]:
    if raw is None or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError("EMBEDDING_EXTRA_HEADERS_JSON must be valid JSON") from None
    if not isinstance(parsed, dict):
        raise ValueError("EMBEDDING_EXTRA_HEADERS_JSON must be a JSON object")
    headers: dict[str, str] = {}
    for key, value in parsed.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("EMBEDDING_EXTRA_HEADERS_JSON keys must be non-empty strings")
        if not isinstance(value, str):
            raise ValueError("EMBEDDING_EXTRA_HEADERS_JSON values must be strings")
        if any(ch in key for ch in ("\r", "\n", "\x00")) or any(
            ch in value for ch in ("\r", "\n", "\x00")
        ):
            raise ValueError(
                "EMBEDDING_EXTRA_HEADERS_JSON keys and values must not contain CR, LF, or NUL"
            )
        headers[key] = value
    return headers


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    sandbox_image: str = "zenci-sandbox:py313"
    sandbox_timeout_s: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    isolation_timeout_s: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    sandbox_memory: str = "512m"
    sandbox_cpus: str = "1"
    sandbox_pids_limit: int = Field(default=64, ge=1)
    sandbox_tmpfs_size: str = "64m"
    benchmarks_dir: Path = Path("benchmarks")
    database_url: str | None = None
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_model: str | None = None
    embedding_dim: int = Field(default=1536, ge=1536, le=1536)
    embedding_send_dimensions: bool = True
    embedding_extra_headers_json: str | None = None
    embedding_batch_size: int = Field(default=64, ge=1, le=512)
    embedding_timeout_s: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    embedding_max_attempts: int = Field(default=3, ge=1, le=5)
    embedding_input_usd_per_1m: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    embedding_estimated_paid_input_usd_per_1m: float = Field(
        default=0.02, ge=0.0, allow_inf_nan=False
    )
    retrieval_max_context_tokens: int = Field(default=12_000, ge=500)
    retrieval_rrf_k: int = Field(default=60, ge=1)
    retrieval_top_k: int = Field(default=8, ge=1, le=20)

    @field_validator(
        "database_url",
        "embedding_base_url",
        "embedding_api_key",
        "embedding_model",
        "embedding_extra_headers_json",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("embedding_dim", mode="before")
    @classmethod
    def _reject_bool_embedding_dim(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("embedding_dim must be an integer, not bool")
        return value


def load_settings() -> Settings:
    return Settings()
