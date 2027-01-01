import json
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_MIN_SERVE_SECRET_LEN = 16


def parse_allowed_repos(raw: str | None) -> frozenset[str]:
    if raw is None or not raw.strip():
        return frozenset()
    repos: set[str] = set()
    for item in raw.split(","):
        entry = item.strip()
        if not entry:
            continue
        parts = entry.split("/")
        if len(parts) != 2:
            raise ValueError(f"ZENCI_ALLOWED_REPOS entry must be owner/repo: {entry!r}")
        owner, repo = parts
        if owner in (".", "..") or repo in (".", ".."):
            raise ValueError(f"ZENCI_ALLOWED_REPOS entry must be valid owner/repo: {entry!r}")
        if not _REPO_SEGMENT_RE.match(owner) or not _REPO_SEGMENT_RE.match(repo):
            raise ValueError(f"ZENCI_ALLOWED_REPOS entry contains invalid characters: {entry!r}")
        repos.add(f"{owner.lower()}/{repo.lower()}")
    return frozenset(repos)


def parse_extra_headers(
    raw: str | None,
    *,
    env_name: str = "EMBEDDING_EXTRA_HEADERS_JSON",
) -> dict[str, str]:
    if raw is None or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError(f"{env_name} must be valid JSON") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"{env_name} must be a JSON object")
    headers: dict[str, str] = {}
    for key, value in parsed.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{env_name} keys must be non-empty strings")
        if not isinstance(value, str):
            raise ValueError(f"{env_name} values must be strings")
        if any(ch in key for ch in ("\r", "\n", "\x00")) or any(
            ch in value for ch in ("\r", "\n", "\x00")
        ):
            raise ValueError(f"{env_name} keys and values must not contain CR, LF, or NUL")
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

    triage_primary_base_url: str | None = None
    triage_primary_api_key: str | None = None
    triage_primary_model: str | None = None
    triage_primary_extra_headers_json: str | None = None
    triage_primary_input_usd_per_1m: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    triage_primary_output_usd_per_1m: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    triage_primary_estimated_paid_input_usd_per_1m: float = Field(
        default=0.0, ge=0.0, allow_inf_nan=False
    )
    triage_primary_estimated_paid_output_usd_per_1m: float = Field(
        default=0.0, ge=0.0, allow_inf_nan=False
    )

    triage_fallback_base_url: str | None = None
    triage_fallback_api_key: str | None = None
    triage_fallback_model: str | None = None
    triage_fallback_extra_headers_json: str | None = None
    triage_fallback_input_usd_per_1m: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    triage_fallback_output_usd_per_1m: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    triage_fallback_estimated_paid_input_usd_per_1m: float = Field(
        default=0.0, ge=0.0, allow_inf_nan=False
    )
    triage_fallback_estimated_paid_output_usd_per_1m: float = Field(
        default=0.0, ge=0.0, allow_inf_nan=False
    )

    patch_primary_base_url: str | None = None
    patch_primary_api_key: str | None = None
    patch_primary_model: str | None = None
    patch_primary_extra_headers_json: str | None = None
    patch_primary_input_usd_per_1m: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    patch_primary_output_usd_per_1m: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    patch_primary_estimated_paid_input_usd_per_1m: float = Field(
        default=0.0, ge=0.0, allow_inf_nan=False
    )
    patch_primary_estimated_paid_output_usd_per_1m: float = Field(
        default=0.0, ge=0.0, allow_inf_nan=False
    )

    patch_fallback_base_url: str | None = None
    patch_fallback_api_key: str | None = None
    patch_fallback_model: str | None = None
    patch_fallback_extra_headers_json: str | None = None
    patch_fallback_input_usd_per_1m: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    patch_fallback_output_usd_per_1m: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    patch_fallback_estimated_paid_input_usd_per_1m: float = Field(
        default=0.0, ge=0.0, allow_inf_nan=False
    )
    patch_fallback_estimated_paid_output_usd_per_1m: float = Field(
        default=0.0, ge=0.0, allow_inf_nan=False
    )

    triage_timeout_s: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    patch_timeout_s: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    triage_max_attempts: int = Field(default=3, ge=1, le=5)
    patch_max_attempts: int = Field(default=3, ge=1, le=5)
    triage_max_output_tokens: int = Field(default=2_048, ge=128)
    patch_max_output_tokens: int = Field(default=4_096, ge=256)
    max_run_cost_usd: float = Field(default=0.50, gt=0, allow_inf_nan=False)
    max_total_tokens: int = Field(default=120_000, ge=1_000)
    dry_run_output_dir: Path = Path(".zenci/dry-run")
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_base_url: str | None = None
    langfuse_tracing_enabled: bool = True
    eval_artifacts_dir: Path = Path(".zenci/evals")

    zenci_api_key: str | None = None
    github_webhook_secret: str | None = None
    github_token: str | None = None
    zenci_allowed_repos: str | None = None
    github_api_base_url: str = "https://api.github.com"
    github_git_base_url: str = "https://github.com"
    zenci_default_allowlisted_paths: str = "**/*.py"
    zenci_api_host: str = "127.0.0.1"
    zenci_pr_mode: Literal["dry-run", "live"] = "dry-run"
    zenci_queue_poll_interval_s: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    zenci_shutdown_timeout_s: float = Field(default=30.0, ge=1.0, allow_inf_nan=False)
    zenci_api_port: int = Field(default=8000, ge=1, le=65535)
    zenci_max_webhook_bytes: int = Field(default=2_097_152, ge=1024)
    zenci_db_pool_max_size: int = Field(default=8, ge=2, le=32)

    @field_validator(
        "database_url",
        "embedding_base_url",
        "embedding_api_key",
        "embedding_model",
        "embedding_extra_headers_json",
        "triage_primary_base_url",
        "triage_primary_api_key",
        "triage_primary_model",
        "triage_primary_extra_headers_json",
        "triage_fallback_base_url",
        "triage_fallback_api_key",
        "triage_fallback_model",
        "triage_fallback_extra_headers_json",
        "patch_primary_base_url",
        "patch_primary_api_key",
        "patch_primary_model",
        "patch_primary_extra_headers_json",
        "patch_fallback_base_url",
        "patch_fallback_api_key",
        "patch_fallback_model",
        "patch_fallback_extra_headers_json",
        "langfuse_public_key",
        "langfuse_secret_key",
        "langfuse_base_url",
        "zenci_api_key",
        "github_webhook_secret",
        "github_token",
        "zenci_allowed_repos",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "embedding_dim",
        "triage_max_attempts",
        "patch_max_attempts",
        "triage_max_output_tokens",
        "patch_max_output_tokens",
        "max_total_tokens",
        "zenci_api_port",
        "zenci_max_webhook_bytes",
        "zenci_db_pool_max_size",
        mode="before",
    )
    @classmethod
    def _reject_bool_int(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be an integer, not bool")
        return value


def validate_serve_config(
    settings: Settings,
    *,
    allow_insecure_github_urls: bool = False,
) -> None:
    if not settings.database_url:
        raise ValueError("DATABASE_URL is required for zenci serve")
    if not settings.zenci_api_key or len(settings.zenci_api_key) < _MIN_SERVE_SECRET_LEN:
        raise ValueError(
            f"ZENCI_API_KEY is required and must be at least {_MIN_SERVE_SECRET_LEN} characters"
        )
    if (
        not settings.github_webhook_secret
        or len(settings.github_webhook_secret) < _MIN_SERVE_SECRET_LEN
    ):
        raise ValueError(
            "GITHUB_WEBHOOK_SECRET is required and must be at least "
            f"{_MIN_SERVE_SECRET_LEN} characters"
        )
    allowed_repos = parse_allowed_repos(settings.zenci_allowed_repos)
    if not allowed_repos:
        raise ValueError("ZENCI_ALLOWED_REPOS must contain at least one owner/repo entry")
    if settings.zenci_pr_mode == "live" and not settings.github_token:
        raise ValueError("GITHUB_TOKEN is required when ZENCI_PR_MODE=live")
    if not settings.embedding_model:
        raise ValueError("EMBEDDING_MODEL is required for zenci serve")
    if not settings.embedding_api_key:
        raise ValueError("EMBEDDING_API_KEY is required for zenci serve")

    from zenci.llm.router import validate_tier_config

    validate_tier_config(settings, ("triage", "patch"))

    if not allow_insecure_github_urls:
        for env_name, raw_url in (
            ("GITHUB_API_BASE_URL", settings.github_api_base_url),
            ("GITHUB_GIT_BASE_URL", settings.github_git_base_url),
        ):
            parsed = urlsplit(raw_url)
            if parsed.scheme != "https" or not parsed.netloc:
                raise ValueError(f"{env_name} must use https:// scheme")


def load_settings() -> Settings:
    return Settings()
