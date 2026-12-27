from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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


def load_settings() -> Settings:
    return Settings()
