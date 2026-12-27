from collections.abc import Mapping
from typing import Any


def _parse_bool(raw: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"invalid boolean value: {raw!r}")


def parse_env_overrides(environ: Mapping[str, str], prefix: str = "APP_") -> dict[str, Any]:
    """Parse recognized environment variables into a nested override dict."""
    overrides: dict[str, Any] = {}
    if f"{prefix}DEBUG" in environ:
        overrides["debug"] = _parse_bool(environ[f"{prefix}DEBUG"])
    if f"{prefix}PREFIX" in environ:
        overrides["prefix"] = environ[f"{prefix}PREFIX"]
    if f"{prefix}ALLOWED_HOSTS" in environ:
        raw_hosts = environ[f"{prefix}ALLOWED_HOSTS"].strip()
        overrides["allowed_hosts"] = (
            [h.strip() for h in raw_hosts.split(",") if h.strip()] if raw_hosts else []
        )

    http: dict[str, Any] = {}
    if f"{prefix}HTTP_RETRIES" in environ:
        http["retries"] = int(environ[f"{prefix}HTTP_RETRIES"])
    if f"{prefix}HTTP_TIMEOUT_S" in environ:
        http["timeout_s"] = int(environ[f"{prefix}HTTP_TIMEOUT_S"])
    if f"{prefix}HTTP_VERIFY_TLS" in environ:
        http["verify_tls"] = _parse_bool(environ[f"{prefix}HTTP_VERIFY_TLS"])
    if http:
        overrides["http"] = http
    return overrides
