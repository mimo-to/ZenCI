from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import unquote, urlsplit

import openai
from psycopg.conninfo import conninfo_to_dict

from zenci.config import Settings, load_settings, parse_extra_headers
from zenci.db import create_pool, verify_db_ready
from zenci.retrieval.index import OpenAIEmbedder

_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)\S+")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}")
_SMOKE_PROBE_TEXT = "zenci smoke-test connectivity probe"
_MIN_HEADER_SECRET_LEN = 4
_DB_OPEN_TIMEOUT_S = 5.0


def _collect_secrets(settings: Settings) -> list[str]:
    secrets: set[str] = set()
    if settings.embedding_api_key:
        secrets.add(settings.embedding_api_key)
    if settings.database_url:
        password: str | None = None
        try:
            password = urlsplit(settings.database_url).password
        except ValueError:
            password = None
        if not password:
            try:
                raw_pw = conninfo_to_dict(settings.database_url).get("password")
                if isinstance(raw_pw, str) and raw_pw:
                    password = raw_pw
            except Exception:
                password = None
        if password:
            secrets.add(password)
            decoded = unquote(password)
            if decoded:
                secrets.add(decoded)
    if settings.embedding_extra_headers_json:
        try:
            headers = parse_extra_headers(settings.embedding_extra_headers_json)
        except ValueError:
            headers = {}
        for value in headers.values():
            if not value:
                continue
            stripped = value.strip()
            if stripped.lower().startswith("bearer "):
                token = stripped[7:].strip()
                if len(token) >= _MIN_HEADER_SECRET_LEN:
                    secrets.add(token)
            if len(value) >= _MIN_HEADER_SECRET_LEN:
                secrets.add(value)
    return sorted(secrets, key=len, reverse=True)


def _redact(text: str, secrets: Sequence[str]) -> str:
    redacted = text
    for secret in secrets:
        redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _BEARER_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _SK_KEY_RE.sub("sk-[REDACTED]", redacted)
    return redacted


async def _check_db(settings: Settings) -> dict[str, Any]:
    if not settings.database_url:
        return {"ok": False, "error": "DATABASE_URL is not configured"}
    pool = create_pool(settings.database_url, min_size=1, max_size=2)
    t0 = time.perf_counter()
    try:
        await pool.open(wait=True, timeout=_DB_OPEN_TIMEOUT_S)
        health = await verify_db_ready(pool)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "pgvector_version": health.pgvector_version,
            "pg_trgm_installed": health.pg_trgm_installed,
            "embedding_type": health.embedding_type,
            "trgm_index_columns": list(health.trgm_index_columns),
            "latency_ms": latency_ms,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc) or exc.__class__.__name__}
    finally:
        await pool.close()


async def _check_embeddings(settings: Settings) -> dict[str, Any]:
    if not settings.embedding_model:
        return {"ok": False, "error": "EMBEDDING_MODEL is not configured"}
    if not settings.embedding_api_key:
        return {"ok": False, "error": "EMBEDDING_API_KEY is not configured"}
    embedder: Any | None = None
    t0 = time.perf_counter()
    try:
        embedder = OpenAIEmbedder.from_settings(settings)
        vectors = await embedder.embed([_SMOKE_PROBE_TEXT])
        if len(vectors) != 1 or len(vectors[0]) != settings.embedding_dim:
            got_dim = len(vectors[0]) if vectors else 0
            return {
                "ok": False,
                "error": f"expected 1 embedding of dim {settings.embedding_dim}, got dim {got_dim}",
            }
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "model": settings.embedding_model,
            "dim": len(vectors[0]),
            "latency_ms": latency_ms,
        }
    except openai.APIStatusError as exc:
        msg = str(exc) or f"HTTP {exc.status_code}"
        if exc.status_code in (401, 403):
            msg = f"{msg} (check EMBEDDING_API_KEY / provider auth headers)"
        return {"ok": False, "error": msg}
    except Exception as exc:
        return {"ok": False, "error": str(exc) or exc.__class__.__name__}
    finally:
        if embedder is not None and hasattr(embedder, "aclose"):
            await embedder.aclose()


async def _run_smoke_checks(settings: Settings, target: str) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    if target in ("db", "all"):
        checks["db"] = await _check_db(settings)
    if target in ("embeddings", "all"):
        checks["embeddings"] = await _check_embeddings(settings)
    return {
        "ok": all(item["ok"] for item in checks.values()),
        "target": target,
        "checks": checks,
    }


def _scrub_report(report: dict[str, Any], secrets: Sequence[str]) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    for name, item in report["checks"].items():
        clean = dict(item)
        if "error" in clean and isinstance(clean["error"], str):
            clean["error"] = _redact(clean["error"], secrets)
        checks[name] = clean
    return {"ok": report["ok"], "target": report["target"], "checks": checks}


def _print_human_summary(report: dict[str, Any]) -> None:
    for name, item in report["checks"].items():
        if item["ok"]:
            detail = (
                f"pgvector={item['pgvector_version']} {item['embedding_type']}"
                if name == "db"
                else f"model={item['model']} dim={item['dim']}"
            )
            print(f"{name}: ok ({detail}, {item['latency_ms']} ms)", file=sys.stderr)
        else:
            print(f"{name}: FAILED ({item['error']})", file=sys.stderr)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zenci", description="ZenCI operator CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke = subparsers.add_parser(
        "smoke-test",
        help="Run read-only DB and live 1536-dim embedding connectivity checks.",
    )
    smoke.add_argument(
        "--target",
        choices=("embeddings", "db", "all"),
        default="all",
        help="Subsystem to verify (default: all).",
    )
    smoke.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit redacted JSON report on stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command != "smoke-test":
        return 1

    try:
        settings = load_settings()
    except Exception as exc:
        err = _redact(str(exc), ())
        if args.as_json:
            print(json.dumps({"ok": False, "target": args.target, "error": err}))
        else:
            print(f"config: FAILED ({err})", file=sys.stderr)
        return 1

    secrets = _collect_secrets(settings)
    report = _scrub_report(asyncio.run(_run_smoke_checks(settings, args.target)), secrets)
    if args.as_json:
        print(json.dumps(report))
    else:
        _print_human_summary(report)
    return 0 if report["ok"] else 1
