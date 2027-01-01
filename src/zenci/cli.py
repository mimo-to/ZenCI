from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
import tempfile
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import openai

from zenci.config import Settings, load_settings
from zenci.db import create_pool, verify_db_ready
from zenci.llm.router import ModelRouter, TierName, validate_tier_config
from zenci.observability import Observability
from zenci.observability import collect_secrets as _collect_secrets
from zenci.observability import redact_text as _redact
from zenci.retrieval.index import OpenAIEmbedder
from zenci.schemas import HITLApprovalDecision, RunCostLedger, _StrictModel

_AUTH_STATUS_RE = re.compile(r"\b(?:401|403)\b")


class _SmokeProbe(_StrictModel):
    ok: bool


_SMOKE_PROBE_TEXT = "zenci smoke-test connectivity probe"
_DB_OPEN_TIMEOUT_S = 5.0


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


async def _check_llm_tier(settings: Settings, tier: TierName) -> dict[str, Any]:
    prefix = f"{tier.upper()}_PRIMARY"
    attr = prefix.lower()
    missing = [
        f"{prefix}_{field.upper()}"
        for field in ("base_url", "api_key", "model")
        if not getattr(settings, f"{attr}_{field}")
    ]
    if missing:
        return {"ok": False, "error": f"{', '.join(missing)} not configured"}

    router: Any | None = None
    ledger = RunCostLedger(
        thread_id=str(uuid.uuid4()),
        max_budget_usd=settings.max_run_cost_usd,
        max_total_tokens=settings.max_total_tokens,
    )
    messages = [
        {"role": "system", "content": 'Connectivity probe. Return JSON matching {"ok": true}.'},
        {"role": "user", "content": "Respond with ok=true."},
    ]
    t0 = time.perf_counter()
    try:
        router = ModelRouter.from_settings(settings)
        probe = await router.complete_structured(
            tier, f"smoke_{tier}", messages, _SmokeProbe, ledger
        )
        if not probe.ok:
            return {"ok": False, "error": f"{tier} probe returned ok=false"}
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        last = ledger.call_records[-1] if ledger.call_records else None
        return {
            "ok": True,
            "model": last.model if last is not None else getattr(settings, f"{attr}_model"),
            "fallback_used": last.fallback_used if last is not None else False,
            "input_tokens": ledger.total_input_tokens,
            "output_tokens": ledger.total_output_tokens,
            "latency_ms": latency_ms,
        }
    except Exception as exc:
        msg = str(exc) or exc.__class__.__name__
        if _AUTH_STATUS_RE.search(msg):
            msg = f"{msg} (check {prefix}_API_KEY / provider auth headers)"
        return {"ok": False, "error": msg}
    finally:
        if router is not None and hasattr(router, "aclose"):
            await router.aclose()


async def _run_smoke_checks(settings: Settings, target: str) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    if target in ("db", "all"):
        checks["db"] = await _check_db(settings)
    if target in ("embeddings", "all"):
        checks["embeddings"] = await _check_embeddings(settings)
    if target in ("triage", "all"):
        checks["triage"] = await _check_llm_tier(settings, "triage")
    if target in ("patch", "all"):
        checks["patch"] = await _check_llm_tier(settings, "patch")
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
            if name == "db":
                detail = f"pgvector={item['pgvector_version']} {item['embedding_type']}"
            elif name == "embeddings":
                detail = f"model={item['model']} dim={item['dim']}"
            else:
                detail = (
                    f"model={item['model']} fallback={item['fallback_used']} "
                    f"tokens={item['input_tokens']}+{item['output_tokens']}"
                )
            print(f"{name}: ok ({detail}, {item['latency_ms']} ms)", file=sys.stderr)
        else:
            print(f"{name}: FAILED ({item['error']})", file=sys.stderr)


def _build_mcp_env(settings: Settings) -> dict[str, str]:
    from zenci.mcp_server import build_mcp_child_env

    env = dict(os.environ)
    if settings.database_url:
        env["DATABASE_URL"] = settings.database_url
    for field_name in (
        "embedding_base_url",
        "embedding_api_key",
        "embedding_model",
        "embedding_extra_headers_json",
    ):
        value = getattr(settings, field_name)
        if value is not None:
            env[field_name.upper()] = str(value)
    env["EMBEDDING_DIM"] = str(settings.embedding_dim)
    env["EMBEDDING_SEND_DIMENSIONS"] = str(settings.embedding_send_dimensions).lower()
    env["SANDBOX_IMAGE"] = settings.sandbox_image
    env["SANDBOX_TIMEOUT_S"] = str(settings.sandbox_timeout_s)
    env["SANDBOX_MEMORY"] = settings.sandbox_memory
    env["SANDBOX_CPUS"] = settings.sandbox_cpus
    env["SANDBOX_PIDS_LIMIT"] = str(settings.sandbox_pids_limit)
    env["SANDBOX_TMPFS_SIZE"] = settings.sandbox_tmpfs_size
    return build_mcp_child_env(env)


def _resolve_dev_task_dir(task_arg: str, settings: Settings) -> Path:
    candidate = Path(task_arg)
    target = candidate if candidate.is_dir() else settings.benchmarks_dir / "dev" / task_arg
    if not target.is_dir():
        raise ValueError(f"task not found: {task_arg!r}")
    holdout_root = (settings.benchmarks_dir / "holdout").resolve()
    if target.resolve().is_relative_to(holdout_root):
        raise ValueError(f"holdout tasks are forbidden for 'zenci run': {task_arg!r}")
    return target


def _cleanup_rebuilt_workspace(state: dict[str, Any] | None, skip_dir: Path | None = None) -> None:
    if not state:
        return
    ws_raw = state.get("workspace_path")
    if not ws_raw:
        return
    parent = Path(ws_raw).parent
    if skip_dir is not None and parent.resolve() == skip_dir.resolve():
        return
    if parent.name.startswith("zenci-") and not parent.is_symlink() and parent.exists():
        from zenci.sandbox import _remove_entry

        _remove_entry(parent)


async def _run_task_cli(
    settings: Settings, task_arg: str, thread_id: str
) -> tuple[int, dict[str, Any]]:
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    from zenci.db import migrate as db_migrate
    from zenci.evaluator import _init_git_workspace, _load_task, _run_git
    from zenci.graph.state import build_checkpointer_serde
    from zenci.graph.workflow import build_workflow, run_remediation, track_rebuilt_workspaces
    from zenci.mcp_server import mcp_stdio_session
    from zenci.patcher import _git_env
    from zenci.retrieval.index import get_commit_diff
    from zenci.sandbox import _remove_entry, capture_snapshot

    ledger = RunCostLedger(
        thread_id=thread_id,
        max_budget_usd=settings.max_run_cost_usd,
        max_total_tokens=settings.max_total_tokens,
    )
    task_dir = _resolve_dev_task_dir(task_arg, settings)
    loaded = _load_task(task_dir, "dev")
    spec = loaded.spec

    if not settings.database_url:
        raise ValueError("DATABASE_URL is required for 'zenci run'")
    if not settings.embedding_api_key:
        raise ValueError("EMBEDDING_API_KEY is required for 'zenci run'")
    validate_tier_config(settings)

    raw_ci_log = (task_dir / "ci_failure.log").read_text(encoding="utf-8")
    outer_tmp = Path(tempfile.mkdtemp(prefix="zenci-cli-"))
    workspace = outer_tmp / "workspace"
    snapshot_dir = outer_tmp / "snapshot"

    pool: Any | None = None
    embedder: Any | None = None
    router: Any | None = None
    obs: Observability | None = None
    result: dict[str, Any] | None = None
    with track_rebuilt_workspaces():
        try:
            obs = Observability.from_settings(settings)
            os.chmod(outer_tmp, 0o700)
            _init_git_workspace(loaded.repo_dir, workspace)
            capture_snapshot(workspace, snapshot_dir)
            commit_sha = _run_git(workspace, ("git", "rev-parse", "HEAD"), _git_env())
            commit_diff = get_commit_diff(workspace)

            pool = create_pool(settings.database_url, min_size=1, max_size=4)
            embedder = OpenAIEmbedder.from_settings(settings)
            router = ModelRouter.from_settings(settings)
            await pool.open(wait=True, timeout=_DB_OPEN_TIMEOUT_S)
            await db_migrate(pool)
            checkpointer = AsyncPostgresSaver(pool, serde=build_checkpointer_serde())
            await checkpointer.setup()

            graph = build_workflow(
                router=router,
                pool=pool,
                embedder=embedder,
                checkpointer=checkpointer,
                mcp_env=_build_mcp_env(settings),
                mcp_session_factory=mcp_stdio_session,
                dry_run_output_dir=settings.dry_run_output_dir,
                retrieval_max_context_tokens=settings.retrieval_max_context_tokens,
                retrieval_top_k=settings.retrieval_top_k,
                observability=obs,
                split="dev",
            )
            initial_state: dict[str, Any] = {
                "thread_id": thread_id,
                "repo_full_name": f"zenci-bench/{spec.task_id}",
                "commit_sha": commit_sha,
                "repo_source_dir": str(loaded.repo_dir),
                "workspace_path": str(workspace),
                "clean_snapshot_path": str(snapshot_dir),
                "allowlisted_paths": list(spec.allowlisted_paths),
                "pytest_args": list(spec.failing_test_args),
                "forbidden_patterns": list(spec.forbidden_patterns),
                "raw_ci_log": raw_ci_log,
                "commit_diff": commit_diff,
                "cost_ledger": ledger,
                "dry_run_output_dir": str(settings.dry_run_output_dir),
            }
            result = await run_remediation(graph, initial_state, thread_id=thread_id)
        finally:
            try:
                if obs is not None:
                    obs.flush()
            finally:
                try:
                    if router is not None and hasattr(router, "aclose"):
                        await router.aclose()
                finally:
                    try:
                        if embedder is not None and hasattr(embedder, "aclose"):
                            await embedder.aclose()
                    finally:
                        try:
                            if pool is not None:
                                await pool.close()
                        finally:
                            _cleanup_rebuilt_workspace(result, skip_dir=outer_tmp)
                            _remove_entry(outer_tmp)

    assert result is not None
    trace_url = obs.trace_url(thread_id) if obs is not None else None
    if result.get("__interrupt__"):
        return 0, {
            "status": "paused_hitl",
            "thread_id": thread_id,
            "state": result,
            "trace_url": trace_url,
        }
    status = str(result.get("terminal_status") or "unknown")
    rc = 0 if status in ("completed", "abstained") else 1
    return rc, {
        "status": status,
        "thread_id": thread_id,
        "state": result,
        "trace_url": trace_url,
    }


async def _hitl_decision_cli(
    settings: Settings,
    decision_name: Literal["approve", "reject"],
    thread_id: str,
    reviewer_id: str,
    comment: str | None,
) -> tuple[int, dict[str, Any]]:
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    from zenci.graph.state import build_checkpointer_serde
    from zenci.graph.workflow import (
        build_workflow,
        get_thread_state,
        resume_remediation,
        track_rebuilt_workspaces,
    )

    decision = HITLApprovalDecision(
        thread_id=thread_id,
        decision=decision_name,
        reviewer_id=reviewer_id,
        comment=comment,
        decided_at=datetime.now(UTC),
    )
    if not settings.database_url:
        raise ValueError(f"DATABASE_URL is required for 'zenci {decision_name}'")

    pool = create_pool(settings.database_url, min_size=1, max_size=2)
    obs: Observability | None = None
    result: dict[str, Any] | None = None
    with track_rebuilt_workspaces():
        try:
            obs = Observability.from_settings(settings)
            await pool.open(wait=True, timeout=_DB_OPEN_TIMEOUT_S)
            checkpointer = AsyncPostgresSaver(pool, serde=build_checkpointer_serde())
            await checkpointer.setup()
            graph = build_workflow(
                router=None,
                checkpointer=checkpointer,
                dry_run_output_dir=settings.dry_run_output_dir,
                observability=obs,
                split="dev",
            )
            snapshot = await get_thread_state(graph, thread_id)
            tasks = getattr(snapshot, "tasks", None) or ()
            is_paused = (
                snapshot is not None
                and bool(getattr(snapshot, "next", None))
                and any(bool(getattr(t, "interrupts", None)) for t in tasks)
            )
            if not is_paused:
                raise ValueError(f"thread {thread_id} is not paused at HITL approval")
            result = await resume_remediation(graph, decision)
        finally:
            try:
                if obs is not None:
                    obs.flush()
            finally:
                try:
                    await pool.close()
                finally:
                    _cleanup_rebuilt_workspace(result)

    assert result is not None
    trace_url = obs.trace_url(thread_id) if obs is not None else None
    status = str(result.get("terminal_status") or "unknown")
    return (0 if status == "completed" else 1), {
        "decision": decision_name,
        "thread_id": thread_id,
        "state": result,
        "trace_url": trace_url,
    }


def _print_run_output(payload: dict[str, Any], secrets: Sequence[str]) -> None:
    state: dict[str, Any] = payload["state"]
    ledger: RunCostLedger | None = state.get("cost_ledger")
    actual = ledger.actual_cost_usd if ledger is not None else 0.0
    paid = ledger.estimated_paid_equiv_usd if ledger is not None else 0.0
    tokens = (ledger.total_input_tokens + ledger.total_output_tokens) if ledger is not None else 0
    lines = [
        f"status={payload['status']} thread_id={payload['thread_id']} "
        f"actual_usd={actual:.6f} paid_equiv_usd={paid:.6f} tokens={tokens}",
    ]
    if payload["status"] == "paused_hitl":
        intr = state["__interrupt__"][0]
        val = getattr(intr, "value", intr)
        if isinstance(val, dict):
            lines.append(
                f"confidence={val.get('confidence')} "
                f"injection_detected={val.get('injection_detected')}"
            )
            if val.get("fix_summary"):
                lines.append(f"fix_summary={val['fix_summary']}")
            if val.get("unified_diff"):
                lines.append("--- unified_diff ---")
                lines.append(str(val["unified_diff"]).rstrip("\n"))
    else:
        lines.append(f"terminal_reason={state.get('terminal_reason')}")
    if payload.get("trace_url"):
        lines.append(f"trace_url={payload['trace_url']}")
    print(_redact("\n".join(lines), secrets))


def _print_decision_output(payload: dict[str, Any], secrets: Sequence[str]) -> None:
    state: dict[str, Any] = payload["state"]
    lines = [
        f"decision={payload['decision']} thread_id={payload['thread_id']} "
        f"terminal_status={state.get('terminal_status')} "
        f"terminal_reason={state.get('terminal_reason')}",
    ]
    if state.get("draft_pr_url"):
        lines.append(f"draft_pr_url={state['draft_pr_url']}")
    if payload.get("trace_url"):
        lines.append(f"trace_url={payload['trace_url']}")
    print(_redact("\n".join(lines), secrets))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zenci", description="ZenCI operator CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke = subparsers.add_parser(
        "smoke-test",
        help="Run read-only DB, live 1536-dim embedding, and LLM tier connectivity checks.",
    )
    smoke.add_argument(
        "--target",
        choices=("db", "embeddings", "triage", "patch", "all"),
        default="all",
        help="Subsystem to verify (default: all).",
    )
    smoke.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit redacted JSON report on stdout.",
    )

    run_cmd = subparsers.add_parser(
        "run",
        help="Run the 8-node remediation workflow for a Dev benchmark task.",
    )
    run_cmd.add_argument("--task", required=True, help="Task directory path or Dev task_id.")
    run_cmd.add_argument(
        "--thread-id",
        default=None,
        help="Optional UUIDv4 thread identifier (default: generated).",
    )

    for cmd_name in ("approve", "reject"):
        hitl = subparsers.add_parser(
            cmd_name,
            help=f"{cmd_name.capitalize()} a thread paused at await_approval.",
        )
        hitl.add_argument("thread_id", help="UUIDv4 thread identifier paused at HITL approval.")
        hitl.add_argument(
            "--reviewer",
            default=os.environ.get("USER") or "cli-operator",
            help="Reviewer identifier (default: $USER or 'cli-operator').",
        )
        hitl.add_argument("--comment", default=None, help="Optional reviewer comment.")

    serve = subparsers.add_parser(
        "serve",
        help="Run the FastAPI webhook service and single-worker PostgreSQL queue.",
    )
    serve.add_argument("--host", default=None, help="Bind host (default: ZENCI_API_HOST).")
    serve.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (default: ZENCI_API_PORT).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "smoke-test":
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

    if args.command in ("run", "approve", "reject", "serve"):
        from zenci.graph.state import ensure_runtime_env

        try:
            ensure_runtime_env()
        except Exception as exc:
            print(f"[ERROR] {_redact(str(exc), ())}", file=sys.stderr)
            return 1

        settings: Settings | None = None
        try:
            settings = load_settings()
            if args.command == "serve":
                import uvicorn

                from zenci.api.app import create_app
                from zenci.config import validate_serve_config

                validate_serve_config(settings)
                host = args.host if args.host is not None else settings.zenci_api_host
                port = args.port if args.port is not None else settings.zenci_api_port
                app = create_app(settings)
                config = uvicorn.Config(
                    app,
                    host=host,
                    port=port,
                    timeout_graceful_shutdown=max(1, math.ceil(settings.zenci_shutdown_timeout_s)),
                )
                uvicorn.Server(config).run()
                return 0
            if args.command == "run":
                thread_id = args.thread_id or str(uuid.uuid4())
                rc, payload = asyncio.run(_run_task_cli(settings, args.task, thread_id))
                _print_run_output(payload, _collect_secrets(settings))
                return rc
            rc, payload = asyncio.run(
                _hitl_decision_cli(
                    settings, args.command, args.thread_id, args.reviewer, args.comment
                )
            )
            _print_decision_output(payload, _collect_secrets(settings))
            return rc
        except Exception as exc:
            secrets = _collect_secrets(settings) if settings is not None else ()
            print(f"[ERROR] {_redact(str(exc), secrets)}", file=sys.stderr)
            return 1

    return 1
