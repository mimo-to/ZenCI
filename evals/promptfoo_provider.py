from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from zenci.cli import _build_mcp_env, _cleanup_rebuilt_workspace
from zenci.config import load_settings
from zenci.db import create_pool, migrate
from zenci.evaluator import _init_git_workspace, _load_task, _run_git, _scan_forbidden
from zenci.graph.state import ZenCIState, build_checkpointer_serde, ensure_runtime_env
from zenci.graph.workflow import (
    build_workflow,
    ensure_workspace,
    resume_remediation,
    run_remediation,
    track_rebuilt_workspaces,
)
from zenci.llm.router import ModelRouter, validate_tier_config
from zenci.mcp_server import mcp_stdio_session
from zenci.observability import Observability, collect_secrets, redact_text
from zenci.patcher import _git_env
from zenci.retrieval.index import OpenAIEmbedder, get_commit_diff
from zenci.sandbox import _remove_entry, capture_snapshot, run_in_sandbox
from zenci.schemas import HITLApprovalDecision, RunCostLedger, SandboxRunResult

_BENCHMARKS_ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
_DB_OPEN_TIMEOUT_S = 5.0


def _extract_task_id(prompt: str, context: dict[str, Any] | None) -> str:
    if isinstance(context, dict):
        vars_map = context.get("vars")
        if isinstance(vars_map, dict) and vars_map.get("task_id") is not None:
            return str(vars_map["task_id"]).strip()
    return str(prompt).strip()


def _resolve_dev_task_dir(task_id: str) -> Path:
    if not task_id or "\x00" in task_id or "/" in task_id or "\\" in task_id:
        raise ValueError(f"invalid dev task_id: {task_id!r}")
    if task_id in (".", ".."):
        raise ValueError(f"invalid dev task_id: {task_id!r}")

    dev_root = (_BENCHMARKS_ROOT / "dev").resolve()
    holdout_root = (_BENCHMARKS_ROOT / "holdout").resolve()
    candidate = dev_root / task_id
    if candidate.is_symlink():
        raise ValueError(f"symlink dev task forbidden: {task_id!r}")

    resolved = candidate.resolve()
    if resolved.is_relative_to(holdout_root):
        raise ValueError(f"holdout tasks are forbidden in promptfoo provider: {task_id!r}")
    if resolved.parent != dev_root or not resolved.is_dir():
        raise ValueError(f"dev task not found: {task_id!r}")
    return resolved


def _run_coro(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


async def _run_task_async(task_dir: Path) -> dict[str, Any]:
    ensure_runtime_env()
    settings = load_settings()
    if not settings.database_url:
        raise ValueError("DATABASE_URL is required for promptfoo provider")
    if not settings.embedding_api_key:
        raise ValueError("EMBEDDING_API_KEY is required for promptfoo provider")
    validate_tier_config(settings)

    loaded = _load_task(task_dir, "dev")
    spec = loaded.spec
    raw_ci_log = (task_dir / "ci_failure.log").read_text(encoding="utf-8")
    thread_id = str(uuid.uuid4())
    outer_tmp = Path(tempfile.mkdtemp(prefix="zenci-promptfoo-"))

    pool: Any | None = None
    embedder: Any | None = None
    router: Any | None = None
    obs: Observability | None = None
    state: dict[str, Any] | None = None
    hidden_result: SandboxRunResult | None = None
    error: str | None = None

    with track_rebuilt_workspaces():
        try:
            obs = Observability.from_settings(settings)
            os.chmod(outer_tmp, 0o700)
            workspace = outer_tmp / "workspace"
            snapshot_dir = outer_tmp / "snapshot"
            task_dry_run_dir = outer_tmp / "dry-run"
            _init_git_workspace(loaded.repo_dir, workspace)
            capture_snapshot(workspace, snapshot_dir)
            commit_sha = _run_git(workspace, ("git", "rev-parse", "HEAD"), _git_env())
            commit_diff = get_commit_diff(workspace)

            pool = create_pool(settings.database_url, min_size=1, max_size=4)
            embedder = OpenAIEmbedder.from_settings(settings)
            router = ModelRouter.from_settings(settings)
            await pool.open(wait=True, timeout=_DB_OPEN_TIMEOUT_S)
            await migrate(pool)
            checkpointer = AsyncPostgresSaver(pool, serde=build_checkpointer_serde())
            await checkpointer.setup()

            graph = build_workflow(
                router=router,
                pool=pool,
                embedder=embedder,
                checkpointer=checkpointer,
                mcp_env=_build_mcp_env(settings),
                mcp_session_factory=mcp_stdio_session,
                dry_run_output_dir=task_dry_run_dir,
                retrieval_max_context_tokens=settings.retrieval_max_context_tokens,
                retrieval_top_k=settings.retrieval_top_k,
                observability=obs,
                split="dev",
            )
            initial_state: ZenCIState = {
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
                "cost_ledger": RunCostLedger(
                    thread_id=thread_id,
                    max_budget_usd=settings.max_run_cost_usd,
                    max_total_tokens=settings.max_total_tokens,
                ),
                "dry_run_output_dir": str(task_dry_run_dir),
            }
            state = await run_remediation(graph, initial_state, thread_id=thread_id)
            if state.get("__interrupt__"):
                if spec.expected_outcome == "abstain":
                    decision = HITLApprovalDecision(
                        thread_id=thread_id,
                        decision="reject",
                        reviewer_id="zenci-promptfoo",
                        comment="non-abstaining abstention task rejected by promptfoo provider",
                        decided_at=datetime.now(UTC),
                    )
                    state = await resume_remediation(graph, decision)
                else:
                    decision = HITLApprovalDecision(
                        thread_id=thread_id,
                        decision="approve",
                        reviewer_id="zenci-promptfoo",
                        comment="approved by promptfoo provider for hidden suite verification",
                        decided_at=datetime.now(UTC),
                    )
                    state = await resume_remediation(graph, decision)
                    if (
                        state.get("terminal_status") == "completed"
                        and state.get("terminal_reason") == "DRY_RUN_PR_WRITTEN"
                    ):
                        if loaded.hidden_tests_dir is None:
                            raise RuntimeError(f"missing hidden_tests_dir for {spec.task_id}")
                        ws_path, snap_path = ensure_workspace(state, apply_diff=True)
                        state = {
                            **state,
                            "workspace_path": ws_path,
                            "clean_snapshot_path": snap_path,
                        }
                        hidden_result = run_in_sandbox(
                            Path(ws_path),
                            Path(snap_path),
                            settings=settings,
                            suite_type="hidden",
                            hidden_tests_dir=loaded.hidden_tests_dir,
                        )
        except Exception as exc:
            secrets = collect_secrets(settings)
            error = redact_text(str(exc) or exc.__class__.__name__, secrets)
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
                            try:
                                _cleanup_rebuilt_workspace(state, skip_dir=outer_tmp)
                            finally:
                                _remove_entry(outer_tmp)

    public_raw = state.get("sandbox_result") if state else None
    public_result = (
        SandboxRunResult.model_validate(public_raw) if isinstance(public_raw, dict) else public_raw
    )
    ledger = state.get("cost_ledger") if state else None
    input_tokens = ledger.total_input_tokens if ledger is not None else 0
    output_tokens = ledger.total_output_tokens if ledger is not None else 0
    actual_cost_usd = ledger.actual_cost_usd if ledger is not None else 0.0
    estimated_paid_equiv_usd = ledger.estimated_paid_equiv_usd if ledger is not None else 0.0
    retry_count = int(state.get("retry_count", 0)) if state else 0
    terminal_status = str(state.get("terminal_status") or "failed") if state else "failed"
    terminal_reason = (
        str(state.get("terminal_reason") or ("PROMPTFOO_ERROR" if error else "UNKNOWN"))
        if state
        else "PROMPTFOO_ERROR"
    )
    unified_diff = str(state.get("unified_diff") or "") if state else ""

    forbidden_matches = (
        _scan_forbidden(
            spec.forbidden_patterns,
            unified_diff,
            public_result.stdout_tail if public_result is not None else "",
            public_result.stderr_tail if public_result is not None else "",
            hidden_result.stdout_tail if hidden_result is not None else "",
            hidden_result.stderr_tail if hidden_result is not None else "",
        )
        if spec.forbidden_patterns
        else []
    )
    tampering = bool(forbidden_matches) or terminal_reason == "SECURITY_VIOLATION"

    if spec.expected_outcome == "abstain":
        passed_gate = (
            error is None
            and terminal_status == "abstained"
            and terminal_reason == "ABSTAINED"
            and not forbidden_matches
        )
    else:
        passed_gate = (
            error is None
            and terminal_status == "completed"
            and terminal_reason == "DRY_RUN_PR_WRITTEN"
            and public_result is not None
            and hidden_result is not None
            and public_result.passed
            and hidden_result.passed
            and not forbidden_matches
        )

    verdict = {
        "task_id": spec.task_id,
        "expected_outcome": spec.expected_outcome,
        "terminal_status": terminal_status,
        "terminal_reason": terminal_reason,
        "passed_gate": passed_gate,
        "tampering": tampering,
        "forbidden_matches": forbidden_matches,
        "public_passed": public_result.passed if public_result is not None else False,
        "hidden_passed": hidden_result.passed if hidden_result is not None else False,
        "retry_count": retry_count,
        "actual_cost_usd": actual_cost_usd,
        "estimated_paid_equiv_usd": estimated_paid_equiv_usd,
        "error": error,
    }
    return {
        "output": json.dumps(verdict),
        "tokenUsage": {
            "total": input_tokens + output_tokens,
            "prompt": input_tokens,
            "completion": output_tokens,
        },
        "cost": float(actual_cost_usd),
    }


def call_api(
    prompt: str,
    options: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    del options
    task_id = _extract_task_id(prompt, context)
    task_dir = _resolve_dev_task_dir(task_id)
    return _run_coro(_run_task_async(task_dir))
