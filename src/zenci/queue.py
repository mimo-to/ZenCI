from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from psycopg_pool import AsyncConnectionPool

from zenci.config import Settings, parse_allowed_repos
from zenci.graph.state import ZenCIState
from zenci.graph.workflow import (
    DEFAULT_RECURSION_LIMIT,
    build_workflow,
    run_remediation,
    track_rebuilt_workspaces,
)
from zenci.mcp_server import mcp_stdio_session
from zenci.observability import Observability, collect_secrets, redact_text, redact_value
from zenci.sandbox import _remove_entry
from zenci.schemas import AuditEventRecord, AuditEventType, JobRecord, JobStatus, RunCostLedger

_logger = logging.getLogger(__name__)
_TERMINAL_STATUSES = frozenset({"completed", "abstained", "failed"})
_VALID_JOB_STATUSES = frozenset(
    {"queued", "running", "paused_hitl", "completed", "abstained", "failed"}
)


def compute_idempotency_key(repo_full_name: str, head_sha: str, workflow_run_id: int) -> str:
    raw = f"{repo_full_name.lower()}:{head_sha.lower()}:{workflow_run_id}".encode()
    return hashlib.sha256(raw).hexdigest()


def _parse_allowlisted_paths(raw: str) -> list[str]:
    paths = [item.strip() for item in raw.split(",") if item.strip()]
    return paths or ["**/*.py"]


def build_live_initial_state(
    job: JobRecord,
    raw_ci_log: str,
    *,
    allowlisted_paths: Sequence[str] | None = None,
    commit_diff: str = "",
    dry_run_output_dir: Path | str = Path(".zenci/dry-run"),
) -> ZenCIState:
    paths = list(allowlisted_paths) if allowlisted_paths else ["**/*.py"]
    return {
        "thread_id": job.thread_id,
        "repo_full_name": job.repo_full_name,
        "commit_sha": job.head_sha,
        "base_branch": job.base_branch,
        "workflow_run_id": job.workflow_run_id,
        "allowlisted_paths": paths,
        # mcp_server.validate_pytest_args() restricts non-flag targets to tests/public/.
        "pytest_args": ["-q"],
        "forbidden_patterns": [],
        "raw_ci_log": raw_ci_log,
        "commit_diff": commit_diff,
        "retry_count": 0,
        "error_delta": "",
        "unified_diff": "",
        "cost_ledger": RunCostLedger(thread_id=job.thread_id),
        "injection_detected": False,
        "dry_run_output_dir": str(dry_run_output_dir),
    }


def make_github_workspace_rebuilder(
    github_client: Any,
) -> Callable[[Mapping[str, Any]], tuple[Path, Path]]:
    def _rebuild(state: Mapping[str, Any]) -> tuple[Path, Path]:
        outer_tmp = Path(tempfile.mkdtemp(prefix="zenci-"))
        ws = outer_tmp / "workspace"
        try:
            github_client.clone_at_commit_sync(
                state["repo_full_name"],
                state["commit_sha"],
                ws,
            )
            return outer_tmp, ws
        except BaseException:
            _remove_entry(outer_tmp)
            raise

    return _rebuild


def _row_to_job(row: Mapping[str, Any]) -> JobRecord:
    return JobRecord(
        thread_id=str(row["thread_id"]),
        idempotency_key=str(row["idempotency_key"]),
        repo_full_name=str(row["repo_full_name"]),
        head_sha=str(row["head_sha"]),
        base_branch=str(row["base_branch"]),
        workflow_run_id=int(row["workflow_run_id"]),
        delivery_id=row.get("delivery_id"),
        status=row["status"],
        branch_name=row.get("branch_name"),
        draft_pr_url=row.get("draft_pr_url"),
        draft_pr_number=row.get("draft_pr_number"),
        terminal_reason=row.get("terminal_reason"),
        error_message=row.get("error_message"),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        started_at=row.get("started_at"),
        completed_at=row.get("completed_at"),
    )


def _row_to_audit(row: Mapping[str, Any]) -> AuditEventRecord:
    payload = row.get("payload")
    if isinstance(payload, str):
        payload = json.loads(payload)
    return AuditEventRecord(
        audit_id=int(row["audit_id"]),
        thread_id=str(row["thread_id"]),
        event_type=row["event_type"],
        payload=dict(payload) if isinstance(payload, Mapping) else {},
        trace_url=row.get("trace_url"),
        created_at=row["created_at"],
    )


class JobQueue:
    def __init__(
        self,
        pool: AsyncConnectionPool[Any],
        *,
        secrets: Sequence[str] = (),
    ) -> None:
        self._pool = pool
        self._secrets = tuple(secrets)

    def _redact_opt(self, text: str | None) -> str | None:
        if text is None:
            return None
        return redact_text(text, self._secrets)

    def _redact_payload(self, payload: Mapping[str, Any] | None) -> dict[str, Any]:
        if not payload:
            return {}
        return redact_value(dict(payload), self._secrets)

    async def enqueue_webhook_job(
        self,
        *,
        repo_full_name: str,
        head_sha: str,
        base_branch: str,
        workflow_run_id: int,
        delivery_id: str | None = None,
        thread_id: str | None = None,
    ) -> tuple[JobRecord, bool]:
        tid = thread_id or str(uuid.uuid4())
        key = compute_idempotency_key(repo_full_name, head_sha, workflow_run_id)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO jobs (
                            thread_id,
                            idempotency_key,
                            repo_full_name,
                            head_sha,
                            base_branch,
                            workflow_run_id,
                            delivery_id,
                            status
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, 'queued')
                        ON CONFLICT (idempotency_key) DO NOTHING
                        RETURNING *
                        """,
                        (
                            tid,
                            key,
                            repo_full_name,
                            head_sha.lower(),
                            base_branch,
                            workflow_run_id,
                            delivery_id,
                        ),
                    )
                    inserted = await cur.fetchone()
                    if inserted is not None:
                        return _row_to_job(inserted), False

                    await cur.execute(
                        "SELECT * FROM jobs WHERE idempotency_key = %s",
                        (key,),
                    )
                    existing = await cur.fetchone()
                    if existing is None:
                        raise RuntimeError(f"failed to fetch existing job for key {key}")
                    return _row_to_job(existing), True

    async def get_job(self, thread_id: str) -> JobRecord | None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT * FROM jobs WHERE thread_id = %s", (thread_id,))
                row = await cur.fetchone()
                return _row_to_job(row) if row is not None else None

    async def claim_next_job(self) -> JobRecord | None:
        # Pool runs with autocommit=True; explicit transaction holds SKIP LOCKED atomically.
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE jobs
                        SET status = 'running',
                            started_at = COALESCE(started_at, NOW()),
                            updated_at = NOW()
                        WHERE thread_id = (
                            SELECT thread_id FROM jobs
                            WHERE status = 'queued'
                            ORDER BY created_at ASC
                            FOR UPDATE SKIP LOCKED
                            LIMIT 1
                        )
                        RETURNING *
                        """
                    )
                    row = await cur.fetchone()
                    return _row_to_job(row) if row is not None else None

    async def list_running_jobs(self) -> list[JobRecord]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT * FROM jobs WHERE status = 'running' ORDER BY created_at ASC"
                )
                rows = await cur.fetchall()
                return [_row_to_job(row) for row in rows]

    async def update_job_status(
        self,
        thread_id: str,
        status: JobStatus,
        *,
        branch_name: str | None = None,
        draft_pr_url: str | None = None,
        draft_pr_number: int | None = None,
        terminal_reason: str | None = None,
        error_message: str | None = None,
        clear_error: bool = False,
    ) -> JobRecord | None:
        is_terminal = status in _TERMINAL_STATUSES
        redacted_error = self._redact_opt(error_message)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE jobs
                        SET status = %s,
                            branch_name = COALESCE(%s, branch_name),
                            draft_pr_url = COALESCE(%s, draft_pr_url),
                            draft_pr_number = COALESCE(%s, draft_pr_number),
                            terminal_reason = COALESCE(%s, terminal_reason),
                            error_message = CASE
                                WHEN %s THEN NULL
                                ELSE COALESCE(%s, error_message)
                            END,
                            updated_at = NOW(),
                            completed_at = CASE
                                WHEN %s THEN COALESCE(completed_at, NOW())
                                ELSE completed_at
                            END
                        WHERE thread_id = %s
                        RETURNING *
                        """,
                        (
                            status,
                            branch_name,
                            draft_pr_url,
                            draft_pr_number,
                            terminal_reason,
                            clear_error,
                            redacted_error,
                            is_terminal,
                            thread_id,
                        ),
                    )
                    row = await cur.fetchone()
                    return _row_to_job(row) if row is not None else None

    async def record_audit_event(
        self,
        thread_id: str,
        event_type: AuditEventType,
        payload: Mapping[str, Any] | None = None,
        *,
        trace_url: str | None = None,
    ) -> AuditEventRecord:
        redacted_payload = self._redact_payload(payload)
        redacted_trace_url = self._redact_opt(trace_url)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO run_audit_logs (thread_id, event_type, payload, trace_url)
                        VALUES (%s, %s, %s::jsonb, %s)
                        RETURNING *
                        """,
                        (
                            thread_id,
                            event_type,
                            json.dumps(redacted_payload),
                            redacted_trace_url,
                        ),
                    )
                    row = await cur.fetchone()
                    assert row is not None
                    return _row_to_audit(row)

    async def list_audit_events(self, thread_id: str) -> list[AuditEventRecord]:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT * FROM run_audit_logs
                    WHERE thread_id = %s
                    ORDER BY created_at ASC, audit_id ASC
                    """,
                    (thread_id,),
                )
                rows = await cur.fetchall()
                return [_row_to_audit(row) for row in rows]

    async def complete_decision_atomic(
        self,
        thread_id: str,
        *,
        status: JobStatus,
        terminal_reason: str | None,
        audit_events: Sequence[tuple[AuditEventType, Mapping[str, Any]]] = (),
        branch_name: str | None = None,
        draft_pr_url: str | None = None,
        draft_pr_number: int | None = None,
        trace_url: str | None = None,
        error_message: str | None = None,
    ) -> JobRecord | None:
        is_terminal = status in _TERMINAL_STATUSES
        redacted_trace_url = self._redact_opt(trace_url)
        redacted_error = self._redact_opt(error_message)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE jobs
                        SET status = %s,
                            branch_name = COALESCE(%s, branch_name),
                            draft_pr_url = COALESCE(%s, draft_pr_url),
                            draft_pr_number = COALESCE(%s, draft_pr_number),
                            terminal_reason = %s,
                            error_message = %s,
                            updated_at = NOW(),
                            completed_at = CASE
                                WHEN %s THEN COALESCE(completed_at, NOW())
                                ELSE completed_at
                            END
                        WHERE thread_id = %s
                        RETURNING *
                        """,
                        (
                            status,
                            branch_name,
                            draft_pr_url,
                            draft_pr_number,
                            terminal_reason,
                            redacted_error,
                            is_terminal,
                            thread_id,
                        ),
                    )
                    job_row = await cur.fetchone()
                    if job_row is None:
                        return None
                    for event_type, payload in audit_events:
                        redacted_payload = self._redact_payload(payload)
                        await cur.execute(
                            """
                            INSERT INTO run_audit_logs (thread_id, event_type, payload, trace_url)
                            VALUES (%s, %s, %s::jsonb, %s)
                            """,
                            (
                                thread_id,
                                event_type,
                                json.dumps(redacted_payload),
                                redacted_trace_url,
                            ),
                        )
                    return _row_to_job(job_row)


class QueueWorker:
    def __init__(
        self,
        *,
        settings: Settings,
        queue: JobQueue,
        pool: AsyncConnectionPool[Any],
        router: Any,
        embedder: Any,
        github_client: Any,
        observability: Observability | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        mcp_env: Mapping[str, str] | None = None,
        mcp_session_factory: Callable[..., AbstractAsyncContextManager[Any]] = mcp_stdio_session,
        recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    ) -> None:
        self._settings = settings
        self._queue = queue
        self._pool = pool
        self._router = router
        self._embedder = embedder
        self._github_client = github_client
        self._observability = observability
        self._checkpointer = checkpointer
        self._mcp_session_factory = mcp_session_factory
        self._recursion_limit = recursion_limit
        self._allowed_repos = parse_allowed_repos(settings.zenci_allowed_repos)
        self._secrets = collect_secrets(settings)
        self._shutdown_event = asyncio.Event()
        if mcp_env is not None:
            self._mcp_env = dict(mcp_env)
        else:
            from zenci.cli import _build_mcp_env

            self._mcp_env = _build_mcp_env(settings)

    def request_shutdown(self) -> None:
        self._shutdown_event.set()

    @property
    def is_shutting_down(self) -> bool:
        return self._shutdown_event.is_set()

    def _trace_url(self, thread_id: str) -> str | None:
        if self._observability is None:
            return None
        return self._observability.trace_url(thread_id)

    def _flush_observability(self) -> None:
        if self._observability is not None:
            try:
                self._observability.flush()
            except Exception:
                _logger.warning("Failed to flush observability", exc_info=True)

    def _build_graph(self) -> Any:
        live_client = self._github_client if self._settings.zenci_pr_mode == "live" else None
        rebuilder = make_github_workspace_rebuilder(self._github_client)
        return build_workflow(
            router=self._router,
            pool=self._pool,
            embedder=self._embedder,
            checkpointer=self._checkpointer,
            mcp_env=self._mcp_env,
            mcp_session_factory=self._mcp_session_factory,
            dry_run_output_dir=self._settings.dry_run_output_dir,
            retrieval_max_context_tokens=self._settings.retrieval_max_context_tokens,
            retrieval_top_k=self._settings.retrieval_top_k,
            observability=self._observability,
            split="prod",
            github_client=live_client,
            workspace_rebuilder=rebuilder,
        )

    async def _fail_security_violation(self, job: JobRecord, detail: str) -> None:
        await self._queue.complete_decision_atomic(
            job.thread_id,
            status="failed",
            terminal_reason="SECURITY_VIOLATION",
            error_message=detail,
            audit_events=[
                ("SECURITY_VIOLATION", {"repo_full_name": job.repo_full_name, "reason": detail})
            ],
            trace_url=self._trace_url(job.thread_id),
        )

    async def _sync_job_outcome(self, job: JobRecord, result: Mapping[str, Any]) -> None:
        trace_url = self._trace_url(job.thread_id)
        branch_name = f"zenci/{job.thread_id[:8]}"
        if result.get("__interrupt__"):
            status: JobStatus = "paused_hitl"
            reason: str | None = "AWAITING_APPROVAL"
        else:
            raw_status = str(result.get("terminal_status") or "failed")
            status = raw_status if raw_status in _VALID_JOB_STATUSES else "failed"  # type: ignore[assignment]
            raw_reason = result.get("terminal_reason")
            reason = str(raw_reason) if raw_reason is not None else None

        audit_events: list[tuple[AuditEventType, Mapping[str, Any]]] = []
        if result.get("injection_detected"):
            audit_events.append(
                (
                    "INJECTION_ALERT",
                    {"repo_full_name": job.repo_full_name, "head_sha": job.head_sha},
                )
            )
        if reason in ("SECURITY_VIOLATION", "BUDGET_EXCEEDED"):
            audit_events.append(
                (
                    reason,  # type: ignore[arg-type]
                    {
                        "repo_full_name": job.repo_full_name,
                        "head_sha": job.head_sha,
                        "error_delta": str(result.get("error_delta") or "")[:500],
                    },
                )
            )

        draft_pr_url = result.get("draft_pr_url")
        draft_pr_number = result.get("draft_pr_number")
        await self._queue.complete_decision_atomic(
            job.thread_id,
            status=status,
            branch_name=branch_name if result.get("unified_diff") else None,
            draft_pr_url=str(draft_pr_url) if draft_pr_url else None,
            draft_pr_number=int(draft_pr_number) if draft_pr_number is not None else None,
            terminal_reason=reason,
            audit_events=audit_events,
            trace_url=trace_url,
        )

    async def _handle_job_exception(self, job: JobRecord, exc: Exception) -> None:
        safe_msg = redact_text(f"{exc.__class__.__name__}: {exc}", self._secrets)[:1000]
        _logger.error("Job %s failed: %s", job.thread_id, safe_msg)
        try:
            await self._queue.update_job_status(
                job.thread_id,
                "failed",
                terminal_reason="INTERNAL_ERROR",
                error_message=safe_msg,
            )
        except Exception as db_exc:
            safe_db_msg = redact_text(f"{db_exc.__class__.__name__}: {db_exc}", self._secrets)[:500]
            _logger.error(
                "Failed to persist failure status for job %s: %s", job.thread_id, safe_db_msg
            )

    async def _execute_job(self, job: JobRecord) -> None:
        if job.repo_full_name.lower() not in self._allowed_repos:
            await self._fail_security_violation(
                job,
                f"repository {job.repo_full_name} is not in ZENCI_ALLOWED_REPOS",
            )
            return

        graph = self._build_graph()
        try:
            with track_rebuilt_workspaces():
                raw_log = await self._github_client.fetch_workflow_run_logs(
                    job.repo_full_name,
                    job.workflow_run_id,
                )
                initial_state = build_live_initial_state(
                    job,
                    raw_log,
                    allowlisted_paths=_parse_allowlisted_paths(
                        self._settings.zenci_default_allowlisted_paths
                    ),
                    dry_run_output_dir=self._settings.dry_run_output_dir,
                )
                result = await run_remediation(
                    graph,
                    initial_state,
                    thread_id=job.thread_id,
                    recursion_limit=self._recursion_limit,
                )
            await self._sync_job_outcome(job, result)
        except Exception as exc:
            await self._handle_job_exception(job, exc)
        finally:
            self._flush_observability()

    async def resume_running_jobs(self) -> int:
        resumed = 0
        running_jobs = await self._queue.list_running_jobs()
        for job in running_jobs:
            if self._shutdown_event.is_set():
                break
            if job.repo_full_name.lower() not in self._allowed_repos:
                await self._fail_security_violation(
                    job,
                    f"repository {job.repo_full_name} is not in ZENCI_ALLOWED_REPOS",
                )
                resumed += 1
                continue

            graph = self._build_graph()
            config: dict[str, Any] = {
                "configurable": {"thread_id": job.thread_id},
                "recursion_limit": self._recursion_limit,
            }
            try:
                snapshot = await graph.aget_state(config)
                values = dict(snapshot.values) if snapshot and snapshot.values else {}
                interrupts = tuple(getattr(snapshot, "interrupts", ()) or ())
                next_nodes = tuple(getattr(snapshot, "next", ()) or ())
                has_checkpoint = bool(values) or bool(interrupts) or bool(next_nodes)

                if has_checkpoint and interrupts:
                    await self._sync_job_outcome(job, {**values, "__interrupt__": interrupts})
                elif has_checkpoint and not next_nodes and values.get("terminal_status"):
                    await self._sync_job_outcome(job, values)
                elif has_checkpoint and next_nodes:
                    # Resume from the exact checkpoint; never pass initial_state.
                    with track_rebuilt_workspaces():
                        result = await graph.ainvoke(None, config=config)
                    await self._sync_job_outcome(job, result)
                else:
                    await self._execute_job(job)
                resumed += 1
            except Exception as exc:
                await self._handle_job_exception(job, exc)
                resumed += 1
            finally:
                self._flush_observability()
        return resumed

    async def run_once(self) -> bool:
        if self._shutdown_event.is_set():
            return False
        job = await self._queue.claim_next_job()
        if job is None:
            return False
        await self._execute_job(job)
        return True

    async def run_forever(self) -> None:
        try:
            await self.resume_running_jobs()
        except Exception as exc:
            safe_msg = redact_text(f"{exc.__class__.__name__}: {exc}", self._secrets)[:500]
            _logger.error("Startup resume_running_jobs failed: %s", safe_msg)
        while not self._shutdown_event.is_set():
            claimed = False
            try:
                claimed = await self.run_once()
            except Exception as exc:
                safe_msg = redact_text(f"{exc.__class__.__name__}: {exc}", self._secrets)[:500]
                _logger.error("Queue worker poll error: %s", safe_msg)
            if claimed or self._shutdown_event.is_set():
                continue
            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(),
                    timeout=self._settings.zenci_queue_poll_interval_s,
                )
            except TimeoutError:
                continue
