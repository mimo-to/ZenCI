from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import subprocess
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from langgraph.checkpoint.base import BaseCheckpointSaver
from psycopg_pool import AsyncConnectionPool

from zenci.config import Settings, load_settings, parse_allowed_repos
from zenci.db import create_pool
from zenci.db import migrate as db_migrate
from zenci.github_client import (
    GitHubClient,
    GitHubClientError,
    validate_branch_name,
    validate_commit_sha,
    validate_repo_full_name,
)
from zenci.graph.state import build_checkpointer_serde
from zenci.graph.workflow import (
    DEFAULT_RECURSION_LIMIT,
    build_workflow,
    resume_remediation,
    track_rebuilt_workspaces,
)
from zenci.llm.router import ModelRouter
from zenci.mcp_server import mcp_stdio_session
from zenci.observability import Observability, collect_secrets, redact_text
from zenci.queue import JobQueue, QueueWorker, make_github_workspace_rebuilder
from zenci.retrieval.index import OpenAIEmbedder
from zenci.schemas import (
    AuditEventType,
    HealthResponse,
    HITLApprovalDecision,
    JobRecord,
    RunCostLedger,
    RunDecisionRequest,
    RunDecisionResponse,
    RunDetailResponse,
    WebhookAckResponse,
)

_logger = logging.getLogger(__name__)
_SIGNATURE_RE = re.compile(r"^sha256=[0-9a-f]{64}\Z")
_DB_OPEN_TIMEOUT_S = 5.0
_HEALTH_CHECK_TIMEOUT_S = 3.0


class _LockRegistry:
    def __init__(self) -> None:
        self._locks: dict[str, tuple[asyncio.Lock, int]] = {}

    @asynccontextmanager
    async def acquire(self, key: str) -> AsyncIterator[None]:
        entry = self._locks.get(key)
        if entry is None:
            lock = asyncio.Lock()
            self._locks[key] = (lock, 1)
        else:
            lock, count = entry
            self._locks[key] = (lock, count + 1)
        try:
            async with lock:
                yield
        finally:
            current = self._locks.get(key)
            if current is not None:
                cur_lock, cur_count = current
                if cur_count <= 1:
                    del self._locks[key]
                else:
                    self._locks[key] = (cur_lock, cur_count - 1)


def _default_sandbox_image_checker(image: str) -> bool:
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            timeout=2.5,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _verify_hmac_signature(raw_body: bytes, signature_header: str | None, secret: str) -> bool:
    if not signature_header or not _SIGNATURE_RE.match(signature_header):
        return False
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    expected = f"sha256={digest}"
    return hmac.compare_digest(signature_header.encode("utf-8"), expected.encode("utf-8"))


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="Webhook payload exceeds maximum allowed size",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _extract_interrupt_value(snapshot: Any) -> dict[str, Any]:
    if snapshot is None:
        return {}
    interrupts = tuple(getattr(snapshot, "interrupts", ()) or ())
    if not interrupts:
        return {}
    val = getattr(interrupts[0], "value", interrupts[0])
    return dict(val) if isinstance(val, Mapping) else {}


def _build_runtime_graph(
    *,
    settings: Settings,
    pool: AsyncConnectionPool[Any],
    router: Any,
    embedder: Any,
    github_client: Any,
    checkpointer: BaseCheckpointSaver[Any] | None,
    observability: Observability | None,
    mcp_env: Mapping[str, str],
) -> Any:
    live_client = github_client if settings.zenci_pr_mode == "live" else None
    rebuilder = make_github_workspace_rebuilder(github_client)
    return build_workflow(
        router=router,
        pool=pool,
        embedder=embedder,
        checkpointer=checkpointer,
        mcp_env=mcp_env,
        mcp_session_factory=mcp_stdio_session,
        dry_run_output_dir=settings.dry_run_output_dir,
        retrieval_max_context_tokens=settings.retrieval_max_context_tokens,
        retrieval_top_k=settings.retrieval_top_k,
        observability=observability,
        split="prod",
        github_client=live_client,
        workspace_rebuilder=rebuilder,
    )


def create_app(
    settings: Settings | None = None,
    *,
    pool: AsyncConnectionPool[Any] | None = None,
    github_client: Any | None = None,
    router: Any | None = None,
    embedder: Any | None = None,
    observability: Observability | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    start_worker: bool = True,
    sandbox_image_checker: Callable[[str], bool] | None = None,
) -> FastAPI:
    cfg = settings if settings is not None else load_settings()
    allowed_repos = parse_allowed_repos(cfg.zenci_allowed_repos)
    secrets = collect_secrets(cfg)
    checker = sandbox_image_checker or _default_sandbox_image_checker
    lock_registry = _LockRegistry()

    owns_pool = pool is None
    owns_github_client = github_client is None
    owns_router = router is None
    owns_embedder = embedder is None
    owns_observability = observability is None

    def _redact(text: str | None) -> str | None:
        if text is None:
            return None
        return redact_text(text, secrets)

    def _flush_obs(obs: Observability | None) -> None:
        if obs is not None:
            try:
                obs.flush()
            except Exception:
                _logger.warning("Failed to flush observability", exc_info=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        from zenci.cli import _build_mcp_env

        active_pool = pool
        active_gh = github_client
        active_router = router
        active_embedder = embedder
        active_obs = observability
        active_checkpointer = checkpointer
        worker: QueueWorker | None = None
        worker_task: asyncio.Task[None] | None = None

        try:
            if owns_pool:
                if not cfg.database_url:
                    raise ValueError("DATABASE_URL is required for zenci serve")
                active_pool = create_pool(
                    cfg.database_url,
                    min_size=1,
                    max_size=cfg.zenci_db_pool_max_size,
                )
                await active_pool.open(wait=True, timeout=_DB_OPEN_TIMEOUT_S)
                await db_migrate(active_pool)

            assert active_pool is not None
            if active_checkpointer is None:
                active_checkpointer = AsyncPostgresSaver(
                    active_pool, serde=build_checkpointer_serde()
                )
                await active_checkpointer.setup()

            if owns_github_client:
                active_gh = GitHubClient.from_settings(cfg)
            if owns_router:
                active_router = ModelRouter.from_settings(cfg)
            if owns_embedder:
                active_embedder = OpenAIEmbedder.from_settings(cfg)
            if owns_observability:
                active_obs = Observability.from_settings(cfg)

            mcp_env = _build_mcp_env(cfg)
            queue = JobQueue(active_pool, secrets=secrets)
            app.state.settings = cfg
            app.state.pool = active_pool
            app.state.queue = queue
            app.state.github_client = active_gh
            app.state.router = active_router
            app.state.embedder = active_embedder
            app.state.observability = active_obs
            app.state.checkpointer = active_checkpointer
            app.state.mcp_env = mcp_env

            if start_worker:
                worker = QueueWorker(
                    settings=cfg,
                    queue=queue,
                    pool=active_pool,
                    router=active_router,
                    embedder=active_embedder,
                    github_client=active_gh,
                    observability=active_obs,
                    checkpointer=active_checkpointer,
                    mcp_env=mcp_env,
                )
                worker_task = asyncio.create_task(worker.run_forever())
            app.state.worker = worker
            yield
        finally:
            if worker is not None:
                worker.request_shutdown()
            if worker_task is not None:
                try:
                    await asyncio.wait_for(
                        worker_task,
                        timeout=cfg.zenci_shutdown_timeout_s,
                    )
                except TimeoutError:
                    _logger.warning(
                        "Queue worker did not drain within %.1fs; cancelling",
                        cfg.zenci_shutdown_timeout_s,
                    )
                    worker_task.cancel()
                    try:
                        await worker_task
                    except asyncio.CancelledError:
                        pass
                except asyncio.CancelledError:
                    pass

            _flush_obs(active_obs)
            for label, owned, resource, method in (
                ("router", owns_router, active_router, "aclose"),
                ("embedder", owns_embedder, active_embedder, "aclose"),
                ("github_client", owns_github_client, active_gh, "aclose"),
                ("pool", owns_pool, active_pool, "close"),
            ):
                if owned and resource is not None and hasattr(resource, method):
                    try:
                        await getattr(resource, method)()
                    except Exception:
                        _logger.warning("Failed to close %s during shutdown", label, exc_info=True)

    def _require_bearer_auth(
        authorization: str | None = Header(default=None),
    ) -> None:
        api_key = cfg.zenci_api_key
        if not api_key or not authorization:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unauthorized",
                headers={"WWW-Authenticate": "Bearer"},
            )
        parts = authorization.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unauthorized",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = parts[1]
        if not hmac.compare_digest(token.encode("utf-8"), api_key.encode("utf-8")):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unauthorized",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def _build_graph(request: Request) -> Any:
        st = request.app.state
        return _build_runtime_graph(
            settings=cfg,
            pool=st.pool,
            router=st.router,
            embedder=st.embedder,
            github_client=st.github_client,
            checkpointer=st.checkpointer,
            observability=st.observability,
            mcp_env=st.mcp_env,
        )

    def _trace_url(request: Request, thread_id: str) -> str | None:
        obs: Observability | None = request.app.state.observability
        if obs is None:
            return None
        return _redact(obs.trace_url(thread_id))

    def _decision_response_from_job(
        job: JobRecord,
        decision: str,
        *,
        idempotent: bool,
        trace_url: str | None,
    ) -> RunDecisionResponse:
        return RunDecisionResponse(
            thread_id=job.thread_id,
            decision=decision,  # type: ignore[arg-type]
            idempotent=idempotent,
            status=job.status,
            terminal_reason=job.terminal_reason,
            branch_name=job.branch_name,
            draft_pr_url=job.draft_pr_url,
            draft_pr_number=job.draft_pr_number,
            trace_url=trace_url,
        )

    app = FastAPI(title="ZenCI API", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request, response: Response) -> HealthResponse:
        active_pool: AsyncConnectionPool[Any] = request.app.state.pool

        async def _check_db() -> bool:
            async with active_pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT 1")
            return True

        try:
            db_ok = await asyncio.wait_for(_check_db(), timeout=_HEALTH_CHECK_TIMEOUT_S)
        except Exception:
            db_ok = False

        try:
            sandbox_image_ok = bool(
                await asyncio.wait_for(
                    asyncio.to_thread(checker, cfg.sandbox_image),
                    timeout=_HEALTH_CHECK_TIMEOUT_S,
                )
            )
        except Exception:
            sandbox_image_ok = False

        ok = db_ok and sandbox_image_ok
        if not ok:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(ok=ok, db_ok=db_ok, sandbox_image_ok=sandbox_image_ok)

    @app.post("/webhooks/github", response_model=WebhookAckResponse)
    async def github_webhook(request: Request, response: Response) -> WebhookAckResponse:
        webhook_secret = cfg.github_webhook_secret
        if not webhook_secret:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Webhook secret not configured",
            )

        raw_body = await _read_bounded_body(request, cfg.zenci_max_webhook_bytes)
        sig_header = request.headers.get("X-Hub-Signature-256")
        if not _verify_hmac_signature(raw_body, sig_header, webhook_secret):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid webhook signature",
            )

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid JSON payload",
            ) from exc
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Webhook payload must be a JSON object",
            )

        event_name = request.headers.get("X-GitHub-Event", "")
        if event_name != "workflow_run":
            return WebhookAckResponse(accepted=False, ignored=True, reason="unsupported_event")

        workflow_run = payload.get("workflow_run")
        repository = payload.get("repository")
        if not isinstance(workflow_run, dict) or not isinstance(repository, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="workflow_run and repository must be JSON objects",
            )

        if payload.get("action") != "completed" or workflow_run.get("conclusion") != "failure":
            return WebhookAckResponse(accepted=False, ignored=True, reason="non_failure_event")

        repo_raw = repository.get("full_name")
        if not isinstance(repo_raw, str):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="repository.full_name must be a string",
            )
        try:
            repo_full_name = validate_repo_full_name(repo_raw)
        except (GitHubClientError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid repository.full_name: {exc}",
            ) from exc

        if workflow_run.get("event") == "pull_request":
            head_repo = workflow_run.get("head_repository")
            if not isinstance(head_repo, dict):
                return WebhookAckResponse(accepted=False, ignored=True, reason="fork_pr_ignored")
            head_repo_name = head_repo.get("full_name")
            if (
                not isinstance(head_repo_name, str)
                or head_repo_name.lower() != repo_full_name.lower()
            ):
                return WebhookAckResponse(
                    accepted=False,
                    ignored=True,
                    reason="fork_pr_ignored",
                )

        head_sha_raw = workflow_run.get("head_sha")
        run_id_raw = workflow_run.get("id")
        if not isinstance(run_id_raw, int) or isinstance(run_id_raw, bool) or run_id_raw <= 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="workflow_run.id must be a positive integer",
            )
        if not isinstance(head_sha_raw, str):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="workflow_run.head_sha must be a string",
            )
        try:
            head_sha = validate_commit_sha(head_sha_raw)
        except (GitHubClientError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid workflow_run.head_sha: {exc}",
            ) from exc

        base_branch_raw = workflow_run.get("head_branch") or repository.get("default_branch")
        if not isinstance(base_branch_raw, str) or not base_branch_raw.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing valid head_branch or default_branch",
            )
        try:
            base_branch = validate_branch_name(base_branch_raw)
        except (GitHubClientError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid branch name: {exc}",
            ) from exc

        if repo_full_name.lower() not in allowed_repos:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Repository is not in ZENCI_ALLOWED_REPOS",
            )

        queue: JobQueue = request.app.state.queue
        delivery_id = request.headers.get("X-GitHub-Delivery")
        job, is_duplicate = await queue.enqueue_webhook_job(
            repo_full_name=repo_full_name,
            head_sha=head_sha,
            base_branch=base_branch,
            workflow_run_id=run_id_raw,
            delivery_id=delivery_id,
        )
        if is_duplicate:
            response.status_code = status.HTTP_200_OK
            return WebhookAckResponse(
                accepted=True,
                duplicate=True,
                thread_id=job.thread_id,
                status=job.status,
            )
        response.status_code = status.HTTP_202_ACCEPTED
        return WebhookAckResponse(
            accepted=True,
            duplicate=False,
            thread_id=job.thread_id,
            status=job.status,
        )

    # No :uuid path converter so Bearer auth runs (401) before FastAPI UUID validation (422).
    @app.get(
        "/runs/{thread_id}",
        response_model=RunDetailResponse,
        dependencies=[Depends(_require_bearer_auth)],
    )
    async def get_run_detail(thread_id: uuid.UUID, request: Request) -> RunDetailResponse:
        tid = str(thread_id)
        queue: JobQueue = request.app.state.queue
        job = await queue.get_job(tid)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")

        audit_events = await queue.list_audit_events(tid)
        graph = _build_graph(request)
        config: dict[str, Any] = {
            "configurable": {"thread_id": tid},
            "recursion_limit": DEFAULT_RECURSION_LIMIT,
        }
        snapshot = await graph.aget_state(config)
        values = dict(snapshot.values) if snapshot and snapshot.values else {}
        intr = _extract_interrupt_value(snapshot)

        proposal = values.get("patch_proposal")
        diagnosis = values.get("diagnosis")
        ledger_raw = values.get("cost_ledger")
        cost_ledger = ledger_raw if isinstance(ledger_raw, RunCostLedger) else None
        human_raw = values.get("human_decision")
        human_decision = human_raw if isinstance(human_raw, HITLApprovalDecision) else None
        if human_decision is not None and human_decision.comment is not None:
            human_decision = human_decision.model_copy(
                update={"comment": _redact(human_decision.comment)}
            )

        unified_diff = values.get("unified_diff") or intr.get("unified_diff") or None
        fix_summary = (
            getattr(proposal, "fix_summary", None)
            if proposal is not None
            else intr.get("fix_summary")
        )
        risk_notes = (
            getattr(proposal, "risk_notes", None)
            if proposal is not None
            else intr.get("risk_notes")
        )
        confidence = (
            getattr(diagnosis, "confidence", None)
            if diagnosis is not None
            else intr.get("confidence")
        )
        injection_detected = bool(
            values.get("injection_detected") or intr.get("injection_detected")
        )

        return RunDetailResponse(
            thread_id=job.thread_id,
            repo_full_name=job.repo_full_name,
            head_sha=job.head_sha,
            base_branch=job.base_branch,
            workflow_run_id=job.workflow_run_id,
            status=job.status,
            terminal_reason=job.terminal_reason,
            branch_name=job.branch_name,
            draft_pr_url=job.draft_pr_url,
            draft_pr_number=job.draft_pr_number,
            unified_diff=_redact(str(unified_diff)) if unified_diff else None,
            fix_summary=_redact(str(fix_summary)) if fix_summary else None,
            risk_notes=_redact(str(risk_notes)) if risk_notes else None,
            confidence=float(confidence) if confidence is not None else None,
            injection_detected=injection_detected,
            retry_count=int(values.get("retry_count") or 0),
            cost_ledger=cost_ledger,
            trace_url=_redact(_trace_url(request, tid)),
            human_decision=human_decision,
            audit_events=audit_events,
            error_message=_redact(job.error_message),
            created_at=job.created_at,
            updated_at=job.updated_at,
        )

    @app.post(
        "/runs/{thread_id}/approve",
        response_model=RunDecisionResponse,
        dependencies=[Depends(_require_bearer_auth)],
    )
    async def approve_run(
        thread_id: uuid.UUID,
        body: RunDecisionRequest,
        request: Request,
    ) -> RunDecisionResponse:
        tid = str(thread_id)
        queue: JobQueue = request.app.state.queue
        obs: Observability | None = request.app.state.observability
        trace_url = _trace_url(request, tid)

        async with lock_registry.acquire(tid):
            job = await queue.get_job(tid)
            if job is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")

            if job.status == "completed" and job.draft_pr_url:
                return _decision_response_from_job(
                    job, "approve", idempotent=True, trace_url=trace_url
                )
            if job.status != "paused_hitl":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Run is in status {job.status!r}, not 'paused_hitl'",
                )

            decision = HITLApprovalDecision(
                thread_id=tid,
                decision="approve",
                reviewer_id=body.reviewer_id,
                comment=body.comment,
                decided_at=datetime.now(UTC),
            )
            graph = _build_graph(request)
            config: dict[str, Any] = {
                "configurable": {"thread_id": tid},
                "recursion_limit": DEFAULT_RECURSION_LIMIT,
            }
            branch_name = f"zenci/{tid[:8]}"

            try:
                with track_rebuilt_workspaces():
                    snapshot = await graph.aget_state(config)
                    interrupts = tuple(getattr(snapshot, "interrupts", ()) or ())
                    next_nodes = tuple(getattr(snapshot, "next", ()) or ())
                    values = dict(snapshot.values) if snapshot and snapshot.values else {}

                    if interrupts:
                        result = await resume_remediation(
                            graph, decision, recursion_limit=DEFAULT_RECURSION_LIMIT
                        )
                    elif "open_draft_pr" in next_nodes:
                        result = await graph.ainvoke(None, config=config)
                    elif values.get("draft_pr_url"):
                        reconciled_pr_url = str(values["draft_pr_url"])
                        reconciled_pr_num = (
                            int(values["draft_pr_number"])
                            if values.get("draft_pr_number") is not None
                            else None
                        )
                        ckpt_decision = values.get("human_decision")
                        dec_reviewer = (
                            ckpt_decision.reviewer_id
                            if isinstance(ckpt_decision, HITLApprovalDecision)
                            else decision.reviewer_id
                        )
                        dec_comment = (
                            ckpt_decision.comment
                            if isinstance(ckpt_decision, HITLApprovalDecision)
                            else decision.comment
                        )
                        reconciled = await queue.complete_decision_atomic(
                            tid,
                            status="completed",
                            terminal_reason=str(
                                values.get("terminal_reason") or "APPROVED_PR_OPENED"
                            ),
                            branch_name=branch_name,
                            draft_pr_url=reconciled_pr_url,
                            draft_pr_number=reconciled_pr_num,
                            audit_events=[
                                (
                                    "HITL_DECISION",
                                    {
                                        "decision": "approve",
                                        "reviewer_id": dec_reviewer,
                                        "comment": dec_comment,
                                    },
                                ),
                                (
                                    "PR_OPENED",
                                    {
                                        "branch_name": branch_name,
                                        "draft_pr_url": reconciled_pr_url,
                                        "draft_pr_number": reconciled_pr_num,
                                    },
                                ),
                            ],
                            trace_url=trace_url,
                            error_message=None,
                        )
                        assert reconciled is not None
                        return _decision_response_from_job(
                            reconciled, "approve", idempotent=True, trace_url=trace_url
                        )
                    else:
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail="Run has no pending HITL interrupt or draft PR step",
                        )
            except GitHubClientError as exc:
                safe_msg = redact_text(str(exc), secrets)[:1000]
                await queue.update_job_status(tid, "paused_hitl", error_message=safe_msg)
                _flush_obs(obs)
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=safe_msg,
                ) from exc

            raw_status = str(result.get("terminal_status") or "failed")
            if raw_status == "completed" and result.get("draft_pr_url"):
                draft_pr_url = str(result["draft_pr_url"])
                draft_pr_number = (
                    int(result["draft_pr_number"])
                    if result.get("draft_pr_number") is not None
                    else None
                )
                reason = str(result.get("terminal_reason") or "APPROVED_PR_OPENED")
                audit_events: list[tuple[AuditEventType, Mapping[str, Any]]] = [
                    (
                        "HITL_DECISION",
                        {
                            "decision": "approve",
                            "reviewer_id": decision.reviewer_id,
                            "comment": decision.comment,
                        },
                    ),
                    (
                        "PR_OPENED",
                        {
                            "branch_name": branch_name,
                            "draft_pr_url": draft_pr_url,
                            "draft_pr_number": draft_pr_number,
                        },
                    ),
                ]
                updated = await queue.complete_decision_atomic(
                    tid,
                    status="completed",
                    terminal_reason=reason,
                    branch_name=branch_name,
                    draft_pr_url=draft_pr_url,
                    draft_pr_number=draft_pr_number,
                    audit_events=audit_events,
                    trace_url=trace_url,
                    error_message=None,
                )
                _flush_obs(obs)
                assert updated is not None
                return _decision_response_from_job(
                    updated, "approve", idempotent=False, trace_url=trace_url
                )

            reason = str(result.get("terminal_reason") or "INTERNAL_ERROR")
            err_detail = redact_text(
                str(result.get("error_delta") or reason),
                secrets,
            )[:1000]
            await queue.complete_decision_atomic(
                tid,
                status="failed",
                terminal_reason=reason,
                error_message=err_detail,
                audit_events=[
                    (
                        "HITL_DECISION",
                        {
                            "decision": "approve",
                            "reviewer_id": decision.reviewer_id,
                            "comment": decision.comment,
                        },
                    )
                ],
                trace_url=trace_url,
            )
            _flush_obs(obs)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=err_detail,
            )

    @app.post(
        "/runs/{thread_id}/reject",
        response_model=RunDecisionResponse,
        dependencies=[Depends(_require_bearer_auth)],
    )
    async def reject_run(
        thread_id: uuid.UUID,
        body: RunDecisionRequest,
        request: Request,
    ) -> RunDecisionResponse:
        tid = str(thread_id)
        queue: JobQueue = request.app.state.queue
        obs: Observability | None = request.app.state.observability
        trace_url = _trace_url(request, tid)

        async with lock_registry.acquire(tid):
            job = await queue.get_job(tid)
            if job is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")

            if job.status == "completed" and job.terminal_reason == "REJECTED_BY_HUMAN":
                return _decision_response_from_job(
                    job, "reject", idempotent=True, trace_url=trace_url
                )
            if job.status != "paused_hitl":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Run is in status {job.status!r}, not 'paused_hitl'",
                )

            graph = _build_graph(request)
            config: dict[str, Any] = {
                "configurable": {"thread_id": tid},
                "recursion_limit": DEFAULT_RECURSION_LIMIT,
            }
            snapshot = await graph.aget_state(config)
            values = dict(snapshot.values) if snapshot and snapshot.values else {}
            interrupts = tuple(getattr(snapshot, "interrupts", ()) or ())

            if values.get("terminal_reason") == "REJECTED_BY_HUMAN":
                ckpt_decision = values.get("human_decision")
                dec_reviewer = (
                    ckpt_decision.reviewer_id
                    if isinstance(ckpt_decision, HITLApprovalDecision)
                    else body.reviewer_id
                )
                dec_comment = (
                    ckpt_decision.comment
                    if isinstance(ckpt_decision, HITLApprovalDecision)
                    else body.comment
                )
                reconciled = await queue.complete_decision_atomic(
                    tid,
                    status="completed",
                    terminal_reason="REJECTED_BY_HUMAN",
                    audit_events=[
                        (
                            "HITL_DECISION",
                            {
                                "decision": "reject",
                                "reviewer_id": dec_reviewer,
                                "comment": dec_comment,
                            },
                        )
                    ],
                    error_message=None,
                    trace_url=trace_url,
                )
                assert reconciled is not None
                return _decision_response_from_job(
                    reconciled, "reject", idempotent=True, trace_url=trace_url
                )
            if not interrupts:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Run has no pending HITL interrupt",
                )

            decision = HITLApprovalDecision(
                thread_id=tid,
                decision="reject",
                reviewer_id=body.reviewer_id,
                comment=body.comment,
                decided_at=datetime.now(UTC),
            )
            await resume_remediation(graph, decision, recursion_limit=DEFAULT_RECURSION_LIMIT)
            updated = await queue.complete_decision_atomic(
                tid,
                status="completed",
                terminal_reason="REJECTED_BY_HUMAN",
                error_message=None,
                audit_events=[
                    (
                        "HITL_DECISION",
                        {
                            "decision": "reject",
                            "reviewer_id": decision.reviewer_id,
                            "comment": decision.comment,
                        },
                    )
                ],
                trace_url=trace_url,
            )
            _flush_obs(obs)
            assert updated is not None
            return _decision_response_from_job(
                updated, "reject", idempotent=False, trace_url=trace_url
            )

    return app
