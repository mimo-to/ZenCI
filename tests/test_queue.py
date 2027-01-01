from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from zenci.config import Settings
from zenci.db import create_pool, migrate
from zenci.graph.state import build_checkpointer_serde
from zenci.mcp_server import validate_pytest_args
from zenci.queue import (
    JobQueue,
    QueueWorker,
    build_live_initial_state,
    compute_idempotency_key,
    make_github_workspace_rebuilder,
)
from zenci.schemas import (
    CallRecord,
    DiagnosisResult,
    JobRecord,
    PatchProposal,
    RunCostLedger,
    SandboxRunResult,
    SearchReplaceEdit,
)

_PINNED_DATE = "2026-01-01T00:00:00+00:00"
_SECRET = "ghp_supersecret_queue_token_1234567890"


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "_env_file": None,
        "zenci_allowed_repos": "acme/widget",
        "zenci_pr_mode": "dry-run",
        "zenci_queue_poll_interval_s": 0.05,
        "github_token": _SECRET,
        "dry_run_output_dir": tmp_path / "dry-run",
    }
    data.update(overrides)
    return Settings(**data)


def _sample_job(**overrides: Any) -> JobRecord:
    now = datetime.now(UTC)
    data: dict[str, Any] = {
        "thread_id": str(uuid.uuid4()),
        "idempotency_key": compute_idempotency_key("acme/widget", "a" * 40, 101),
        "repo_full_name": "acme/widget",
        "head_sha": "a" * 40,
        "base_branch": "main",
        "workflow_run_id": 101,
        "status": "running",
        "created_at": now,
        "updated_at": now,
    }
    data.update(overrides)
    return JobRecord(**data)


class _InMemoryQueue:
    def __init__(self, jobs: list[JobRecord] | None = None) -> None:
        self.jobs: dict[str, JobRecord] = {j.thread_id: j for j in (jobs or [])}
        self.audits: list[dict[str, Any]] = []
        self.queued_order: list[str] = [j.thread_id for j in (jobs or []) if j.status == "queued"]

    async def list_running_jobs(self) -> list[JobRecord]:
        return [j for j in self.jobs.values() if j.status == "running"]

    async def claim_next_job(self) -> JobRecord | None:
        while self.queued_order:
            tid = self.queued_order.pop(0)
            job = self.jobs.get(tid)
            if job is not None and job.status == "queued":
                updated = job.model_copy(
                    update={"status": "running", "started_at": datetime.now(UTC)}
                )
                self.jobs[tid] = updated
                return updated
        return None

    async def update_job_status(
        self,
        thread_id: str,
        status: str,
        *,
        branch_name: str | None = None,
        draft_pr_url: str | None = None,
        draft_pr_number: int | None = None,
        terminal_reason: str | None = None,
        error_message: str | None = None,
        clear_error: bool = False,
    ) -> JobRecord | None:
        job = self.jobs.get(thread_id)
        if job is None:
            return None
        updates: dict[str, Any] = {"status": status, "updated_at": datetime.now(UTC)}
        if branch_name is not None:
            updates["branch_name"] = branch_name
        if draft_pr_url is not None:
            updates["draft_pr_url"] = draft_pr_url
        if draft_pr_number is not None:
            updates["draft_pr_number"] = draft_pr_number
        if terminal_reason is not None:
            updates["terminal_reason"] = terminal_reason
        if clear_error:
            updates["error_message"] = None
        elif error_message is not None:
            updates["error_message"] = error_message.replace(_SECRET, "[REDACTED]")
        updated = job.model_copy(update=updates)
        self.jobs[thread_id] = updated
        return updated

    async def record_audit_event(
        self,
        thread_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        trace_url: str | None = None,
    ) -> dict[str, Any]:
        rec = {
            "thread_id": thread_id,
            "event_type": event_type,
            "payload": dict(payload or {}),
            "trace_url": trace_url,
        }
        self.audits.append(rec)
        return rec

    async def complete_decision_atomic(
        self,
        thread_id: str,
        *,
        status: str,
        terminal_reason: str | None,
        audit_events: list[tuple[str, dict[str, Any]]] | tuple[Any, ...] = (),
        branch_name: str | None = None,
        draft_pr_url: str | None = None,
        draft_pr_number: int | None = None,
        trace_url: str | None = None,
        error_message: str | None = None,
    ) -> JobRecord | None:
        updated = await self.update_job_status(
            thread_id,
            status,
            branch_name=branch_name,
            draft_pr_url=draft_pr_url,
            draft_pr_number=draft_pr_number,
            terminal_reason=terminal_reason,
            error_message=error_message,
            clear_error=error_message is None,
        )
        if updated is None:
            return None
        for event_type, payload in audit_events:
            await self.record_audit_event(thread_id, event_type, payload, trace_url=trace_url)
        return updated


class _FakeSnapshot:
    def __init__(
        self,
        *,
        values: dict[str, Any] | None = None,
        next_nodes: tuple[str, ...] = (),
        interrupts: tuple[Any, ...] = (),
    ) -> None:
        self.values = values or {}
        self.next = next_nodes
        self.interrupts = interrupts


class _FakeGraph:
    def __init__(self, snapshot: _FakeSnapshot) -> None:
        self._snapshot = snapshot
        self.ainvoke_calls: list[Any] = []

    async def aget_state(self, _config: dict[str, Any]) -> _FakeSnapshot:
        return self._snapshot

    async def ainvoke(self, inp: Any, config: dict[str, Any]) -> dict[str, Any]:
        self.ainvoke_calls.append((inp, config))
        return {"__interrupt__": ({"thread_id": config["configurable"]["thread_id"]},)}


def _make_git_repo(repo_dir: Path) -> tuple[Path, str]:
    (repo_dir / "src").mkdir(parents=True, exist_ok=True)
    (repo_dir / "tests" / "public").mkdir(parents=True, exist_ok=True)
    (repo_dir / "src" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "public" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.update(
        {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_AUTHOR_DATE": _PINNED_DATE,
            "GIT_COMMITTER_DATE": _PINNED_DATE,
        }
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, env=env, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, env=env, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=ZenCI",
            "-c",
            "user.email=zenci@local",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-m",
            "baseline",
        ],
        cwd=repo_dir,
        env=env,
        check=True,
        capture_output=True,
    )
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return repo_dir, sha


def test_idempotency_key_and_live_initial_state_pytest_args_invariant(tmp_path: Path) -> None:
    k1 = compute_idempotency_key("Acme/Widget", "A" * 40, 42)
    k2 = compute_idempotency_key("acme/widget", "a" * 40, 42)
    k3 = compute_idempotency_key("acme/widget", "a" * 40, 43)
    assert k1 == k2
    assert k1 != k3
    assert len(k1) == 64

    job = _sample_job()
    state = build_live_initial_state(job, "FAILED tests/test_app.py::test_x")
    assert state["pytest_args"] == ["-q"]
    assert validate_pytest_args(state["pytest_args"]) == ("-q",)
    assert state["base_branch"] == "main"
    assert state["workflow_run_id"] == 101
    assert state["cost_ledger"].thread_id == job.thread_id
    assert state["dry_run_output_dir"] == str(Path(".zenci/dry-run"))
    assert build_live_initial_state(job, "x", dry_run_output_dir=tmp_path)[
        "dry_run_output_dir"
    ] == str(tmp_path)


def test_workspace_rebuilder_cleans_up_on_clone_failure() -> None:
    created: list[Path] = []

    class _FailingClient:
        def clone_at_commit_sync(self, repo: str, sha: str, dest_dir: Path) -> Path:
            created.append(dest_dir.parent)
            raise RuntimeError("clone boom")

    rebuilder = make_github_workspace_rebuilder(_FailingClient())
    with pytest.raises(RuntimeError, match="clone boom"):
        rebuilder({"repo_full_name": "acme/widget", "commit_sha": "a" * 40})
    assert len(created) == 1
    assert not created[0].exists()


def test_queue_worker_resume_modes_and_allowlist_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zenci.queue as qmod

    async def _run() -> None:
        settings = _make_settings(tmp_path)

        # 1. Checkpoint with next_nodes resumes via ainvoke(None), never initial_state.
        job_resume = _sample_job()
        queue = _InMemoryQueue([job_resume])
        fake_graph = _FakeGraph(
            _FakeSnapshot(values={"repo_full_name": "acme/widget"}, next_nodes=("diagnose",))
        )
        worker = QueueWorker(
            settings=settings,
            queue=queue,  # type: ignore[arg-type]
            pool=None,  # type: ignore[arg-type]
            router=object(),
            embedder=None,
            github_client=object(),
            mcp_env={},
        )
        monkeypatch.setattr(worker, "_build_graph", lambda: fake_graph)
        count = await worker.resume_running_jobs()
        assert count == 1
        assert len(fake_graph.ainvoke_calls) == 1
        assert fake_graph.ainvoke_calls[0][0] is None
        assert queue.jobs[job_resume.thread_id].status == "paused_hitl"

        # 2. Checkpoint with interrupts syncs paused_hitl + branch_name + INJECTION_ALERT.
        job_hitl = _sample_job()
        q_hitl = _InMemoryQueue([job_hitl])
        g_hitl = _FakeGraph(
            _FakeSnapshot(
                values={
                    "repo_full_name": "acme/widget",
                    "unified_diff": "diff --git a/x.py b/x.py\n",
                    "injection_detected": True,
                },
                interrupts=({"a": 1},),
            )
        )
        w_hitl = QueueWorker(
            settings=settings,
            queue=q_hitl,  # type: ignore[arg-type]
            pool=None,  # type: ignore[arg-type]
            router=object(),
            embedder=None,
            github_client=object(),
            mcp_env={},
        )
        monkeypatch.setattr(w_hitl, "_build_graph", lambda: g_hitl)
        await w_hitl.resume_running_jobs()
        assert g_hitl.ainvoke_calls == []
        assert q_hitl.jobs[job_hitl.thread_id].status == "paused_hitl"
        assert q_hitl.jobs[job_hitl.thread_id].branch_name == f"zenci/{job_hitl.thread_id[:8]}"
        assert [a["event_type"] for a in q_hitl.audits] == ["INJECTION_ALERT"]

        # 3. Terminal checkpoint syncs terminal status without re-invoking.
        job_done = _sample_job()
        q_done = _InMemoryQueue([job_done])
        g_done = _FakeGraph(
            _FakeSnapshot(
                values={
                    "repo_full_name": "acme/widget",
                    "terminal_status": "abstained",
                    "terminal_reason": "ABSTAINED",
                },
                next_nodes=(),
            )
        )
        w_done = QueueWorker(
            settings=settings,
            queue=q_done,  # type: ignore[arg-type]
            pool=None,  # type: ignore[arg-type]
            router=object(),
            embedder=None,
            github_client=object(),
            mcp_env={},
        )
        monkeypatch.setattr(w_done, "_build_graph", lambda: g_done)
        await w_done.resume_running_jobs()
        assert g_done.ainvoke_calls == []
        assert q_done.jobs[job_done.thread_id].status == "abstained"
        assert q_done.jobs[job_done.thread_id].terminal_reason == "ABSTAINED"

        # 4. Repo removed from ZENCI_ALLOWED_REPOS fails closed with SECURITY_VIOLATION.
        job_denied = _sample_job(repo_full_name="evil/repo")
        q_denied = _InMemoryQueue([job_denied])
        w_denied = QueueWorker(
            settings=settings,
            queue=q_denied,  # type: ignore[arg-type]
            pool=None,  # type: ignore[arg-type]
            router=object(),
            embedder=None,
            github_client=object(),
            mcp_env={},
        )
        await w_denied.resume_running_jobs()
        assert q_denied.jobs[job_denied.thread_id].status == "failed"
        assert q_denied.jobs[job_denied.thread_id].terminal_reason == "SECURITY_VIOLATION"
        assert q_denied.audits[0]["event_type"] == "SECURITY_VIOLATION"

        # 5. Unexpected exception during run_once records redacted INTERNAL_ERROR and survives.
        job_boom = _sample_job(status="queued")
        q_boom = _InMemoryQueue([job_boom])

        class _BoomGH:
            async def fetch_workflow_run_logs(self, _repo: str, _run_id: int) -> str:
                raise RuntimeError(f"boom leaking {_SECRET}")

        w_boom = QueueWorker(
            settings=settings,
            queue=q_boom,  # type: ignore[arg-type]
            pool=None,  # type: ignore[arg-type]
            router=object(),
            embedder=None,
            github_client=_BoomGH(),
            mcp_env={},
        )
        monkeypatch.setattr(qmod, "build_workflow", lambda **_kw: object())
        assert await w_boom.run_once() is True
        assert q_boom.jobs[job_boom.thread_id].status == "failed"
        assert q_boom.jobs[job_boom.thread_id].terminal_reason == "INTERNAL_ERROR"
        assert _SECRET not in (q_boom.jobs[job_boom.thread_id].error_message or "")

    asyncio.run(_run())


def test_queue_worker_shutdown_drains_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _run() -> None:
        settings = _make_settings(tmp_path)
        job1 = _sample_job(status="queued")
        job2 = _sample_job(status="queued")
        queue = _InMemoryQueue([job1, job2])
        worker = QueueWorker(
            settings=settings,
            queue=queue,  # type: ignore[arg-type]
            pool=None,  # type: ignore[arg-type]
            router=object(),
            embedder=None,
            github_client=object(),
            mcp_env={},
        )
        started = asyncio.Event()
        executed: list[str] = []

        async def _fake_execute(job: JobRecord) -> None:
            executed.append(job.thread_id)
            started.set()
            await asyncio.sleep(0.05)

        monkeypatch.setattr(worker, "_execute_job", _fake_execute)
        task = asyncio.create_task(worker.run_forever())
        await started.wait()
        worker.request_shutdown()
        await asyncio.wait_for(task, timeout=2.0)

        assert executed == [job1.thread_id]
        assert queue.jobs[job2.thread_id].status == "queued"

    asyncio.run(_run())


def _fake_router_for_resume() -> Any:
    class _FakeRouter:
        async def complete_structured(
            self,
            tier: str,
            node: str,
            messages: list[dict[str, str]],
            response_model: type[Any],
            ledger: RunCostLedger,
        ) -> Any:
            ledger.call_records.append(
                CallRecord(
                    node=node,
                    tier="triage" if tier == "triage" else "patch",
                    base_url="https://fake.test/v1",
                    model="fake",
                    input_tokens=10,
                    output_tokens=5,
                    actual_cost_usd=0.0,
                    estimated_paid_equiv_usd=0.0,
                    latency_ms=1,
                    fallback_used=False,
                    rate_limit_wait_ms=0,
                    schema_repaired=False,
                )
            )
            if response_model is DiagnosisResult:
                return DiagnosisResult(
                    root_cause_summary="subtraction instead of addition",
                    suspected_files=["src/calc.py"],
                    evidence_citations=["src/calc.py:1-2"],
                    confidence=0.95,
                    should_abstain=False,
                    abstain_reason=None,
                    injection_detected=False,
                )
            return PatchProposal(
                attempt_number=1,
                edits=[
                    SearchReplaceEdit(
                        file_path="src/calc.py",
                        search_block="return a - b",
                        replace_block="return a + b",
                        rationale="use addition instead of subtraction",
                    )
                ],
                fix_summary="Replace subtraction with addition in add() so tests pass.",
                risk_notes="none",
            )

    return _FakeRouter()


@pytest.mark.postgres
def test_postgres_queue_dedup_skip_locked_atomic_and_crash_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        pytest.skip("DATABASE_URL not set")

    import zenci.graph.workflow as wf

    async def _fake_call_mcp(_session: Any, name: str, _args: dict[str, Any] | None = None) -> Any:
        if name == "retrieve_code_context":
            return []
        return SandboxRunResult(
            passed=True,
            exit_code=0,
            suite_type="public",
            stdout_tail="1 passed",
            stderr_tail="",
            timed_out=False,
            oom_killed=False,
            boot_ms=5,
            execution_ms=10,
        ).model_dump(mode="json")

    @asynccontextmanager
    async def _fake_mcp_factory(env: dict[str, str] | None = None) -> AsyncIterator[object]:
        yield object()

    monkeypatch.setattr(wf, "call_mcp_tool", _fake_call_mcp)

    repo_dir, sha = _make_git_repo(tmp_path / "repo")

    class _LocalCloneClient:
        def clone_at_commit_sync(self, repo: str, commit_sha: str, dest_dir: Path) -> Path:
            assert commit_sha == sha
            shutil.copytree(repo_dir, dest_dir)
            return dest_dir

        async def fetch_workflow_run_logs(self, repo: str, run_id: int) -> str:
            return "FAILED tests/public/test_calc.py::test_add"

    async def _run() -> None:
        pool = create_pool(database_url, min_size=1, max_size=6)
        await pool.open()
        created_tids: list[str] = []
        try:
            await migrate(pool)
            checkpointer = AsyncPostgresSaver(pool, serde=build_checkpointer_serde())
            await checkpointer.setup()

            settings = _make_settings(tmp_path, database_url=database_url)
            queue = JobQueue(pool, secrets=(_SECRET,))

            # 1. Deduplication on idempotency_key.
            run_id_base = int(uuid.uuid4().int % 1_000_000_000) + 1
            j1, dup1 = await queue.enqueue_webhook_job(
                repo_full_name="acme/widget",
                head_sha=sha,
                base_branch="main",
                workflow_run_id=run_id_base,
                delivery_id="del-1",
            )
            created_tids.append(j1.thread_id)
            assert dup1 is False
            j1_dup, dup2 = await queue.enqueue_webhook_job(
                repo_full_name="Acme/Widget",
                head_sha=sha.upper(),
                base_branch="main",
                workflow_run_id=run_id_base,
                delivery_id="del-2",
            )
            assert dup2 is True
            assert j1_dup.thread_id == j1.thread_id

            # 2. Concurrent FOR UPDATE SKIP LOCKED claims never double-claim.
            async with pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT thread_id FROM jobs WHERE status = 'queued'")
                    pre_queued = [str(r["thread_id"]) for r in await cur.fetchall()]
            num_claimers = max(4, len(pre_queued) + 2)
            claims = await asyncio.gather(*(queue.claim_next_job() for _ in range(num_claimers)))
            claimed_jobs = [c for c in claims if c is not None]
            claimed_ids = [c.thread_id for c in claimed_jobs]
            assert len(claimed_ids) == len(set(claimed_ids))
            assert j1.thread_id in claimed_ids
            # Restore any pre-existing unrelated rows back to queued.
            unrelated_ids = [tid for tid in claimed_ids if tid != j1.thread_id]
            if unrelated_ids:
                async with pool.connection() as conn:
                    async with conn.cursor() as cur:
                        await cur.execute(
                            "UPDATE jobs SET status = 'queued', started_at = NULL "
                            "WHERE thread_id = ANY(%s::uuid[])",
                            (unrelated_ids,),
                        )
            j1_claimed = next(c for c in claimed_jobs if c.thread_id == j1.thread_id)
            assert j1_claimed.status == "running"
            assert j1_claimed.started_at is not None

            # 3. Atomic decision + audit log redaction clears error_message & sets completed_at.
            await queue.update_job_status(
                j1.thread_id, "paused_hitl", error_message=f"transient {_SECRET}"
            )
            completed = await queue.complete_decision_atomic(
                j1.thread_id,
                status="completed",
                terminal_reason="APPROVED_PR_OPENED",
                branch_name=f"zenci/{j1.thread_id[:8]}",
                draft_pr_url="https://github.com/acme/widget/pull/9",
                draft_pr_number=9,
                audit_events=[
                    ("HITL_DECISION", {"decision": "approve", "note": _SECRET}),
                    ("PR_OPENED", {"pr_number": 9}),
                ],
                trace_url="https://langfuse.local/trace/1",
            )
            assert completed is not None
            assert completed.error_message is None
            assert completed.completed_at is not None
            audits = await queue.list_audit_events(j1.thread_id)
            assert [a.event_type for a in audits] == ["HITL_DECISION", "PR_OPENED"]
            assert _SECRET not in str(audits[0].payload)
            assert "[REDACTED]" in str(audits[0].payload)

            # 4. Crash-resume proof: seed running job with deleted workspace & mid-graph checkpoint.
            j_crash, _ = await queue.enqueue_webhook_job(
                repo_full_name="acme/widget",
                head_sha=sha,
                base_branch="main",
                workflow_run_id=run_id_base + 1,
            )
            created_tids.append(j_crash.thread_id)
            claimed_crash = await queue.update_job_status(j_crash.thread_id, "running")
            assert claimed_crash is not None and claimed_crash.thread_id == j_crash.thread_id

            gh = _LocalCloneClient()
            graph = wf.build_workflow(
                router=_fake_router_for_resume(),
                pool=None,
                embedder=None,
                checkpointer=checkpointer,
                mcp_env={},
                mcp_session_factory=_fake_mcp_factory,
                dry_run_output_dir=tmp_path / "dry-run",
                workspace_rebuilder=make_github_workspace_rebuilder(gh),
            )
            init_state = build_live_initial_state(
                j_crash,
                "FAILED tests/public/test_calc.py::test_add",
                dry_run_output_dir=tmp_path / "dry-run",
            )
            config: dict[str, Any] = {
                "configurable": {"thread_id": j_crash.thread_id},
                "recursion_limit": 25,
            }
            # Run only until diagnose completes (interrupt_before simulate crash mid-run).
            with wf.track_rebuilt_workspaces():
                pre_graph = wf.build_workflow(
                    router=_fake_router_for_resume(),
                    pool=None,
                    embedder=None,
                    checkpointer=checkpointer,
                    mcp_env={},
                    mcp_session_factory=_fake_mcp_factory,
                    dry_run_output_dir=tmp_path / "dry-run",
                    workspace_rebuilder=make_github_workspace_rebuilder(gh),
                )
                # Step through ingest_run -> retrieve_context with interrupt_after.
                async for _ in pre_graph.astream(
                    init_state, config=config, interrupt_after=["retrieve_context"]
                ):
                    pass

            snap_before = await graph.aget_state(config)
            assert snap_before.next == ("diagnose",)
            # Workspace was deleted by track_rebuilt_workspaces() exiting.
            deleted_ws = snap_before.values.get("workspace_path")
            assert deleted_ws and not Path(deleted_ws).exists()

            # Restart a fresh QueueWorker and confirm resume_running_jobs finishes to paused_hitl.
            worker = QueueWorker(
                settings=settings,
                queue=queue,
                pool=pool,
                router=_fake_router_for_resume(),
                embedder=None,
                github_client=gh,
                checkpointer=checkpointer,
                mcp_env={},
                mcp_session_factory=_fake_mcp_factory,
            )
            resumed = await worker.resume_running_jobs()
            assert resumed == 1

            reloaded = await queue.get_job(j_crash.thread_id)
            assert reloaded is not None
            assert reloaded.status == "paused_hitl"
            assert reloaded.terminal_reason == "AWAITING_APPROVAL"
        finally:
            if created_tids:
                async with pool.connection() as conn:
                    async with conn.cursor() as cur:
                        await cur.execute(
                            "DELETE FROM run_audit_logs WHERE thread_id = ANY(%s::uuid[])",
                            (created_tids,),
                        )
                        await cur.execute(
                            "DELETE FROM jobs WHERE thread_id = ANY(%s::uuid[])",
                            (created_tids,),
                        )
            await pool.close()

    asyncio.run(_run())
