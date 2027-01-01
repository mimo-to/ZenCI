from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

import zenci.api.app as api_app_mod
from zenci.api import create_app
from zenci.config import Settings
from zenci.github_client import DraftPRResult, GitHubClientError
from zenci.schemas import (
    DiagnosisResult,
    HITLApprovalDecision,
    PatchProposal,
    RunCostLedger,
)

_API_KEY = "test-api-key-0123456789"
_WEBHOOK_SECRET = "test-webhook-secret-0123456789"
_GH_TOKEN = "ghp_secretTokenValue1234567890"
_REPO = "acme/demo"
_SHA = "a" * 40


def _sign(body: bytes, secret: str = _WEBHOOK_SECRET) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "database_url": "postgresql://zenci:pw@127.0.0.1:5432/zenci",
        "zenci_api_key": _API_KEY,
        "github_webhook_secret": _WEBHOOK_SECRET,
        "github_token": _GH_TOKEN,
        "zenci_allowed_repos": _REPO,
        "zenci_pr_mode": "live",
        "zenci_max_webhook_bytes": 4096,
        "embedding_api_key": "sk-emb-test-123456789",
        "embedding_model": "emb-model",
        "triage_primary_base_url": "https://llm.example.com/v1",
        "triage_primary_api_key": "sk-triage-test-123456",
        "triage_primary_model": "triage-model",
        "patch_primary_base_url": "https://llm.example.com/v1",
        "patch_primary_api_key": "sk-patch-test-123456",
        "patch_primary_model": "patch-model",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[call-arg]


def _webhook_payload(
    *,
    action: str = "completed",
    conclusion: str = "failure",
    event: str = "push",
    repo: str = _REPO,
    head_sha: str = _SHA,
    head_branch: str = "main",
    run_id: int | bool = 42,
    head_repository: dict[str, Any] | None = None,
) -> dict[str, Any]:
    wf: dict[str, Any] = {
        "id": run_id,
        "conclusion": conclusion,
        "event": event,
        "head_sha": head_sha,
        "head_branch": head_branch,
    }
    if head_repository is not None or event == "pull_request":
        wf["head_repository"] = head_repository
    return {
        "action": action,
        "repository": {"full_name": repo, "default_branch": "main"},
        "workflow_run": wf,
    }


class _InMemoryPool:
    def __init__(self, *, fail_select_1: bool = False) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}
        self.by_key: dict[str, str] = {}
        self.audit_logs: list[dict[str, Any]] = []
        self._next_audit_id = 1
        self.closed = False
        self.fail_select_1 = fail_select_1

    async def open(self, **_kwargs: Any) -> None:
        return None

    async def close(self) -> None:
        self.closed = True

    @asynccontextmanager
    async def connection(self) -> Any:
        yield _InMemoryConn(self)


class _InMemoryConn:
    def __init__(self, pool: _InMemoryPool) -> None:
        self._pool = pool

    @asynccontextmanager
    async def transaction(self) -> Any:
        yield

    @asynccontextmanager
    async def cursor(self) -> Any:
        yield _InMemoryCursor(self._pool)


class _InMemoryCursor:
    def __init__(self, pool: _InMemoryPool) -> None:
        self._pool = pool
        self._one: dict[str, Any] | None = None
        self._all: list[dict[str, Any]] = []

    async def execute(self, query: str, params: tuple[Any, ...] = ()) -> None:
        sql = " ".join(query.split())
        self._one = None
        self._all = []
        if sql == "SELECT 1":
            if self._pool.fail_select_1:
                raise RuntimeError("db down")
            self._one = {"?column?": 1}
            return
        if sql.startswith("INSERT INTO jobs"):
            tid, key, repo, sha, branch, run_id, delivery_id = params
            if key in self._pool.by_key:
                return
            now = datetime.now(UTC)
            row = {
                "thread_id": tid,
                "idempotency_key": key,
                "repo_full_name": repo,
                "head_sha": sha,
                "base_branch": branch,
                "workflow_run_id": run_id,
                "delivery_id": delivery_id,
                "status": "queued",
                "branch_name": None,
                "draft_pr_url": None,
                "draft_pr_number": None,
                "terminal_reason": None,
                "error_message": None,
                "created_at": now,
                "updated_at": now,
                "started_at": None,
                "completed_at": None,
            }
            self._pool.jobs[tid] = row
            self._pool.by_key[key] = tid
            self._one = dict(row)
            return
        if sql.startswith("SELECT * FROM jobs WHERE idempotency_key"):
            tid = self._pool.by_key.get(params[0])
            if tid is not None:
                self._one = dict(self._pool.jobs[tid])
            return
        if sql.startswith("SELECT * FROM jobs WHERE thread_id"):
            row = self._pool.jobs.get(params[0])
            if row is not None:
                self._one = dict(row)
            return
        if sql.startswith("SELECT * FROM run_audit_logs"):
            tid = params[0]
            self._all = [dict(r) for r in self._pool.audit_logs if r["thread_id"] == tid]
            return
        if sql.startswith("INSERT INTO run_audit_logs"):
            tid, event_type, payload, trace_url = params
            row = {
                "audit_id": self._pool._next_audit_id,
                "thread_id": tid,
                "event_type": event_type,
                "payload": json.loads(payload) if isinstance(payload, str) else payload,
                "trace_url": trace_url,
                "created_at": datetime.now(UTC),
            }
            self._pool._next_audit_id += 1
            self._pool.audit_logs.append(row)
            self._one = dict(row)
            return
        if sql.startswith("UPDATE jobs SET status = %s, branch_name"):
            if "WHEN %s THEN NULL" in sql:
                (
                    new_status,
                    branch_name,
                    draft_pr_url,
                    draft_pr_number,
                    terminal_reason,
                    clear_error,
                    error_message,
                    is_terminal,
                    tid,
                ) = params
                row = self._pool.jobs.get(tid)
                if row is None:
                    return
                row["status"] = new_status
                if branch_name is not None:
                    row["branch_name"] = branch_name
                if draft_pr_url is not None:
                    row["draft_pr_url"] = draft_pr_url
                if draft_pr_number is not None:
                    row["draft_pr_number"] = draft_pr_number
                if terminal_reason is not None:
                    row["terminal_reason"] = terminal_reason
                if clear_error:
                    row["error_message"] = None
                elif error_message is not None:
                    row["error_message"] = error_message
                row["updated_at"] = datetime.now(UTC)
                if is_terminal and row["completed_at"] is None:
                    row["completed_at"] = row["updated_at"]
                self._one = dict(row)
                return

            (
                new_status,
                branch_name,
                draft_pr_url,
                draft_pr_number,
                terminal_reason,
                error_message,
                is_terminal,
                tid,
            ) = params
            row = self._pool.jobs.get(tid)
            if row is None:
                return
            row["status"] = new_status
            if branch_name is not None:
                row["branch_name"] = branch_name
            if draft_pr_url is not None:
                row["draft_pr_url"] = draft_pr_url
            if draft_pr_number is not None:
                row["draft_pr_number"] = draft_pr_number
            row["terminal_reason"] = terminal_reason
            row["error_message"] = error_message
            row["updated_at"] = datetime.now(UTC)
            if is_terminal and row["completed_at"] is None:
                row["completed_at"] = row["updated_at"]
            self._one = dict(row)
            return
        raise AssertionError(f"unexpected SQL: {sql}")

    async def fetchone(self) -> dict[str, Any] | None:
        return self._one

    async def fetchall(self) -> list[dict[str, Any]]:
        return list(self._all)


class _FakeClosable:
    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class _FakeGitHubClient(_FakeClosable):
    def __init__(self) -> None:
        super().__init__()
        self.fetch_calls = 0
        self.clone_calls = 0
        self.open_pr_calls = 0
        self.fail_next_pr: Exception | None = None

    async def fetch_workflow_run_logs(self, *_args: Any, **_kwargs: Any) -> str:
        self.fetch_calls += 1
        return "FAILED"

    def clone_at_commit_sync(self, _repo: str, _sha: str, dest_dir: Path) -> Path:
        self.clone_calls += 1
        dest_dir.mkdir(parents=True, exist_ok=True)
        return dest_dir

    async def open_or_reuse_draft_pr(self, *_args: Any, **_kwargs: Any) -> DraftPRResult:
        self.open_pr_calls += 1
        if self.fail_next_pr is not None:
            exc = self.fail_next_pr
            self.fail_next_pr = None
            raise exc
        return DraftPRResult(
            branch_name="zenci/12345678",
            pr_url="https://github.com/acme/demo/pull/99",
            pr_number=99,
            reused=False,
            branch_reused=False,
        )


class _FakeObservability:
    def __init__(self) -> None:
        self.flushed = 0

    def trace_url(self, thread_id: str) -> str:
        return f"https://langfuse.local/trace/{thread_id.replace('-', '')}"

    def flush(self) -> None:
        self.flushed += 1


class _FakeSnapshot:
    def __init__(
        self,
        *,
        values: dict[str, Any] | None = None,
        interrupts: tuple[Any, ...] = (),
        next_nodes: tuple[str, ...] = (),
    ) -> None:
        self.values = values or {}
        self.interrupts = interrupts
        self.next = next_nodes


class _FakeGraph:
    def __init__(self) -> None:
        self.snapshots: dict[str, _FakeSnapshot] = {}
        self.ainvoke_inputs: list[Any] = []
        self.on_ainvoke: Any | None = None

    async def aget_state(self, config: dict[str, Any]) -> _FakeSnapshot:
        tid = config["configurable"]["thread_id"]
        return self.snapshots.get(tid, _FakeSnapshot())

    async def ainvoke(self, inp: Any, config: dict[str, Any]) -> dict[str, Any]:
        self.ainvoke_inputs.append(inp)
        tid = config["configurable"]["thread_id"]
        if self.on_ainvoke is not None:
            return await self.on_ainvoke(tid, inp)
        raise AssertionError("on_ainvoke not configured")


def _seed_job(pool: _InMemoryPool, tid: str, *, status: str = "paused_hitl") -> None:
    now = datetime.now(UTC)
    key = f"key-{tid}"
    pool.jobs[tid] = {
        "thread_id": tid,
        "idempotency_key": key,
        "repo_full_name": _REPO,
        "head_sha": _SHA,
        "base_branch": "main",
        "workflow_run_id": 100,
        "delivery_id": "del-1",
        "status": status,
        "branch_name": f"zenci/{tid[:8]}",
        "draft_pr_url": None,
        "draft_pr_number": None,
        "terminal_reason": "AWAITING_APPROVAL" if status == "paused_hitl" else None,
        "error_message": None,
        "created_at": now,
        "updated_at": now,
        "started_at": now,
        "completed_at": None,
    }
    pool.by_key[key] = tid


def _build_test_app(
    *,
    pool: _InMemoryPool | None = None,
    gh: _FakeGitHubClient | None = None,
    router: _FakeClosable | None = None,
    embedder: _FakeClosable | None = None,
    obs: _FakeObservability | None = None,
    settings: Settings | None = None,
    checker: Any | None = None,
) -> tuple[Any, _InMemoryPool, _FakeGitHubClient, _FakeClosable, _FakeClosable, _FakeObservability]:
    p = pool or _InMemoryPool()
    g = gh or _FakeGitHubClient()
    r = router or _FakeClosable()
    e = embedder or _FakeClosable()
    o = obs or _FakeObservability()
    app = create_app(
        settings or _settings(),
        pool=p,  # type: ignore[arg-type]
        github_client=g,
        router=r,
        embedder=e,
        observability=o,  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
        start_worker=False,
        sandbox_image_checker=checker or (lambda _img: True),
    )
    return app, p, g, r, e, o


def test_webhook_hmac_validation_and_bounds() -> None:
    async def _run() -> None:
        app, pool, gh, _r, _e, _o = _build_test_app()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                body = json.dumps(_webhook_payload()).encode("utf-8")

                # Missing signature -> 401
                r = await client.post("/webhooks/github", content=body)
                assert r.status_code == 401

                # Invalid signature -> 401
                r = await client.post(
                    "/webhooks/github",
                    content=body,
                    headers={"X-Hub-Signature-256": "sha256=" + "0" * 64},
                )
                assert r.status_code == 401

                # Non-ASCII signature -> 401 (no TypeError/500)
                assert (
                    api_app_mod._verify_hmac_signature(body, "sha256=é" + "0" * 63, _WEBHOOK_SECRET)
                    is False
                )
                r = await client.post(
                    "/webhooks/github",
                    content=body,
                    headers=[(b"x-hub-signature-256", b"sha256=\xc3\xa9" + b"0" * 63)],
                )
                assert r.status_code == 401

                # Oversized streamed body -> 413
                big = b"{" + b"a" * 5000 + b"}"
                r = await client.post(
                    "/webhooks/github",
                    content=big,
                    headers={"X-Hub-Signature-256": _sign(big)},
                )
                assert r.status_code == 413

                # Valid failure -> 202 < 500 ms with zero clones/logs
                t0 = time.perf_counter()
                r = await client.post(
                    "/webhooks/github",
                    content=body,
                    headers={
                        "X-GitHub-Event": "workflow_run",
                        "X-GitHub-Delivery": "del-1",
                        "X-Hub-Signature-256": _sign(body),
                    },
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                assert r.status_code == 202
                assert elapsed_ms < 500.0
                data = r.json()
                assert data["accepted"] is True
                assert data["duplicate"] is False
                assert data["status"] == "queued"
                tid = data["thread_id"]
                assert gh.fetch_calls == 0
                assert gh.clone_calls == 0

                # Duplicate -> 200 with original thread_id
                r = await client.post(
                    "/webhooks/github",
                    content=body,
                    headers={
                        "X-GitHub-Event": "workflow_run",
                        "X-GitHub-Delivery": "del-2",
                        "X-Hub-Signature-256": _sign(body),
                    },
                )
                assert r.status_code == 200
                dup = r.json()
                assert dup["accepted"] is True
                assert dup["duplicate"] is True
                assert dup["thread_id"] == tid
                assert len(pool.jobs) == 1

    asyncio.run(_run())


def test_webhook_ignores_non_failure_and_fork_prs_and_validates_payload() -> None:
    async def _run() -> None:
        app, _p, _g, _r, _e, _o = _build_test_app()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

                async def _send(obj: Any, event: str = "workflow_run") -> httpx.Response:
                    raw = json.dumps(obj).encode("utf-8")
                    return await client.post(
                        "/webhooks/github",
                        content=raw,
                        headers={
                            "X-GitHub-Event": event,
                            "X-Hub-Signature-256": _sign(raw),
                        },
                    )

                assert (await _send(_webhook_payload(), event="push")).json()["ignored"] is True
                assert (await _send(_webhook_payload(action="requested"))).json()["ignored"] is True
                assert (await _send(_webhook_payload(conclusion="success"))).json()[
                    "ignored"
                ] is True

                # Fork PR -> 200 ignored
                r = await _send(
                    _webhook_payload(
                        event="pull_request",
                        head_repository={"full_name": "evil/demo"},
                    )
                )
                assert r.status_code == 200
                assert r.json()["ignored"] is True
                assert r.json()["reason"] == "fork_pr_ignored"

                # Deleted fork PR (head_repository=None) -> 200 ignored
                r = await _send(_webhook_payload(event="pull_request", head_repository=None))
                assert r.status_code == 200
                assert r.json()["ignored"] is True

                # Non-dict truthy head_repository -> 200 ignored
                bad_fork_payload = _webhook_payload(event="pull_request")
                bad_fork_payload["workflow_run"]["head_repository"] = "evil/fork"
                r = await _send(bad_fork_payload)
                assert r.status_code == 200
                assert r.json()["ignored"] is True
                assert r.json()["reason"] == "fork_pr_ignored"

                # Non-allowlisted repo -> 403
                assert (await _send(_webhook_payload(repo="other/repo"))).status_code == 403

                # Non-dict JSON root -> 400
                assert (await _send([1, 2, 3])).status_code == 400

                # Non-dict workflow_run / repository -> 400
                assert (
                    await _send({"action": "completed", "workflow_run": "bad", "repository": {}})
                ).status_code == 400
                assert (
                    await _send({"action": "completed", "workflow_run": {}, "repository": []})
                ).status_code == 400

                # Bool workflow_run.id -> 400
                assert (await _send(_webhook_payload(run_id=True))).status_code == 400

    asyncio.run(_run())


def test_bearer_auth_runs_before_uuid_validation_and_health_is_public() -> None:
    async def _run() -> None:
        app, pool, _g, _r, _e, _o = _build_test_app(
            checker=lambda _img: True,
        )
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # /health OK
                h = await client.get("/health")
                assert h.status_code == 200
                assert h.json() == {"ok": True, "db_ok": True, "sandbox_image_ok": True}
                assert _API_KEY not in h.text
                assert _GH_TOKEN not in h.text

                # /health 503 when DB fails
                pool.fail_select_1 = True
                h2 = await client.get("/health")
                assert h2.status_code == 503
                assert h2.json()["ok"] is False
                assert h2.json()["db_ok"] is False
                pool.fail_select_1 = False

                # Missing / invalid Bearer on invalid UUID -> 401 (NOT 404/422)
                for path in (
                    "/runs/not-a-uuid",
                    "/runs/not-a-uuid/approve",
                    "/runs/not-a-uuid/reject",
                ):
                    if path.endswith(("approve", "reject")):
                        r = await client.post(path, json={"reviewer_id": "op"})
                    else:
                        r = await client.get(path)
                    assert r.status_code == 401
                    assert r.headers.get("WWW-Authenticate") == "Bearer"

                # Authenticated invalid UUID -> 422
                headers = {"Authorization": f"Bearer {_API_KEY}"}
                r_get = await client.get("/runs/not-a-uuid", headers=headers)
                assert r_get.status_code == 422
                r_app = await client.post(
                    "/runs/not-a-uuid/approve",
                    json={"reviewer_id": "op"},
                    headers=headers,
                )
                assert r_app.status_code == 422

    asyncio.run(_run())


def test_get_run_detail_and_caller_owned_fixtures_not_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        tid = str(uuid.uuid4())
        fake_graph = _FakeGraph()
        ledger = RunCostLedger(thread_id=tid)
        proposal = PatchProposal(
            edits=[
                {
                    "file_path": "src/app.py",
                    "search_block": "return 1",
                    "replace_block": "return 2",
                    "rationale": "Fix incorrect return value in add.",
                }
            ],
            fix_summary="Update add() to return 2 instead of 1.",
            risk_notes="Low risk isolated fix.",
            attempt_number=1,
        )
        diag = DiagnosisResult(
            root_cause_summary="The add helper returned the wrong constant value.",
            suspected_files=["src/app.py"],
            evidence_citations=["src/app.py:1-5"],
            confidence=0.92,
            should_abstain=False,
        )
        fake_graph.snapshots[tid] = _FakeSnapshot(
            values={
                "unified_diff": "--- a/src/app.py\n+++ b/src/app.py\n",
                "patch_proposal": proposal,
                "diagnosis": diag,
                "cost_ledger": ledger,
                "injection_detected": True,
                "retry_count": 1,
            },
            interrupts=(object(),),
            next_nodes=("await_approval",),
        )
        monkeypatch.setattr(api_app_mod, "_build_runtime_graph", lambda **_kw: fake_graph)

        app, pool, gh, router, embedder, _obs = _build_test_app()
        _seed_job(pool, tid, status="paused_hitl")
        pool.audit_logs.append(
            {
                "audit_id": 1,
                "thread_id": tid,
                "event_type": "INJECTION_ALERT",
                "payload": {"note": "flagged"},
                "trace_url": None,
                "created_at": datetime.now(UTC),
            }
        )

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r = await client.get(
                    f"/runs/{tid}",
                    headers={"Authorization": f"Bearer {_API_KEY}"},
                )
                assert r.status_code == 200
                data = r.json()
                assert data["thread_id"] == tid
                assert data["unified_diff"] == "--- a/src/app.py\n+++ b/src/app.py\n"
                assert data["fix_summary"] == proposal.fix_summary
                assert data["confidence"] == 0.92
                assert data["injection_detected"] is True
                assert data["retry_count"] == 1
                assert data["cost_ledger"]["thread_id"] == tid
                assert data["trace_url"].startswith("https://langfuse.local/trace/")
                assert len(data["audit_events"]) == 1

        assert pool.closed is False
        assert gh.closed is False
        assert router.closed is False
        assert embedder.closed is False

    asyncio.run(_run())


def test_approve_idempotency_transient_502_and_conflicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        tid = str(uuid.uuid4())
        fake_graph = _FakeGraph()
        pr_url = f"https://github.com/{_REPO}/pull/99"
        calls = {"resume": 0}

        async def _on_invoke(thread_id: str, inp: Any) -> dict[str, Any]:
            calls["resume"] += 1
            if calls["resume"] == 1:
                raise GitHubClientError("GitHub 502 upstream error")
            if inp is None:
                return {
                    "terminal_status": "completed",
                    "terminal_reason": "APPROVED_PR_OPENED",
                    "draft_pr_url": pr_url,
                    "draft_pr_number": 99,
                }
            decision: HITLApprovalDecision = inp.resume
            if decision.decision == "reject":
                return {
                    "terminal_status": "completed",
                    "terminal_reason": "REJECTED_BY_HUMAN",
                }
            return {
                "terminal_status": "completed",
                "terminal_reason": "APPROVED_PR_OPENED",
                "draft_pr_url": pr_url,
                "draft_pr_number": 99,
            }

        fake_graph.on_ainvoke = _on_invoke
        fake_graph.snapshots[tid] = _FakeSnapshot(
            interrupts=(object(),),
            next_nodes=("await_approval",),
        )
        monkeypatch.setattr(api_app_mod, "_build_runtime_graph", lambda **_kw: fake_graph)

        app, pool, _g, _r, _e, _o = _build_test_app()
        _seed_job(pool, tid, status="paused_hitl")
        headers = {"Authorization": f"Bearer {_API_KEY}"}

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Transient GitHub 502 -> keeps paused_hitl, zero PR_OPENED audit row
                r1 = await client.post(
                    f"/runs/{tid}/approve",
                    json={"reviewer_id": "op1"},
                    headers=headers,
                )
                assert r1.status_code == 502
                assert pool.jobs[tid]["status"] == "paused_hitl"
                assert pool.jobs[tid]["error_message"] is not None
                assert all(a["event_type"] != "PR_OPENED" for a in pool.audit_logs)

                # Simulate post-checkpoint crash before jobs updated (next=["open_draft_pr"])
                fake_graph.snapshots[tid] = _FakeSnapshot(
                    interrupts=(),
                    next_nodes=("open_draft_pr",),
                )

                # 2. Subsequent /reject while open_draft_pr is pending -> 409 (no PR opened!)
                r_rej = await client.post(
                    f"/runs/{tid}/reject",
                    json={"reviewer_id": "op1"},
                    headers=headers,
                )
                assert r_rej.status_code == 409
                assert pool.jobs[tid]["status"] == "paused_hitl"

                # 3. Retry /approve -> recovers via ainvoke(None), clears error_message
                r2 = await client.post(
                    f"/runs/{tid}/approve",
                    json={"reviewer_id": "op1"},
                    headers=headers,
                )
                assert r2.status_code == 200
                assert fake_graph.ainvoke_inputs[-1] is None
                body2 = r2.json()
                assert body2["idempotent"] is False
                assert body2["draft_pr_url"] == pr_url
                assert pool.jobs[tid]["error_message"] is None
                assert pool.jobs[tid]["status"] == "completed"

                # 4. Double /approve -> 200 idempotent=True, zero extra ainvoke calls
                calls_before = len(fake_graph.ainvoke_inputs)
                r3 = await client.post(
                    f"/runs/{tid}/approve",
                    json={"reviewer_id": "op1"},
                    headers=headers,
                )
                assert r3.status_code == 200
                assert r3.json()["idempotent"] is True
                assert r3.json()["draft_pr_url"] == pr_url
                assert len(fake_graph.ainvoke_inputs) == calls_before

                # 5. Reject after approve -> 409
                r4 = await client.post(
                    f"/runs/{tid}/reject",
                    json={"reviewer_id": "op1"},
                    headers=headers,
                )
                assert r4.status_code == 409

    asyncio.run(_run())


def test_reject_and_approve_after_reject_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        tid = str(uuid.uuid4())
        fake_graph = _FakeGraph()

        async def _on_invoke(_thread_id: str, _inp: Any) -> dict[str, Any]:
            return {
                "terminal_status": "completed",
                "terminal_reason": "REJECTED_BY_HUMAN",
            }

        fake_graph.on_ainvoke = _on_invoke
        fake_graph.snapshots[tid] = _FakeSnapshot(
            interrupts=(object(),),
            next_nodes=("await_approval",),
        )
        monkeypatch.setattr(api_app_mod, "_build_runtime_graph", lambda **_kw: fake_graph)

        app, pool, _g, _r, _e, _o = _build_test_app()
        _seed_job(pool, tid, status="paused_hitl")
        headers = {"Authorization": f"Bearer {_API_KEY}"}

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r1 = await client.post(
                    f"/runs/{tid}/reject",
                    json={"reviewer_id": "op1", "comment": "no thanks"},
                    headers=headers,
                )
                assert r1.status_code == 200
                assert r1.json()["idempotent"] is False
                assert r1.json()["terminal_reason"] == "REJECTED_BY_HUMAN"

                r2 = await client.post(
                    f"/runs/{tid}/reject",
                    json={"reviewer_id": "op1"},
                    headers=headers,
                )
                assert r2.status_code == 200
                assert r2.json()["idempotent"] is True

                r3 = await client.post(
                    f"/runs/{tid}/approve",
                    json={"reviewer_id": "op1"},
                    headers=headers,
                )
                assert r3.status_code == 409

    asyncio.run(_run())


def test_post_checkpoint_reconciliation_records_audit_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        tid_app = str(uuid.uuid4())
        tid_rej = str(uuid.uuid4())
        pr_url = f"https://github.com/{_REPO}/pull/101"
        fake_graph = _FakeGraph()
        fake_graph.snapshots[tid_app] = _FakeSnapshot(
            values={
                "draft_pr_url": pr_url,
                "draft_pr_number": 101,
                "terminal_reason": "APPROVED_PR_OPENED",
                "human_decision": HITLApprovalDecision(
                    thread_id=tid_app,
                    decision="approve",
                    reviewer_id="ckpt-reviewer",
                    comment=f"ok {_GH_TOKEN}",
                    decided_at=datetime.now(UTC),
                ),
            },
            interrupts=(),
            next_nodes=(),
        )
        fake_graph.snapshots[tid_rej] = _FakeSnapshot(
            values={
                "terminal_reason": "REJECTED_BY_HUMAN",
                "human_decision": HITLApprovalDecision(
                    thread_id=tid_rej,
                    decision="reject",
                    reviewer_id="ckpt-rejector",
                    comment="nope",
                    decided_at=datetime.now(UTC),
                ),
            },
            interrupts=(),
            next_nodes=(),
        )
        monkeypatch.setattr(api_app_mod, "_build_runtime_graph", lambda **_kw: fake_graph)

        app, pool, _g, _r, _e, _o = _build_test_app()
        _seed_job(pool, tid_app, status="paused_hitl")
        _seed_job(pool, tid_rej, status="paused_hitl")
        headers = {"Authorization": f"Bearer {_API_KEY}"}

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r_app = await client.post(
                    f"/runs/{tid_app}/approve",
                    json={"reviewer_id": "retry-op"},
                    headers=headers,
                )
                assert r_app.status_code == 200
                assert r_app.json()["idempotent"] is True
                app_events = [a for a in pool.audit_logs if a["thread_id"] == tid_app]
                assert [a["event_type"] for a in app_events] == ["HITL_DECISION", "PR_OPENED"]
                assert app_events[0]["payload"]["reviewer_id"] == "ckpt-reviewer"
                assert _GH_TOKEN not in json.dumps(app_events[0]["payload"])

                r_rej = await client.post(
                    f"/runs/{tid_rej}/reject",
                    json={"reviewer_id": "retry-op"},
                    headers=headers,
                )
                assert r_rej.status_code == 200
                assert r_rej.json()["idempotent"] is True
                rej_events = [a for a in pool.audit_logs if a["thread_id"] == tid_rej]
                assert [a["event_type"] for a in rej_events] == ["HITL_DECISION"]
                assert rej_events[0]["payload"]["reviewer_id"] == "ckpt-rejector"

                # GET redacts human_decision.comment
                r_detail = await client.get(f"/runs/{tid_app}", headers=headers)
                assert r_detail.status_code == 200
                assert _GH_TOKEN not in r_detail.text

    asyncio.run(_run())


def test_lock_registry_prunes_and_health_non_blocking() -> None:
    async def _run() -> None:
        reg = api_app_mod._LockRegistry()
        order: list[str] = []

        async def _holder(name: str, delay: float) -> None:
            async with reg.acquire("t1"):
                order.append(f"enter-{name}")
                await asyncio.sleep(delay)
                order.append(f"exit-{name}")

        await asyncio.gather(_holder("a", 0.02), _holder("b", 0.01))
        assert order in (
            ["enter-a", "exit-a", "enter-b", "exit-b"],
            ["enter-b", "exit-b", "enter-a", "exit-a"],
        )
        assert reg._locks == {}

        def _slow_checker(_img: str) -> bool:
            time.sleep(0.15)
            return True

        app, _p, _g, _r, _e, _o = _build_test_app(checker=_slow_checker)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                loop_tick = False

                async def _ping_loop() -> None:
                    nonlocal loop_tick
                    await asyncio.sleep(0.02)
                    loop_tick = True

                health_resp, _ = await asyncio.gather(client.get("/health"), _ping_loop())
                assert health_resp.status_code == 200
                assert loop_tick is True

    asyncio.run(_run())


def test_owned_teardown_isolates_close_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FailingRouter(_FakeClosable):
        async def aclose(self) -> None:
            self.closed = True
            raise RuntimeError("router close failed")

    async def _run() -> None:
        fake_router = _FailingRouter()
        fake_embedder = _FakeClosable()
        fake_gh = _FakeClosable()
        caller_pool = _InMemoryPool()

        monkeypatch.setattr(api_app_mod.ModelRouter, "from_settings", lambda _s: fake_router)
        monkeypatch.setattr(api_app_mod.OpenAIEmbedder, "from_settings", lambda _s: fake_embedder)
        monkeypatch.setattr(api_app_mod.GitHubClient, "from_settings", lambda _s: fake_gh)

        app = create_app(
            _settings(),
            pool=caller_pool,  # type: ignore[arg-type]
            checkpointer=InMemorySaver(),
            start_worker=False,
            sandbox_image_checker=lambda _img: True,
        )
        async with app.router.lifespan_context(app):
            pass

        assert fake_router.closed is True
        assert fake_embedder.closed is True
        assert fake_gh.closed is True
        assert caller_pool.closed is False

    asyncio.run(_run())
