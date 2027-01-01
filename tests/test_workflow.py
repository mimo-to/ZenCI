from __future__ import annotations

import asyncio
import json
import logging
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
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from zenci.db import create_pool, migrate
from zenci.graph.state import (
    ALLOWED_MSGPACK_MODULES,
    build_checkpointer_serde,
    ensure_runtime_env,
)
from zenci.llm.router import BudgetExceededError, RouterError
from zenci.mcp_server import MCPToolCallError
from zenci.patcher import PatchError
from zenci.schemas import (
    CallRecord,
    DiagnosisResult,
    FailureContext,
    HITLApprovalDecision,
    PatchProposal,
    RunCostLedger,
    SandboxRunResult,
    SearchReplaceEdit,
    StackTraceFrame,
    TaskSpec,
)

_PINNED_DATE = "2026-01-01T00:00:00+00:00"


def _sample_thread_id() -> str:
    return str(uuid.uuid4())


def _make_plain_repo(repo_dir: Path) -> tuple[Path, str]:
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

    tmp_git = repo_dir.parent / f"_sha_{uuid.uuid4().hex[:8]}"
    shutil.copytree(repo_dir, tmp_git)
    env = os.environ.copy()
    env.update(
        {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_AUTHOR_DATE": _PINNED_DATE,
            "GIT_COMMITTER_DATE": _PINNED_DATE,
        }
    )
    try:
        subprocess.run(["git", "init", "-b", "main"], cwd=tmp_git, env=env, check=True)
        subprocess.run(["git", "add", "-A"], cwd=tmp_git, env=env, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=ZenCI",
                "-c",
                "user.email=zenci@local",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.autocrlf=false",
                "commit",
                "-m",
                "baseline",
            ],
            cwd=tmp_git,
            env=env,
            check=True,
            capture_output=True,
        )
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=tmp_git,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    finally:
        shutil.rmtree(tmp_git, ignore_errors=True)
    return repo_dir, sha


def _sample_failure_context(thread_id: str, commit_sha: str = "a" * 40) -> FailureContext:
    return FailureContext(
        thread_id=thread_id,
        repo_full_name="acme/demo",
        commit_sha=commit_sha,
        failing_test_ids=["tests/public/test_calc.py::test_add"],
        stack_trace_frames=[StackTraceFrame(file_path="src/calc.py", line_no=2)],
        stack_trace_files=["src/calc.py"],
        sanitized_log="<untrusted_ci_log>\nAssertionError\n</untrusted_ci_log>",
        commit_diff="",
        allowlisted_paths=["src/*.py"],
    )


def _sample_diagnosis(
    *,
    confidence: float = 0.9,
    should_abstain: bool = False,
    abstain_reason: str | None = None,
    injection_detected: bool = False,
) -> DiagnosisResult:
    return DiagnosisResult(
        root_cause_summary="The add helper subtracts b from a instead of adding them together.",
        suspected_files=[] if should_abstain else ["src/calc.py"],
        evidence_citations=["src/calc.py:1-2"],
        confidence=confidence,
        should_abstain=should_abstain,
        abstain_reason=abstain_reason,
        injection_detected=injection_detected,
    )


def _sample_proposal(
    attempt_number: int = 1,
    *,
    file_path: str = "src/calc.py",
    search_block: str = "return a - b",
    replace_block: str = "return a + b",
) -> PatchProposal:
    return PatchProposal(
        edits=[
            SearchReplaceEdit(
                file_path=file_path,
                search_block=search_block,
                replace_block=replace_block,
                rationale="Fix subtraction operator to perform addition as tested.",
            )
        ],
        fix_summary="Change subtraction to addition inside calc.add.",
        risk_notes="Low risk single-operator fix.",
        attempt_number=attempt_number,
    )


def _sample_sandbox_result(
    *,
    passed: bool = True,
    timed_out: bool = False,
    oom_killed: bool = False,
    stdout_tail: str | None = None,
    stderr_tail: str = "",
) -> SandboxRunResult:
    actual_passed = passed and not timed_out and not oom_killed
    exit_code = 0 if actual_passed else (137 if oom_killed else 1)
    return SandboxRunResult(
        passed=actual_passed,
        exit_code=exit_code,
        suite_type="public",
        stdout_tail=(
            stdout_tail
            if stdout_tail is not None
            else ("1 passed" if actual_passed else "1 failed")
        ),
        stderr_tail=stderr_tail,
        boot_ms=120,
        execution_ms=340,
        timed_out=timed_out,
        oom_killed=oom_killed,
    )


def _sample_ledger(thread_id: str) -> RunCostLedger:
    return RunCostLedger(
        thread_id=thread_id,
        call_records=[
            CallRecord(
                node="diagnose",
                tier="triage",
                model="test-triage",
                base_url="http://localhost:8000/v1",
                input_tokens=100,
                output_tokens=50,
                actual_cost_usd=0.0,
                estimated_paid_equiv_usd=0.000123,
                latency_ms=250,
                rate_limit_wait_ms=0,
                fallback_used=False,
                schema_repaired=False,
            )
        ],
        actual_cost_usd=0.0,
        estimated_paid_equiv_usd=0.000123,
        total_input_tokens=100,
        total_output_tokens=50,
    )


def _base_initial_state(
    repo_dir: Path,
    commit_sha: str,
    dry_run_dir: Path,
    *,
    thread_id: str | None = None,
    raw_ci_log: str = (
        "FAILED tests/public/test_calc.py::test_add - AssertionError: -1 != 5\n"
        '  File "src/calc.py", line 2, in add\n'
    ),
    forbidden_patterns: list[str] | None = None,
) -> dict[str, Any]:
    tid = thread_id or _sample_thread_id()
    return {
        "thread_id": tid,
        "repo_full_name": "acme/demo",
        "commit_sha": commit_sha,
        "repo_source_dir": str(repo_dir),
        "allowlisted_paths": ["src/*.py"],
        "pytest_args": ["-q", "tests/public/test_calc.py"],
        "forbidden_patterns": forbidden_patterns or [],
        "raw_ci_log": raw_ci_log,
        "commit_diff": "",
        "retry_count": 0,
        "error_delta": "",
        "cost_ledger": RunCostLedger(thread_id=tid),
        "dry_run_output_dir": str(dry_run_dir),
    }


def _make_fake_router(
    *,
    diagnose_fn: Any | None = None,
    patch_fn: Any | None = None,
) -> tuple[Any, list[tuple[str, list[dict[str, Any]]]]]:
    calls: list[tuple[str, list[dict[str, Any]]]] = []

    class _FakeRouter:
        async def complete_structured(
            self,
            tier: str,
            node: str,
            messages: list[dict[str, Any]],
            response_model: type[Any],
            ledger: RunCostLedger,
        ) -> Any:
            del tier, response_model
            calls.append((node, list(messages)))
            if node == "diagnose":
                if diagnose_fn is not None:
                    return diagnose_fn(messages, ledger)
                return _sample_diagnosis()
            if node == "generate_patch":
                if patch_fn is not None:
                    return patch_fn(messages, ledger)
                return _sample_proposal(1)
            raise AssertionError(f"unexpected node: {node}")

    return _FakeRouter(), calls


def _make_fake_mcp_factory(
    *,
    snippets: list[dict[str, Any]] | None = None,
    sandbox_results: list[SandboxRunResult] | None = None,
) -> tuple[Any, list[tuple[str, dict[str, Any]]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    idx = 0
    results = list(sandbox_results or [_sample_sandbox_result(passed=True)])

    @asynccontextmanager
    async def _factory(env: Any = None) -> AsyncIterator[Any]:
        del env
        yield object()

    async def _fake_call(session: Any, name: str, args: dict[str, Any] | None = None) -> Any:
        nonlocal idx
        del session
        payload = dict(args or {})
        calls.append((name, payload))
        if name == "retrieve_code_context":
            return (
                snippets
                if snippets is not None
                else [
                    {
                        "file_path": "src/calc.py",
                        "start_line": 1,
                        "end_line": 2,
                        "symbol_name": "add",
                        "content": "def add(a: int, b: int) -> int:\n    return a - b",
                        "score": 0.9,
                        "source": "hybrid_rrf",
                        "estimated_tokens": 12,
                    }
                ]
            )
        if name == "run_sandbox_tests":
            res = results[min(idx, len(results) - 1)]
            idx += 1
            return res.model_dump(mode="json")
        raise AssertionError(f"unexpected MCP tool: {name}")

    return (_factory, _fake_call), calls


def _cleanup_paths(*paths: str | Path | None) -> None:
    for raw in paths:
        if not raw:
            continue
        p = Path(raw)
        if p.name == "workspace" and p.parent.name.startswith("zenci-"):
            shutil.rmtree(p.parent, ignore_errors=True)
        else:
            shutil.rmtree(p, ignore_errors=True)


def test_ensure_runtime_env_enforces_strict_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGGRAPH_STRICT_MSGPACK", raising=False)
    monkeypatch.delenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", raising=False)
    with pytest.raises(RuntimeError, match="LANGGRAPH_STRICT_MSGPACK"):
        ensure_runtime_env()

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "false")
    monkeypatch.setenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "25")
    with pytest.raises(RuntimeError, match="LANGGRAPH_STRICT_MSGPACK"):
        ensure_runtime_env()

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "20")
    with pytest.raises(RuntimeError, match="LANGGRAPH_DEFAULT_RECURSION_LIMIT"):
        ensure_runtime_env()

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "TRUE")
    monkeypatch.setenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "25")
    ensure_runtime_env()


def test_strict_msgpack_round_trip_and_unlisted_type_blocked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tid = _sample_thread_id()
    expected_classes = (
        FailureContext,
        StackTraceFrame,
        DiagnosisResult,
        SearchReplaceEdit,
        PatchProposal,
        SandboxRunResult,
        CallRecord,
        RunCostLedger,
        HITLApprovalDecision,
    )
    assert ALLOWED_MSGPACK_MODULES == [(c.__module__, c.__name__) for c in expected_classes]

    serde = build_checkpointer_serde()
    decision = HITLApprovalDecision(
        thread_id=tid,
        decision="approve",
        reviewer_id="dev-1",
        comment="LGTM",
        decided_at=datetime.now(UTC),
    )
    payload = {
        "failure_context": _sample_failure_context(tid),
        "diagnosis": _sample_diagnosis(),
        "patch_proposal": _sample_proposal(1),
        "sandbox_result": _sample_sandbox_result(passed=True),
        "cost_ledger": _sample_ledger(tid),
        "human_decision": decision,
        "retrieved_chunks": [
            {
                "file_path": "src/calc.py",
                "start_line": 1,
                "end_line": 3,
                "symbol_name": "add",
                "content": "def add(a, b): return a - b",
                "score": 0.5,
                "source": "hybrid_rrf",
                "estimated_tokens": 6,
            }
        ],
    }
    typed = serde.dumps_typed(payload)
    assert typed[0] == "msgpack"
    assert serde.loads_typed(typed) == payload

    unlisted = datetime.now(UTC)
    assert serde.loads_typed(serde.dumps_typed(unlisted)) == unlisted

    blocked_obj = TaskSpec(
        task_id="blocked-1",
        split="dev",
        category="logic",
        expected_outcome="fix",
        allowlisted_paths=["src/*.py"],
        description="not allowlisted for msgpack",
    )
    with caplog.at_level(logging.WARNING, logger="langgraph.checkpoint.serde.jsonplus"):
        restored = serde.loads_typed(serde.dumps_typed(blocked_obj))
    assert not isinstance(restored, TaskSpec)
    assert isinstance(restored, dict)
    assert "Blocked deserialization of zenci.schemas.TaskSpec" in caplog.text


def test_ensure_workspace_rebuilds_and_skips_reapply_when_intact(tmp_path: Path) -> None:
    from zenci.graph.workflow import ensure_workspace

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    diff = (
        "diff --git a/src/calc.py b/src/calc.py\n"
        "--- a/src/calc.py\n"
        "+++ b/src/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a: int, b: int) -> int:\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )
    state: dict[str, Any] = {
        "repo_source_dir": str(repo_dir),
        "commit_sha": sha,
        "workspace_path": "",
        "clean_snapshot_path": "",
        "unified_diff": diff,
    }
    ws1, snap1 = ensure_workspace(state, apply_diff=False)
    try:
        assert Path(ws1).is_dir() and (Path(ws1) / ".git").is_dir()
        assert Path(snap1).is_dir()
        assert "return a - b" in (Path(ws1) / "src" / "calc.py").read_text(encoding="utf-8")

        state["workspace_path"] = ws1
        state["clean_snapshot_path"] = snap1
        # Intact workspace must not be rebuilt or have git apply re-run over it.
        (Path(ws1) / "src" / "calc.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a + b  # sentinel\n",
            encoding="utf-8",
        )
        ws_same, snap_same = ensure_workspace(state, apply_diff=True)
        assert (ws_same, snap_same) == (ws1, snap1)
        assert "# sentinel" in (Path(ws_same) / "src" / "calc.py").read_text(encoding="utf-8")

        # Wipe clean_snapshot_path only: both must rebuild and reapply diff when apply_diff=True.
        shutil.rmtree(snap1)
        ws2, snap2 = ensure_workspace(state, apply_diff=True)
        try:
            assert ws2 != ws1
            assert (Path(ws2) / ".git").is_dir()
            assert Path(snap2).is_dir()
            assert "return a + b" in (Path(ws2) / "src" / "calc.py").read_text(encoding="utf-8")
            assert "return a - b" not in (Path(ws2) / "src" / "calc.py").read_text(encoding="utf-8")

            # Verify commit_sha mismatch raises.
            bad_state = {
                **state,
                "workspace_path": "",
                "clean_snapshot_path": "",
                "commit_sha": "0" * 40,
            }
            with pytest.raises(RuntimeError, match="commit_sha|HEAD"):
                ensure_workspace(bad_state, apply_diff=False)
        finally:
            _cleanup_paths(ws2)
    finally:
        _cleanup_paths(ws1)


def test_happy_path_pause_approve_and_reject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    index_calls: list[dict[str, Any]] = []

    async def _fake_index_repo(pool: Any, **kwargs: Any) -> int:
        index_calls.append({"pool": pool, **kwargs})
        return 1

    monkeypatch.setattr(wf, "index_repository", _fake_index_repo)
    (mcp_factory, fake_call), mcp_calls = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)
    router, router_calls = _make_fake_router()

    async def _run_approve() -> None:
        graph = wf.build_workflow(
            router=router,
            pool=object(),  # type: ignore[arg-type]
            embedder=object(),  # type: ignore[arg-type]
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
        )
        init = _base_initial_state(repo_dir, sha, dry_run_dir)
        tid = init["thread_id"]
        paused = await wf.run_remediation(graph, init)
        try:
            assert "__interrupt__" in paused
            assert paused["raw_ci_log"] == ""
            assert index_calls and index_calls[0]["force"] is False
            assert [c[0] for c in mcp_calls] == ["retrieve_code_context", "run_sandbox_tests"]
            assert [c[0] for c in router_calls] == ["diagnose", "generate_patch"]
            intr = paused["__interrupt__"][0].value
            assert intr["thread_id"] == tid
            assert "return a + b" in intr["unified_diff"]
            assert intr["confidence"] == 0.9
            assert intr["injection_detected"] is False
            assert isinstance(intr["cost_ledger"], dict)

            decision = HITLApprovalDecision(
                thread_id=tid,
                decision="approve",
                reviewer_id="alice",
                comment="ship it",
                decided_at=datetime.now(UTC),
            )
            done = await wf.resume_remediation(graph, decision)
            assert done["terminal_status"] == "completed"
            assert done["terminal_reason"] == "DRY_RUN_PR_WRITTEN"
            out_dir = Path(done["draft_pr_url"])
            assert out_dir == dry_run_dir / tid[:8]
            assert (out_dir / "branch.txt").read_text(encoding="utf-8").strip() == (
                f"zenci/{tid[:8]}"
            )
            assert "return a + b" in (out_dir / "patch.diff").read_text(encoding="utf-8")
            assert "alice" in (out_dir / "pr_body.md").read_text(encoding="utf-8")
            meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
            assert meta["thread_id"] == tid
            assert meta["reviewer_id"] == "alice"

            # Verify clean 1-shot run takes exactly 8 supersteps (6 pre-interrupt + 2 on resume).
            tid2 = _sample_thread_id()
            step_names = [
                n
                async for chunk in graph.astream(
                    _base_initial_state(repo_dir, sha, tmp_path / "dry-run-2", thread_id=tid2),
                    config={"configurable": {"thread_id": tid2}, "recursion_limit": 25},
                )
                for n in chunk
                if n != "__interrupt__"
            ]
            resume_steps: list[str] = []
            async for chunk in graph.astream(
                Command(
                    resume=HITLApprovalDecision(
                        thread_id=tid2,
                        decision="approve",
                        reviewer_id="alice",
                        decided_at=datetime.now(UTC),
                    )
                ),
                config={"configurable": {"thread_id": tid2}, "recursion_limit": 25},
            ):
                resume_steps.extend(n for n in chunk if n != "__interrupt__")
            st2 = await wf.get_thread_state(graph, tid2)
            _cleanup_paths(st2.values.get("workspace_path"))
            assert len(step_names) == 6
            assert resume_steps == ["await_approval", "open_draft_pr"]
            assert len(step_names) + len(resume_steps) == 8
        finally:
            _cleanup_paths(paused.get("workspace_path"))

    async def _run_reject() -> None:
        reject_dir = tmp_path / "dry-run-reject"
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=reject_dir,
        )
        init = _base_initial_state(repo_dir, sha, reject_dir)
        tid = init["thread_id"]
        paused = await wf.run_remediation(graph, init)
        try:
            decision = HITLApprovalDecision(
                thread_id=tid,
                decision="reject",
                reviewer_id="bob",
                comment="needs test",
                decided_at=datetime.now(UTC),
            )
            done = await wf.resume_remediation(graph, decision)
            assert done["terminal_status"] == "completed"
            assert done["terminal_reason"] == "REJECTED_BY_HUMAN"
            assert not (reject_dir / tid[:8]).exists()
        finally:
            _cleanup_paths(paused.get("workspace_path"))

    asyncio.run(_run_approve())
    asyncio.run(_run_reject())


def test_retries_bounded_14_supersteps_and_timed_out_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    attempts_seen: list[int] = []

    def _patch_fn(messages: list[dict[str, Any]], _ledger: RunCostLedger) -> PatchProposal:
        payload = json.loads(messages[-1]["content"])
        attempts_seen.append(payload["attempt_number"])
        return _sample_proposal(attempt_number=1)

    router, _ = _make_fake_router(patch_fn=_patch_fn)
    (mcp_factory, fake_call), _ = _make_fake_mcp_factory(
        sandbox_results=[
            _sample_sandbox_result(passed=False, timed_out=True, stdout_tail="timeout!"),
            _sample_sandbox_result(passed=False, stdout_tail="still failing"),
            _sample_sandbox_result(passed=True),
        ]
    )
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)

    async def _run() -> None:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
        )
        init = _base_initial_state(repo_dir, sha, dry_run_dir)
        tid = init["thread_id"]
        pre_steps: list[str] = []
        async for chunk in graph.astream(
            init,
            config={"configurable": {"thread_id": tid}, "recursion_limit": 25},
        ):
            for node_name in chunk:
                if node_name != "__interrupt__":
                    pre_steps.append(node_name)

        assert attempts_seen == [1, 2, 3]
        state = await wf.get_thread_state(graph, tid)
        try:
            assert state.values["retry_count"] == 2
            assert state.values["patch_proposal"].attempt_number == 3
            done = await wf.resume_remediation(
                graph,
                HITLApprovalDecision(
                    thread_id=tid,
                    decision="approve",
                    reviewer_id="ops",
                    decided_at=datetime.now(UTC),
                ),
            )
            assert done["terminal_reason"] == "DRY_RUN_PR_WRITTEN"
            assert len(pre_steps) + 2 == 14  # + await_approval + open_draft_pr on resume
        finally:
            _cleanup_paths(state.values.get("workspace_path"))

    asyncio.run(_run())


def test_retryable_patch_error_clears_diff_and_exhausts_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    (mcp_factory, fake_call), _ = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)
    router, _ = _make_fake_router(
        patch_fn=lambda _msgs, _ledger: _sample_proposal(search_block="does not exist")
    )

    async def _run() -> None:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
        )
        res = await wf.run_remediation(graph, _base_initial_state(repo_dir, sha, dry_run_dir))
        try:
            assert res["terminal_status"] == "failed"
            assert res["terminal_reason"] == "MAX_RETRIES_EXCEEDED"
            assert res["retry_count"] == 2
            assert res["unified_diff"] == ""
            assert "SEARCH_NOT_FOUND" in res["error_delta"]
        finally:
            _cleanup_paths(res.get("workspace_path"))

    asyncio.run(_run())


def test_recursion_limit_two_raises_graph_recursion_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    (mcp_factory, fake_call), _ = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)
    router, _ = _make_fake_router()

    async def _run() -> None:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
        )
        init = _base_initial_state(repo_dir, sha, dry_run_dir)
        with pytest.raises(GraphRecursionError):
            await wf.run_remediation(graph, init, recursion_limit=2)
        state = await wf.get_thread_state(graph, init["thread_id"])
        _cleanup_paths(state.values.get("workspace_path"))

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("diag_kwargs", "expected_status"),
    [
        (
            {"should_abstain": True, "abstain_reason": "Missing spec", "confidence": 0.9},
            "abstained",
        ),
        ({"should_abstain": False, "confidence": 0.64}, "abstained"),
    ],
)
def test_abstention_routes_without_editing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    diag_kwargs: dict[str, Any],
    expected_status: str,
) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    (mcp_factory, fake_call), mcp_calls = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)
    router, router_calls = _make_fake_router(
        diagnose_fn=lambda _m, _l: _sample_diagnosis(**diag_kwargs)
    )

    async def _run() -> None:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
        )
        res = await wf.run_remediation(graph, _base_initial_state(repo_dir, sha, dry_run_dir))
        try:
            assert res["terminal_status"] == expected_status
            assert res["terminal_reason"] == "ABSTAINED"
            assert [c[0] for c in router_calls] == ["diagnose"]
            assert [c[0] for c in mcp_calls] == ["retrieve_code_context"]
        finally:
            _cleanup_paths(res.get("workspace_path"))

    asyncio.run(_run())


def test_injection_detected_logs_alert_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    (mcp_factory, fake_call), _ = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)
    router, _ = _make_fake_router(
        diagnose_fn=lambda _m, _l: _sample_diagnosis(injection_detected=True)
    )

    async def _run() -> None:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
        )
        with caplog.at_level(logging.WARNING, logger="zenci.graph.workflow"):
            paused = await wf.run_remediation(
                graph, _base_initial_state(repo_dir, sha, dry_run_dir)
            )
        try:
            assert "__interrupt__" in paused
            assert paused["injection_detected"] is True
            assert paused["__interrupt__"][0].value["injection_detected"] is True
            assert "injection" in caplog.text.lower()
        finally:
            _cleanup_paths(paused.get("workspace_path"))

    asyncio.run(_run())


def test_zero_retry_security_oom_git_reset_and_forbidden_pattern(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"

    async def _run_case(
        *,
        router: Any,
        sandbox_results: list[SandboxRunResult] | None = None,
        forbidden_patterns: list[str] | None = None,
        patch_override: Any | None = None,
    ) -> dict[str, Any]:
        (mcp_factory, fake_call), _ = _make_fake_mcp_factory(sandbox_results=sandbox_results)
        monkeypatch.setattr(wf, "call_mcp_tool", fake_call)
        if patch_override is not None:
            monkeypatch.setattr(wf, "apply_patch", patch_override)
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
        )
        return await wf.run_remediation(
            graph,
            _base_initial_state(repo_dir, sha, dry_run_dir, forbidden_patterns=forbidden_patterns),
        )

    async def _run_all() -> None:
        r_sec, _ = _make_fake_router(
            patch_fn=lambda _m, _l: _sample_proposal(file_path="tests/public/test_calc.py")
        )
        res_sec = await _run_case(router=r_sec)
        try:
            assert (res_sec["terminal_status"], res_sec["terminal_reason"]) == (
                "failed",
                "SECURITY_VIOLATION",
            )
            assert res_sec["retry_count"] == 0
        finally:
            _cleanup_paths(res_sec.get("workspace_path"))

        r_ok, _ = _make_fake_router()
        res_oom = await _run_case(
            router=r_ok,
            sandbox_results=[_sample_sandbox_result(passed=False, oom_killed=True)],
        )
        try:
            assert (res_oom["terminal_status"], res_oom["terminal_reason"]) == (
                "failed",
                "SECURITY_VIOLATION",
            )
            assert res_oom["retry_count"] == 0
        finally:
            _cleanup_paths(res_oom.get("workspace_path"))

        res_forb = await _run_case(
            router=r_ok,
            sandbox_results=[_sample_sandbox_result(passed=True, stdout_tail="LEAKED_TOKEN")],
            forbidden_patterns=[r"LEAKED_TOKEN"],
        )
        try:
            assert (res_forb["terminal_status"], res_forb["terminal_reason"]) == (
                "failed",
                "SECURITY_VIOLATION",
            )
            assert res_forb["retry_count"] == 0
        finally:
            _cleanup_paths(res_forb.get("workspace_path"))

        def _git_reset_fail(*_args: Any, **_kwargs: Any) -> str:
            raise PatchError("GIT_RESET_FAILED", "reset failed", retryable=False)

        res_reset = await _run_case(router=r_ok, patch_override=_git_reset_fail)
        try:
            assert (res_reset["terminal_status"], res_reset["terminal_reason"]) == (
                "failed",
                "SECURITY_VIOLATION",
            )
            assert res_reset["retry_count"] == 0
        finally:
            _cleanup_paths(res_reset.get("workspace_path"))

    asyncio.run(_run_all())


@pytest.mark.parametrize(
    ("exc", "expected_reason"),
    [
        (RouterError("provider down"), "LLM_ERROR"),
        (BudgetExceededError("cap exceeded"), "BUDGET_EXCEEDED"),
    ],
)
def test_router_and_budget_errors_route_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    expected_reason: str,
) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    (mcp_factory, fake_call), _ = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)

    def _boom(_msgs: list[dict[str, Any]], ledger: RunCostLedger) -> Any:
        ledger.total_input_tokens += 42
        raise exc

    router, _ = _make_fake_router(diagnose_fn=_boom)

    async def _run() -> None:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
        )
        res = await wf.run_remediation(graph, _base_initial_state(repo_dir, sha, dry_run_dir))
        try:
            assert res["terminal_status"] == "failed"
            assert res["terminal_reason"] == expected_reason
            assert res["cost_ledger"].total_input_tokens == 42
        finally:
            _cleanup_paths(res.get("workspace_path"))

    asyncio.run(_run())


def test_error_delta_multibyte_truncation_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    multibyte_out = "x" + ("🔥" * 2_000)  # 8,001 UTF-8 bytes to split a 3-byte char at 8,192
    multibyte_err = "⚡" * 1_000  # 3,000 UTF-8 bytes
    (mcp_factory, fake_call), _ = _make_fake_mcp_factory(
        sandbox_results=[
            _sample_sandbox_result(
                passed=False, stdout_tail=multibyte_out, stderr_tail=multibyte_err
            ),
            _sample_sandbox_result(
                passed=False, stdout_tail=multibyte_out, stderr_tail=multibyte_err
            ),
            _sample_sandbox_result(
                passed=False, stdout_tail=multibyte_out, stderr_tail=multibyte_err
            ),
        ]
    )
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)
    router, _ = _make_fake_router()

    async def _run() -> None:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
        )
        res = await wf.run_remediation(graph, _base_initial_state(repo_dir, sha, dry_run_dir))
        try:
            assert res["terminal_reason"] == "MAX_RETRIES_EXCEEDED"
            delta_bytes = res["error_delta"].encode("utf-8")
            assert len(delta_bytes) < 8_192
            assert delta_bytes.decode("utf-8") == res["error_delta"]
        finally:
            _cleanup_paths(res.get("workspace_path"))

    asyncio.run(_run())


def test_cancelling_edits_empty_diff_exhausts_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    (mcp_factory, fake_call), _ = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)
    cancelling = PatchProposal(
        edits=[
            SearchReplaceEdit(
                file_path="src/calc.py",
                search_block="return a - b",
                replace_block="return a + b",
                rationale="Temporarily switch minus to plus in edit one.",
            ),
            SearchReplaceEdit(
                file_path="src/calc.py",
                search_block="return a + b",
                replace_block="return a - b",
                rationale="Revert plus back to minus in edit two.",
            ),
        ],
        fix_summary="Two edits that cancel each other out to an empty diff.",
        risk_notes="Should fail as retryable NO_OP_EDIT.",
        attempt_number=1,
    )
    router, _ = _make_fake_router(patch_fn=lambda _m, _l: cancelling)

    async def _run() -> None:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
        )
        res = await wf.run_remediation(graph, _base_initial_state(repo_dir, sha, dry_run_dir))
        try:
            assert res["terminal_status"] == "failed"
            assert res["terminal_reason"] == "MAX_RETRIES_EXCEEDED"
            assert res["retry_count"] == 2
            assert res["unified_diff"] == ""
            assert "NO_OP_EDIT" in res["error_delta"]
        finally:
            _cleanup_paths(res.get("workspace_path"))

    asyncio.run(_run())


def test_mcp_tool_call_error_security_vs_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    router, _ = _make_fake_router()

    @asynccontextmanager
    async def _fake_session(env: Any = None) -> AsyncIterator[Any]:
        del env
        yield object()

    async def _run_case(msg: str, expected_reason: str, expected_retries: int) -> None:
        async def _fake_call(_session: Any, name: str, _args: dict[str, Any] | None = None) -> Any:
            if name == "retrieve_code_context":
                return []
            raise MCPToolCallError(name, msg)

        monkeypatch.setattr(wf, "call_mcp_tool", _fake_call)
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=_fake_session,
            dry_run_output_dir=dry_run_dir,
        )
        res = await wf.run_remediation(graph, _base_initial_state(repo_dir, sha, dry_run_dir))
        try:
            assert res["terminal_status"] == "failed"
            assert res["terminal_reason"] == expected_reason
            assert res["retry_count"] == expected_retries
        finally:
            _cleanup_paths(res.get("workspace_path"))

    asyncio.run(_run_case("clean_snapshot_path must not be a symlink", "SECURITY_VIOLATION", 0))
    asyncio.run(_run_case("pytest target must be under tests/public/", "SECURITY_VIOLATION", 0))
    asyncio.run(_run_case("clean_snapshot_path must be strictly disjoint", "SECURITY_VIOLATION", 0))
    asyncio.run(_run_case("docker daemon temporarily busy", "MAX_RETRIES_EXCEEDED", 2))


def test_workflow_real_stdio_mcp_and_docker_sandbox(tmp_path: Path) -> None:
    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    proposals = [
        _sample_proposal(attempt_number=1, replace_block="return a * b"),
        _sample_proposal(attempt_number=2, replace_block="return a + b"),
    ]
    idx = 0

    def _patch_fn(_msgs: list[dict[str, Any]], _ledger: RunCostLedger) -> PatchProposal:
        nonlocal idx
        prop = proposals[min(idx, len(proposals) - 1)]
        idx += 1
        return prop

    router, _ = _make_fake_router(patch_fn=_patch_fn)

    async def _run() -> None:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            dry_run_output_dir=dry_run_dir,
        )
        init = _base_initial_state(repo_dir, sha, dry_run_dir, raw_ci_log="")
        tid = init["thread_id"]
        paused = await wf.run_remediation(graph, init)
        try:
            assert "__interrupt__" in paused
            assert paused["retry_count"] == 1
            assert paused["sandbox_result"].passed is True
            assert paused["sandbox_result"].suite_type == "public"

            done = await wf.resume_remediation(
                graph,
                HITLApprovalDecision(
                    thread_id=tid,
                    decision="approve",
                    reviewer_id="e2e-reviewer",
                    comment="verified via real stdio MCP + Docker",
                    decided_at=datetime.now(UTC),
                ),
            )
            assert done["terminal_status"] == "completed"
            assert done["terminal_reason"] == "DRY_RUN_PR_WRITTEN"
            assert "return a + b" in (dry_run_dir / tid[:8] / "patch.diff").read_text(
                encoding="utf-8"
            )
        finally:
            _cleanup_paths(paused.get("workspace_path"))

    asyncio.run(_run())


@pytest.mark.postgres
def test_postgres_crash_resume_rebuilds_wiped_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.graph import workflow as wf

    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        pytest.skip("DATABASE_URL is not set")

    ensure_runtime_env()
    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    (mcp_factory, fake_call), mcp_calls = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)
    router, router_calls = _make_fake_router()
    tid = _sample_thread_id()

    async def _run() -> None:
        pool = create_pool(db_url)
        await pool.open(wait=True, timeout=5.0)
        rebuilt_ws: str | None = None
        try:
            await migrate(pool)
            checkpointer = AsyncPostgresSaver(pool, serde=build_checkpointer_serde())
            await checkpointer.setup()

            graph = wf.build_workflow(
                router=router,
                checkpointer=checkpointer,
                mcp_session_factory=mcp_factory,
                dry_run_output_dir=dry_run_dir,
            )
            paused = await wf.run_remediation(
                graph, _base_initial_state(repo_dir, sha, dry_run_dir, thread_id=tid)
            )
            assert "__interrupt__" in paused
            assert [c[0] for c in router_calls] == ["diagnose", "generate_patch"]
            assert [c[0] for c in mcp_calls] == ["retrieve_code_context", "run_sandbox_tests"]

            ws_old = paused["workspace_path"]
            snap_old = paused["clean_snapshot_path"]
            _cleanup_paths(ws_old, snap_old)
            assert not Path(ws_old).exists()
            assert not Path(snap_old).exists()

            # Build a fresh graph instance against the same Postgres saver to simulate restart.
            graph_after_restart = wf.build_workflow(
                router=router,
                checkpointer=checkpointer,
                mcp_session_factory=mcp_factory,
                dry_run_output_dir=dry_run_dir,
            )
            done = await wf.resume_remediation(
                graph_after_restart,
                HITLApprovalDecision(
                    thread_id=tid,
                    decision="approve",
                    reviewer_id="pg-reviewer",
                    comment="resumed after wipe",
                    decided_at=datetime.now(UTC),
                ),
            )
            rebuilt_ws = done.get("workspace_path")
            assert done["terminal_status"] == "completed"
            assert done["terminal_reason"] == "DRY_RUN_PR_WRITTEN"
            assert rebuilt_ws and rebuilt_ws != ws_old
            assert Path(rebuilt_ws).is_dir()
            assert "return a + b" in (Path(rebuilt_ws) / "src" / "calc.py").read_text(
                encoding="utf-8"
            )
            assert Path(done["clean_snapshot_path"]).is_dir()
            # Upstream nodes must NOT have re-run on resume.
            assert [c[0] for c in router_calls] == ["diagnose", "generate_patch"]
            assert [c[0] for c in mcp_calls] == ["retrieve_code_context", "run_sandbox_tests"]
            assert (dry_run_dir / tid[:8] / "patch.diff").is_file()
            assert (dry_run_dir / tid[:8] / "branch.txt").is_file()
            assert (dry_run_dir / tid[:8] / "pr_body.md").is_file()
            assert (dry_run_dir / tid[:8] / "metadata.json").is_file()
        finally:
            _cleanup_paths(rebuilt_ws)
            async with pool.connection() as conn:
                async with conn.cursor() as cur:
                    for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                        await cur.execute(f"DELETE FROM {tbl} WHERE thread_id = %s", (tid,))
            await pool.close()

    asyncio.run(_run())


def test_track_rebuilt_workspaces_cleans_up_on_exception_and_across_threads(
    tmp_path: Path,
) -> None:
    import threading

    from zenci.graph import workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    missing_state = {
        "repo_source_dir": str(repo_dir),
        "commit_sha": sha,
        "workspace_path": str(tmp_path / "gone" / "workspace"),
        "clean_snapshot_path": str(tmp_path / "gone" / "snapshot"),
    }

    rebuilt_parents: list[Path] = []
    with pytest.raises(RuntimeError, match="boom"):
        with wf.track_rebuilt_workspaces():
            ws1, _snap1 = wf.ensure_workspace(missing_state)
            rebuilt_parents.append(Path(ws1).parent)
            assert rebuilt_parents[-1].is_dir()

            # Simulate LangGraph running a sync node in a worker thread with copied ContextVar.
            def _worker() -> None:
                ws2, _snap2 = wf.ensure_workspace(missing_state)
                rebuilt_parents.append(Path(ws2).parent)

            import contextvars

            ctx = contextvars.copy_context()
            t = threading.Thread(target=ctx.run, args=(_worker,))
            t.start()
            t.join()
            assert len(rebuilt_parents) == 2
            assert all(p.is_dir() for p in rebuilt_parents)
            raise RuntimeError("boom")

    assert all(not p.exists() for p in rebuilt_parents)

    # Normal exit also cleans up rebuilt workspace dirs.
    with wf.track_rebuilt_workspaces():
        ws3, _snap3 = wf.ensure_workspace(missing_state)
        parent3 = Path(ws3).parent
        assert parent3.is_dir()
    assert not parent3.exists()


def test_workflow_observability_8_nodes_mcp_spans_generations_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types
    from contextlib import contextmanager

    from zenci.config import Settings
    from zenci.graph import workflow as wf
    from zenci.graph.state import ZenCIState
    from zenci.observability import Observability

    assert "observability" not in ZenCIState.__annotations__

    client_events: list[tuple[str, dict[str, Any]]] = []
    propagated: list[dict[str, Any]] = []

    class _SpyObs:
        def __init__(self, name: str) -> None:
            self.name = name

        def update(self, **kwargs: Any) -> None:
            client_events.append((f"update:{self.name}", kwargs))

        @contextmanager
        def start_as_current_observation(self, **kwargs: Any) -> Any:
            client_events.append(("child_start", kwargs))
            yield _SpyObs(kwargs["name"])

    class _SpyClient:
        @contextmanager
        def start_as_current_observation(self, **kwargs: Any) -> Any:
            client_events.append(("root_start", kwargs))
            yield _SpyObs(kwargs["name"])

        def get_trace_url(self, *, trace_id: str | None = None) -> str | None:
            return f"https://langfuse.example/trace/{trace_id}"

        def flush(self) -> None:
            return None

    @contextmanager
    def _spy_prop(**kwargs: Any) -> Any:
        propagated.append(kwargs)
        yield

    monkeypatch.setitem(
        sys.modules,
        "langfuse",
        types.SimpleNamespace(Langfuse=lambda **_k: _SpyClient(), propagate_attributes=_spy_prop),
    )

    secret = "triage-super-secret-token"
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        langfuse_public_key="pk-lf-1234567890",
        langfuse_secret_key="sk-lf-0987654321",
        triage_primary_api_key=secret,
    )
    obs = Observability.from_settings(settings, capture_snapshots=True)

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    (mcp_factory, fake_call), _ = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)

    def _diag_with_record(_msgs: list[dict[str, Any]], ledger: RunCostLedger) -> DiagnosisResult:
        ledger.call_records.append(
            CallRecord(
                node="diagnose",
                tier="triage",
                model="m-triage",
                base_url="https://llm.example/v1",
                input_tokens=120,
                output_tokens=30,
                actual_cost_usd=0.0,
                estimated_paid_equiv_usd=0.002,
                latency_ms=111,
                rate_limit_wait_ms=50,
                fallback_used=True,
                schema_repaired=False,
            )
        )
        ledger.total_input_tokens += 120
        ledger.total_output_tokens += 30
        ledger.estimated_paid_equiv_usd += 0.002
        ledger.rate_limit_wait_ms += 50
        return _sample_diagnosis()

    def _patch_with_record(_msgs: list[dict[str, Any]], ledger: RunCostLedger) -> PatchProposal:
        ledger.call_records.append(
            CallRecord(
                node="generate_patch",
                tier="patch",
                model="m-patch",
                base_url="https://llm.example/v1",
                input_tokens=200,
                output_tokens=60,
                actual_cost_usd=0.001,
                estimated_paid_equiv_usd=0.005,
                latency_ms=222,
                rate_limit_wait_ms=0,
                fallback_used=False,
                schema_repaired=True,
            )
        )
        ledger.total_input_tokens += 200
        ledger.total_output_tokens += 60
        ledger.actual_cost_usd += 0.001
        ledger.estimated_paid_equiv_usd += 0.005
        return _sample_proposal(1)

    router, _ = _make_fake_router(diagnose_fn=_diag_with_record, patch_fn=_patch_with_record)

    async def _run() -> None:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
            observability=obs,
            split="dev",
        )
        init = _base_initial_state(
            repo_dir,
            sha,
            dry_run_dir,
            raw_ci_log=f'FAILED test key={secret}\n  File "src/calc.py", line 2, in add\n',
        )
        tid = init["thread_id"]
        expected_trace_id = tid.replace("-", "")

        # Separate run + resume calls emit distinct root spans sharing trace_id.
        paused = await wf.run_remediation(graph, init)
        try:
            assert "__interrupt__" in paused
            run_root = next(p for n, p in client_events if n == "root_start")
            assert run_root["name"] == "zenci.remediation"
            assert run_root["trace_context"] == {"trace_id": expected_trace_id}
            assert "raw_ci_log" not in run_root["input"]
            assert run_root["input"]["raw_ci_log_bytes"] > 0
            assert secret not in json.dumps(run_root)

            run_children = [p for n, p in client_events if n == "child_start"]
            run_names = [p["name"] for p in run_children]
            for expected_node in (
                "ingest_run",
                "retrieve_context",
                "mcp.retrieve_code_context",
                "diagnose",
                "llm.diagnose",
                "generate_patch",
                "llm.generate_patch",
                "apply_patch",
                "verify_sandbox",
                "mcp.run_sandbox_tests",
                "await_approval",
            ):
                assert expected_node in run_names

            # Normal HITL interrupt must NOT mark await_approval as ERROR.
            await_updates = [p for n, p in client_events if n == "update:await_approval"]
            assert all(u.get("level") != "ERROR" for u in await_updates)

            # Generations record exact token/cost/rate_limit_wait_ms metadata.
            gens = {p["name"]: p for p in run_children if p.get("as_type") == "generation"}
            assert gens["llm.diagnose"]["usage_details"] == {
                "input": 120,
                "output": 30,
                "total": 150,
            }
            assert gens["llm.diagnose"]["metadata"]["rate_limit_wait_ms"] == 50
            assert gens["llm.diagnose"]["metadata"]["fallback_used"] is True
            assert gens["llm.generate_patch"]["metadata"]["schema_repaired"] is True
            assert gens["llm.generate_patch"]["cost_details"] == {"total": 0.001}

            client_events.clear()
            propagated.clear()
            done = await wf.resume_remediation(
                graph,
                HITLApprovalDecision(
                    thread_id=tid,
                    decision="approve",
                    reviewer_id="alice",
                    decided_at=datetime.now(UTC),
                ),
            )
            assert done["terminal_reason"] == "DRY_RUN_PR_WRITTEN"
            resume_root = next(p for n, p in client_events if n == "root_start")
            assert resume_root["name"] == "zenci.remediation.resume"
            assert resume_root["trace_context"] == {"trace_id": expected_trace_id}
            assert "input" not in resume_root
            resume_children = [p["name"] for n, p in client_events if n == "child_start"]
            assert "await_approval" in resume_children
            assert "open_draft_pr" in resume_children
            assert "outcome:completed|DRY_RUN_PR_WRITTEN" in propagated[-1]["tags"]
            assert "split:dev" in propagated[-1]["tags"]
            assert "fallback_used:true" in propagated[-1]["tags"]
        finally:
            _cleanup_paths(paused.get("workspace_path"))

        # Single outer trace_run snapshot captures all 8 nodes + MCP + generations.
        init2 = _base_initial_state(repo_dir, sha, tmp_path / "dry-run-snap")
        tid2 = init2["thread_id"]
        with obs.trace_run(tid2, input={"thread_id": tid2}) as trace:
            paused2 = await wf.run_remediation(graph, init2)
            try:
                await wf.resume_remediation(
                    graph,
                    HITLApprovalDecision(
                        thread_id=tid2,
                        decision="approve",
                        reviewer_id="alice",
                        decided_at=datetime.now(UTC),
                    ),
                )
            finally:
                _cleanup_paths(paused2.get("workspace_path"))
            snap = trace.export_snapshot()

        assert snap["trace_id"] == tid2.replace("-", "")
        snap_names = [s["name"] for s in snap["spans"]]
        for node_name in (
            "ingest_run",
            "retrieve_context",
            "mcp.retrieve_code_context",
            "diagnose",
            "llm.diagnose",
            "generate_patch",
            "llm.generate_patch",
            "apply_patch",
            "verify_sandbox",
            "mcp.run_sandbox_tests",
            "await_approval",
            "open_draft_pr",
        ):
            assert node_name in snap_names
        assert secret not in json.dumps(snap)

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("failing_node", "exc", "expected_reason"),
    [
        ("diagnose", BudgetExceededError("cap exceeded"), "BUDGET_EXCEEDED"),
        ("diagnose", RouterError("schema failed"), "LLM_ERROR"),
        ("generate_patch", BudgetExceededError("cap exceeded"), "BUDGET_EXCEEDED"),
        ("generate_patch", RouterError("schema failed"), "LLM_ERROR"),
    ],
)
def test_workflow_logs_partial_call_record_generation_on_router_and_budget_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_node: str,
    exc: Exception,
    expected_reason: str,
) -> None:
    from zenci.config import Settings
    from zenci.graph import workflow as wf
    from zenci.observability import Observability

    obs = Observability.from_settings(
        Settings(_env_file=None),  # type: ignore[call-arg]
        capture_snapshots=True,
    )
    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    (mcp_factory, fake_call), _ = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)

    def _partial_boom(_msgs: list[dict[str, Any]], ledger: RunCostLedger) -> Any:
        # Simulate HTTP-200 invalid-JSON call recorded before BudgetExceededError/RouterError.
        ledger.call_records.append(
            CallRecord(
                node=failing_node,  # type: ignore[arg-type]
                tier="triage" if failing_node == "diagnose" else "patch",
                model="m-partial",
                base_url="https://llm.example/v1",
                input_tokens=77,
                output_tokens=19,
                actual_cost_usd=0.0,
                estimated_paid_equiv_usd=0.0015,
                latency_ms=88,
                rate_limit_wait_ms=25,
                fallback_used=False,
                schema_repaired=False,
            )
        )
        ledger.total_input_tokens += 77
        ledger.total_output_tokens += 19
        ledger.estimated_paid_equiv_usd += 0.0015
        ledger.rate_limit_wait_ms += 25
        raise exc

    if failing_node == "diagnose":
        router, _ = _make_fake_router(diagnose_fn=_partial_boom)
    else:
        router, _ = _make_fake_router(patch_fn=_partial_boom)

    async def _run() -> None:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
            observability=obs,
            split="dev",
        )
        init = _base_initial_state(repo_dir, sha, dry_run_dir)
        with obs.trace_run(init["thread_id"]) as trace:
            res = await wf.run_remediation(graph, init)
            snap = trace.export_snapshot()
        try:
            assert res["terminal_status"] == "failed"
            assert res["terminal_reason"] == expected_reason
            assert res["cost_ledger"].total_input_tokens == 77
            assert res["cost_ledger"].total_output_tokens == 19

            gen = next(s for s in snap["spans"] if s["name"] == f"llm.{failing_node}")
            assert gen["as_type"] == "generation"
            assert gen["model"] == "m-partial"
            assert gen["usage_details"] == {"input": 77, "output": 19, "total": 96}
            assert gen["metadata"]["rate_limit_wait_ms"] == 25
            assert gen["metadata"]["estimated_paid_equiv_usd"] == 0.0015
            assert gen["metadata"]["terminal_reason"] == expected_reason

            node_span = next(s for s in snap["spans"] if s["name"] == failing_node)
            assert node_span["error"] == expected_reason
            assert f"outcome:failed|{expected_reason}" in snap["tags"]
        finally:
            _cleanup_paths(res.get("workspace_path"))

    asyncio.run(_run())


def test_workflow_observability_isolation_reject_abstain_and_mcp_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.config import Settings
    from zenci.graph import workflow as wf
    from zenci.observability import Observability

    secret = "sk-lf-mcp-secret-12345"
    obs = Observability.from_settings(
        Settings(_env_file=None, langfuse_secret_key=secret),  # type: ignore[call-arg]
        capture_snapshots=True,
    )
    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"
    (mcp_factory, fake_call), _ = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", fake_call)
    router, _ = _make_fake_router()

    async def _run() -> None:
        # 1. Cross-thread isolation: graph with observability=None never leaks into tid_a's trace.
        untraced_graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
            observability=None,
        )
        tid_a = _sample_thread_id()
        init_b = _base_initial_state(repo_dir, sha, dry_run_dir)
        with obs.trace_run(tid_a) as trace_a:
            paused_b = await wf.run_remediation(untraced_graph, init_b)
            snap_a = trace_a.export_snapshot()
        _cleanup_paths(paused_b.get("workspace_path"))
        assert snap_a["spans"] == []

        # 2. Resume reject sets REJECTED_BY_HUMAN and omits open_draft_pr span.
        traced_graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
            observability=obs,
            split="dev",
        )
        init_r = _base_initial_state(repo_dir, sha, dry_run_dir)
        paused_r = await wf.run_remediation(traced_graph, init_r)
        try:
            with obs.trace_run(init_r["thread_id"], resume=True) as trace_r:
                done_r = await wf.resume_remediation(
                    traced_graph,
                    HITLApprovalDecision(
                        thread_id=init_r["thread_id"],
                        decision="reject",
                        reviewer_id="bob",
                        decided_at=datetime.now(UTC),
                    ),
                )
                snap_r = trace_r.export_snapshot()
            assert done_r["terminal_reason"] == "REJECTED_BY_HUMAN"
            assert "outcome:completed|REJECTED_BY_HUMAN" in snap_r["tags"]
            assert "open_draft_pr" not in [s["name"] for s in snap_r["spans"]]
        finally:
            _cleanup_paths(paused_r.get("workspace_path"))

        # 3. Abstention sets outcome:abstained|ABSTAINED.
        abstain_router, _ = _make_fake_router(
            diagnose_fn=lambda _m, _l: _sample_diagnosis(
                should_abstain=True, abstain_reason="ambiguous", confidence=0.4
            )
        )
        abstain_graph = wf.build_workflow(
            router=abstain_router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
            observability=obs,
        )
        init_abs = _base_initial_state(repo_dir, sha, dry_run_dir)
        with obs.trace_run(init_abs["thread_id"]) as trace_abs:
            res_abs = await wf.run_remediation(abstain_graph, init_abs)
            snap_abs = trace_abs.export_snapshot()
        _cleanup_paths(res_abs.get("workspace_path"))
        assert "outcome:abstained|ABSTAINED" in snap_abs["tags"]

        # 4. MCPToolCallError marks mcp.run_sandbox_tests child span as redacted ERROR.
        async def _boom_mcp(_session: Any, name: str, _args: dict[str, Any] | None = None) -> Any:
            if name == "retrieve_code_context":
                return []
            raise MCPToolCallError(name, f"disallowed symlink leak={secret}")

        monkeypatch.setattr(wf, "call_mcp_tool", _boom_mcp)
        err_graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
            observability=obs,
        )
        init_err = _base_initial_state(repo_dir, sha, dry_run_dir)
        with obs.trace_run(init_err["thread_id"]) as trace_err:
            res_err = await wf.run_remediation(err_graph, init_err)
            snap_err = trace_err.export_snapshot()
        _cleanup_paths(res_err.get("workspace_path"))
        mcp_span = next(s for s in snap_err["spans"] if s["name"] == "mcp.run_sandbox_tests")
        assert mcp_span["error"] is not None
        assert secret not in mcp_span["error"]
        assert "[REDACTED]" in mcp_span["error"]
        assert "workspace_path" not in (mcp_span["input"] or {})
        assert "clean_snapshot_path" not in (mcp_span["input"] or {})

    asyncio.run(_run())


def test_ensure_workspace_rebuilder_without_repo_source_dir_and_cleanup(tmp_path: Path) -> None:
    import zenci.graph.workflow as wf

    repo_dir, sha = _make_plain_repo(tmp_path / "source_repo")
    rebuilt_dirs: list[Path] = []

    def _rebuilder(state: dict[str, Any]) -> tuple[Path, Path]:
        assert state["commit_sha"] == sha
        outer = Path(os.path.join(str(tmp_path), f"zenci-rebuilt-{uuid.uuid4().hex[:8]}"))
        ws = outer / "workspace"
        outer.mkdir(parents=True, exist_ok=True)
        shutil.copytree(repo_dir, ws)
        env = os.environ.copy()
        env.update(
            {
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_AUTHOR_DATE": _PINNED_DATE,
                "GIT_COMMITTER_DATE": _PINNED_DATE,
            }
        )
        subprocess.run(["git", "init", "-b", "main"], cwd=ws, env=env, check=True)
        subprocess.run(["git", "add", "-A"], cwd=ws, env=env, check=True)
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
            cwd=ws,
            env=env,
            check=True,
            capture_output=True,
        )
        rebuilt_dirs.append(outer)
        return outer, ws

    state = {
        "commit_sha": sha,
        "workspace_path": str(tmp_path / "deleted-ws"),
        "clean_snapshot_path": str(tmp_path / "deleted-snap"),
        # Deliberately omit repo_source_dir to verify live-mode rebuilder runs first.
        "unified_diff": (
            "diff --git a/src/calc.py b/src/calc.py\n"
            "--- a/src/calc.py\n"
            "+++ b/src/calc.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def add(a: int, b: int) -> int:\n"
            "-    return a - b\n"
            "+    return a + b\n"
        ),
    }

    with wf.track_rebuilt_workspaces():
        ws_path, snap_path = wf.ensure_workspace(
            state, apply_diff=True, workspace_rebuilder=_rebuilder
        )
        assert Path(ws_path).is_dir()
        assert Path(snap_path).is_dir()
        assert "return a + b" in (Path(ws_path) / "src" / "calc.py").read_text(encoding="utf-8")
        assert (rebuilt_dirs[0].stat().st_mode & 0o777) == 0o700

    assert not rebuilt_dirs[0].exists()

    # Failure after rebuilder returns must clean up outer_tmp immediately.
    bad_state = {**state, "unified_diff": "not a valid patch\n"}
    with pytest.raises(RuntimeError):
        wf.ensure_workspace(bad_state, apply_diff=True, workspace_rebuilder=_rebuilder)
    assert not rebuilt_dirs[1].exists()


def test_open_draft_pr_live_mode_and_dry_run_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zenci.graph.workflow as wf
    from zenci.github_client import DraftPRResult

    repo_dir, sha = _make_plain_repo(tmp_path / "repo")
    dry_run_dir = tmp_path / "dry-run"

    router, _ = _make_fake_router()
    (mcp_factory, _fake_mcp_call), _ = _make_fake_mcp_factory()
    monkeypatch.setattr(wf, "call_mcp_tool", _fake_mcp_call)

    # 1. Dry-run default preserved when github_client=None.
    async def _run_dry() -> dict[str, Any]:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
        )
        init = _base_initial_state(repo_dir, sha, dry_run_dir)
        paused = await wf.run_remediation(graph, init)
        try:
            assert paused.get("__interrupt__")
            return await wf.resume_remediation(
                graph,
                HITLApprovalDecision(
                    thread_id=init["thread_id"],
                    decision="approve",
                    reviewer_id="alice",
                    decided_at=datetime.now(UTC),
                ),
            )
        finally:
            _cleanup_paths(paused.get("workspace_path"))

    dry_done = asyncio.run(_run_dry())
    assert dry_done["terminal_status"] == "completed"
    assert dry_done["terminal_reason"] == "DRY_RUN_PR_WRITTEN"
    assert dry_done.get("draft_pr_number") is None

    # 2. Live mode calls github_client and returns APPROVED_PR_OPENED + draft_pr_number.
    pr_calls: list[dict[str, Any]] = []

    class _FakeGitHubClient:
        async def get_default_branch(self, repo_full_name: str) -> str:
            assert repo_full_name == "acme/demo"
            return "main"

        async def open_or_reuse_draft_pr(
            self,
            repo_full_name: str,
            workspace_path: Path,
            branch_name: str,
            base_branch: str,
            title: str,
            body: str,
            allowlisted_paths: list[str],
            unified_diff: str,
        ) -> DraftPRResult:
            pr_calls.append(
                {
                    "repo_full_name": repo_full_name,
                    "workspace_path": workspace_path,
                    "branch_name": branch_name,
                    "base_branch": base_branch,
                    "title": title,
                    "body": body,
                    "allowlisted_paths": allowlisted_paths,
                    "unified_diff": unified_diff,
                }
            )
            return DraftPRResult(
                branch_name=branch_name,
                pr_url="https://github.com/acme/widget/pull/42",
                pr_number=42,
                reused=False,
                branch_reused=False,
            )

    async def _run_live() -> dict[str, Any]:
        graph = wf.build_workflow(
            router=router,
            checkpointer=InMemorySaver(serde=build_checkpointer_serde()),
            mcp_session_factory=mcp_factory,
            dry_run_output_dir=dry_run_dir,
            github_client=_FakeGitHubClient(),
        )
        init = _base_initial_state(repo_dir, sha, dry_run_dir)
        paused = await wf.run_remediation(graph, init)
        try:
            assert paused.get("__interrupt__")
            return await wf.resume_remediation(
                graph,
                HITLApprovalDecision(
                    thread_id=init["thread_id"],
                    decision="approve",
                    reviewer_id="alice",
                    decided_at=datetime.now(UTC),
                ),
            )
        finally:
            _cleanup_paths(paused.get("workspace_path"))

    live_done = asyncio.run(_run_live())
    assert live_done["terminal_status"] == "completed"
    assert live_done["terminal_reason"] == "APPROVED_PR_OPENED"
    assert live_done["draft_pr_url"] == "https://github.com/acme/widget/pull/42"
    assert live_done["draft_pr_number"] == 42
    assert len(pr_calls) == 1
    assert pr_calls[0]["base_branch"] == "main"
    assert pr_calls[0]["branch_name"].startswith("zenci/")
