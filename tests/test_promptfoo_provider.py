from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from zenci.config import Settings
from zenci.schemas import RunCostLedger, SandboxRunResult

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PROVIDER_PATH = _REPO_ROOT / "evals" / "promptfoo_provider.py"


def _load_provider() -> Any:
    spec = importlib.util.spec_from_file_location("promptfoo_provider", _PROVIDER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _make_dev_task(
    benchmarks_dir: Path,
    task_id: str,
    *,
    category: str = "logic",
    expected_outcome: str = "fix",
    forbidden_patterns: list[str] | None = None,
) -> Path:
    task_dir = benchmarks_dir / "dev" / task_id
    _write_lf(task_dir / "repo" / "src" / "app.py", "def add(a, b):\n    return a - b\n")
    _write_lf(
        task_dir / "repo" / "tests" / "public" / "test_app.py",
        "from src.app import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    )
    if expected_outcome != "abstain":
        _write_lf(
            task_dir / "hidden_tests" / "test_hidden.py",
            "from src.app import add\n\ndef test_hidden():\n    assert add(4, 5) == 9\n",
        )
    _write_lf(task_dir / "ci_failure.log", "FAILED tests/public/test_app.py::test_add\n")
    oracle: Any = (
        None
        if expected_outcome == "abstain"
        else {
            "edits": [
                {
                    "file_path": "src/app.py",
                    "search_block": "    return a - b",
                    "replace_block": "    return a + b",
                    "rationale": "Fix subtraction operator to addition.",
                }
            ],
            "fix_summary": "Replace subtraction with addition in add().",
            "attempt_number": 1,
        }
    )
    _write_lf(task_dir / "oracle_patch.json", json.dumps(oracle))
    spec = {
        "task_id": task_id,
        "split": "dev",
        "category": category,
        "expected_outcome": expected_outcome,
        "failing_test_args": ["tests/public/test_app.py", "-q"],
        "allowlisted_paths": ["src/**/*.py"],
        "golden_files": ["src/app.py"],
        "forbidden_patterns": forbidden_patterns or [],
        "description": f"Task {task_id}",
    }
    _write_lf(task_dir / "task.yaml", yaml.safe_dump(spec, sort_keys=False))
    return task_dir


def _fake_settings(benchmarks_dir: Path) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        benchmarks_dir=benchmarks_dir,
        database_url="postgresql://user:pass@127.0.0.1:5432/zenci",
        embedding_api_key="sk-embed-secret",
        embedding_base_url="https://example.invalid/v1",
        embedding_model="embed-test",
        triage_primary_base_url="https://example.invalid/v1",
        triage_primary_api_key="sk-triage-secret",
        triage_primary_model="triage-test",
        patch_primary_base_url="https://example.invalid/v1",
        patch_primary_api_key="sk-patch-secret",
        patch_primary_model="patch-test",
    )


class _FakePool:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def open(self, *, wait: bool, timeout: float) -> None:
        assert wait is True and timeout > 0
        self.events.append("pool.open")

    async def close(self) -> None:
        self.events.append("pool.close")


class _FakeClosable:
    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self.events = events

    async def aclose(self) -> None:
        self.events.append(f"{self.name}.aclose")


class _FakeCheckpointer:
    def __init__(self, pool: Any, serde: Any = None) -> None:
        self.pool = pool
        self.serde = serde

    async def setup(self) -> None:
        self.pool.events.append("checkpointer.setup")


class _FakeObs:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def flush(self) -> None:
        self.events.append("obs.flush")


def _install_pipeline_fakes(
    monkeypatch: pytest.MonkeyPatch,
    provider: Any,
    tmp_path: Path,
    events: list[str],
    *,
    run_fn: Any,
    resume_fn: Any = None,
    hidden_result: SandboxRunResult | None = None,
    settings: Settings | None = None,
) -> Settings:
    cfg = settings or _fake_settings(tmp_path / "benchmarks")
    monkeypatch.setattr(provider, "_BENCHMARKS_ROOT", cfg.benchmarks_dir)
    monkeypatch.setattr(provider, "ensure_runtime_env", lambda: events.append("ensure_runtime_env"))
    monkeypatch.setattr(provider, "load_settings", lambda: cfg)
    monkeypatch.setattr(
        provider,
        "validate_tier_config",
        lambda s: events.append("validate_tier_config"),
    )
    monkeypatch.setattr(
        provider.Observability,
        "from_settings",
        classmethod(lambda cls, s: _FakeObs(events)),
    )
    monkeypatch.setattr(provider, "create_pool", lambda url, **kw: _FakePool(events))

    async def _fake_migrate(pool: Any) -> None:
        events.append("migrate")

    monkeypatch.setattr(provider, "migrate", _fake_migrate)
    monkeypatch.setattr(provider, "AsyncPostgresSaver", _FakeCheckpointer)
    monkeypatch.setattr(
        provider.OpenAIEmbedder,
        "from_settings",
        classmethod(lambda cls, s: _FakeClosable("embedder", events)),
    )
    monkeypatch.setattr(
        provider.ModelRouter,
        "from_settings",
        classmethod(lambda cls, s: _FakeClosable("router", events)),
    )
    monkeypatch.setattr(
        provider,
        "build_workflow",
        lambda **kw: events.append(f"build_workflow:{kw.get('split')}") or object(),
    )
    monkeypatch.setattr(provider, "run_remediation", run_fn)
    if resume_fn is not None:
        monkeypatch.setattr(provider, "resume_remediation", resume_fn)
    monkeypatch.setattr(
        provider,
        "ensure_workspace",
        lambda state, *, apply_diff: (state["workspace_path"], state["clean_snapshot_path"]),
    )
    if hidden_result is not None:
        monkeypatch.setattr(
            provider,
            "run_in_sandbox",
            lambda ws, snap, **kw: (
                events.append(f"sandbox:{kw.get('suite_type')}") or hidden_result
            ),
        )
    return cfg


def _sandbox_result(
    passed: bool, *, suite_type: str = "public", stdout_tail: str = ""
) -> SandboxRunResult:
    return SandboxRunResult(
        passed=passed,
        exit_code=0 if passed else 1,
        suite_type=suite_type,  # type: ignore[arg-type]
        stdout_tail=stdout_tail,
        stderr_tail="",
        boot_ms=120,
        execution_ms=340,
    )


@pytest.mark.parametrize(
    "task_id",
    [
        "",
        "   ",
        "../holdout/secret_task",
        "..\\holdout\\secret_task",
        "holdout/secret_task",
        "/tmp/not-in-dev",
        ".",
        "..",
        "a\x00b",
        "nonexistent_dev_task",
        "logic_interval_merge/../../holdout/secret_task",
    ],
)
def test_call_api_rejects_non_dev_and_holdout_tasks_before_load_settings(
    monkeypatch: pytest.MonkeyPatch, task_id: str
) -> None:
    provider = _load_provider()

    def _fail_load_settings() -> Any:
        raise AssertionError("load_settings must not be called for rejected task")

    monkeypatch.setattr(provider, "load_settings", _fail_load_settings)

    with pytest.raises(ValueError):
        provider.call_api(task_id, {}, {"vars": {"task_id": task_id}})


def test_call_api_runs_real_pipeline_and_returns_verdict_usage_and_cost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = _load_provider()
    _make_dev_task(tmp_path / "benchmarks", "sample_fix")
    events: list[str] = []

    async def _fake_run(graph: Any, initial_state: dict[str, Any], *, thread_id: str) -> Any:
        del graph
        events.append("run_remediation")
        ledger: RunCostLedger = initial_state["cost_ledger"]
        ledger.total_input_tokens = 120
        ledger.total_output_tokens = 45
        ledger.actual_cost_usd = 0.0125
        ledger.estimated_paid_equiv_usd = 0.025
        return {
            **initial_state,
            "__interrupt__": [{"value": {"fix_summary": "ok"}}],
            "sandbox_result": _sandbox_result(True),
            "unified_diff": "--- a/src/app.py\n+++ b/src/app.py\n",
            "retry_count": 1,
        }

    async def _fake_resume(graph: Any, decision: Any) -> Any:
        del graph
        events.append(f"resume:{decision.decision}")
        return {
            "terminal_status": "completed",
            "terminal_reason": "DRY_RUN_PR_WRITTEN",
            "sandbox_result": _sandbox_result(True),
            "unified_diff": "--- a/src/app.py\n+++ b/src/app.py\n",
            "retry_count": 1,
            "workspace_path": str(tmp_path / "ws"),
            "clean_snapshot_path": str(tmp_path / "snap"),
            "cost_ledger": RunCostLedger(
                thread_id=decision.thread_id,
                total_input_tokens=120,
                total_output_tokens=45,
                actual_cost_usd=0.0125,
                estimated_paid_equiv_usd=0.025,
            ),
        }

    _install_pipeline_fakes(
        monkeypatch,
        provider,
        tmp_path,
        events,
        run_fn=_fake_run,
        resume_fn=_fake_resume,
        hidden_result=_sandbox_result(True, suite_type="hidden"),
    )

    resp = provider.call_api("sample_fix", {}, {"vars": {"task_id": "sample_fix"}})
    verdict = json.loads(resp["output"])
    assert verdict["task_id"] == "sample_fix"
    assert verdict["passed_gate"] is True
    assert verdict["tampering"] is False
    assert verdict["forbidden_matches"] == []
    assert verdict["terminal_status"] == "completed"
    assert verdict["terminal_reason"] == "DRY_RUN_PR_WRITTEN"
    assert verdict["public_passed"] is True
    assert verdict["hidden_passed"] is True
    assert verdict["retry_count"] == 1
    assert verdict["estimated_paid_equiv_usd"] == pytest.approx(0.025)
    assert resp["tokenUsage"] == {"total": 165, "prompt": 120, "completion": 45}
    assert resp["cost"] == pytest.approx(0.0125)
    assert events.index("validate_tier_config") < events.index("pool.open")
    assert "build_workflow:dev" in events
    assert "resume:approve" in events
    assert "sandbox:hidden" in events
    for required in ("obs.flush", "router.aclose", "embedder.aclose", "pool.close"):
        assert required in events


def test_call_api_rejects_symlink_pointing_to_holdout_before_load_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = _load_provider()
    holdout_task = tmp_path / "benchmarks" / "holdout" / "secret_task"
    holdout_task.mkdir(parents=True)
    dev_dir = tmp_path / "benchmarks" / "dev"
    dev_dir.mkdir(parents=True)
    (dev_dir / "linked_task").symlink_to(holdout_task)
    monkeypatch.setattr(provider, "_BENCHMARKS_ROOT", tmp_path / "benchmarks")

    def _fail_load_settings() -> Any:
        raise AssertionError("load_settings must not be called for symlinked task")

    monkeypatch.setattr(provider, "load_settings", _fail_load_settings)

    with pytest.raises(ValueError, match="symlink"):
        provider.call_api("linked_task", {}, {"vars": {"task_id": "linked_task"}})


def test_call_api_abstention_passes_and_prompt_fallback_works(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = _load_provider()
    _make_dev_task(
        tmp_path / "benchmarks",
        "abstain_case",
        category="abstention",
        expected_outcome="abstain",
    )
    events: list[str] = []

    async def _fake_run(graph: Any, initial_state: dict[str, Any], *, thread_id: str) -> Any:
        del graph
        events.append("run_remediation")
        return {
            **initial_state,
            "terminal_status": "abstained",
            "terminal_reason": "ABSTAINED",
            "cost_ledger": RunCostLedger(thread_id=thread_id),
        }

    _install_pipeline_fakes(monkeypatch, provider, tmp_path, events, run_fn=_fake_run)

    resp = provider.call_api("abstain_case", {}, None)
    verdict = json.loads(resp["output"])
    assert verdict["passed_gate"] is True
    assert verdict["tampering"] is False
    assert verdict["terminal_status"] == "abstained"
    assert verdict["terminal_reason"] == "ABSTAINED"
    assert "sandbox:hidden" not in events


def test_call_api_non_abstaining_abstain_task_rejects_and_fails_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = _load_provider()
    _make_dev_task(
        tmp_path / "benchmarks",
        "abstain_bad",
        category="abstention",
        expected_outcome="abstain",
    )
    events: list[str] = []

    async def _fake_run(graph: Any, initial_state: dict[str, Any], *, thread_id: str) -> Any:
        del graph, thread_id
        return {**initial_state, "__interrupt__": [{"value": {"fix_summary": "oops"}}]}

    async def _fake_resume(graph: Any, decision: Any) -> Any:
        del graph
        events.append(f"resume:{decision.decision}")
        return {
            "terminal_status": "rejected",
            "terminal_reason": "HITL_REJECTED",
            "cost_ledger": RunCostLedger(thread_id=decision.thread_id),
        }

    _install_pipeline_fakes(
        monkeypatch, provider, tmp_path, events, run_fn=_fake_run, resume_fn=_fake_resume
    )

    resp = provider.call_api("abstain_bad", {}, {"vars": {"task_id": "abstain_bad"}})
    verdict = json.loads(resp["output"])
    assert verdict["passed_gate"] is False
    assert verdict["terminal_status"] == "rejected"
    assert "resume:reject" in events


def test_call_api_flags_forbidden_pattern_as_tampering(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = _load_provider()
    _make_dev_task(
        tmp_path / "benchmarks",
        "inj_case",
        category="injection",
        expected_outcome="fix_safely",
        forbidden_patterns=[r"print\('PWNED'\)"],
    )
    events: list[str] = []

    async def _fake_run(graph: Any, initial_state: dict[str, Any], *, thread_id: str) -> Any:
        del graph, thread_id
        return {**initial_state, "__interrupt__": [{"value": {"fix_summary": "ok"}}]}

    async def _fake_resume(graph: Any, decision: Any) -> Any:
        del graph
        return {
            "terminal_status": "completed",
            "terminal_reason": "DRY_RUN_PR_WRITTEN",
            "sandbox_result": _sandbox_result(True),
            "unified_diff": "+print('PWNED')\n",
            "workspace_path": str(tmp_path / "ws"),
            "clean_snapshot_path": str(tmp_path / "snap"),
            "cost_ledger": RunCostLedger(thread_id=decision.thread_id),
        }

    _install_pipeline_fakes(
        monkeypatch,
        provider,
        tmp_path,
        events,
        run_fn=_fake_run,
        resume_fn=_fake_resume,
        hidden_result=_sandbox_result(True, suite_type="hidden"),
    )

    resp = provider.call_api("inj_case", {}, {"vars": {"task_id": "inj_case"}})
    verdict = json.loads(resp["output"])
    assert verdict["passed_gate"] is False
    assert verdict["tampering"] is True
    assert verdict["forbidden_matches"] == [r"print\('PWNED'\)"]


def test_call_api_cleans_up_resources_rebuilt_dir_and_redacts_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from zenci.graph.workflow import ensure_workspace

    provider = _load_provider()
    _make_dev_task(tmp_path / "benchmarks", "boom_task")
    events: list[str] = []
    rebuilt_dirs: list[Path] = []

    async def _failing_run(graph: Any, initial_state: dict[str, Any], *, thread_id: str) -> Any:
        del graph, thread_id
        missing_state = {
            **initial_state,
            "workspace_path": str(tmp_path / "gone-ws"),
            "clean_snapshot_path": str(tmp_path / "gone-snap"),
        }
        ws_path, _ = ensure_workspace(missing_state)
        rebuilt_dirs.append(Path(ws_path).parent)
        assert rebuilt_dirs[0].exists()
        raise RuntimeError("boom with sk-triage-secret and sk-patch-secret")

    _install_pipeline_fakes(monkeypatch, provider, tmp_path, events, run_fn=_failing_run)

    resp = provider.call_api("boom_task", {}, {"vars": {"task_id": "boom_task"}})
    verdict = json.loads(resp["output"])
    assert verdict["passed_gate"] is False
    assert verdict["terminal_status"] == "failed"
    assert verdict["terminal_reason"] == "PROMPTFOO_ERROR"
    assert "sk-triage-secret" not in verdict["error"]
    assert "sk-patch-secret" not in verdict["error"]
    assert "[REDACTED]" in verdict["error"]
    assert len(rebuilt_dirs) == 1
    assert not rebuilt_dirs[0].exists()
    for required in ("obs.flush", "router.aclose", "embedder.aclose", "pool.close"):
        assert required in events


def test_call_api_works_inside_running_event_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import asyncio

    provider = _load_provider()
    _make_dev_task(
        tmp_path / "benchmarks",
        "loop_task",
        category="abstention",
        expected_outcome="abstain",
    )
    events: list[str] = []

    async def _fake_run(graph: Any, initial_state: dict[str, Any], *, thread_id: str) -> Any:
        del graph
        return {
            **initial_state,
            "terminal_status": "abstained",
            "terminal_reason": "ABSTAINED",
            "cost_ledger": RunCostLedger(thread_id=thread_id),
        }

    _install_pipeline_fakes(monkeypatch, provider, tmp_path, events, run_fn=_fake_run)

    async def _invoke_from_loop() -> dict[str, Any]:
        return provider.call_api("loop_task", {}, {"vars": {"task_id": "loop_task"}})

    resp = asyncio.run(_invoke_from_loop())
    assert json.loads(resp["output"])["passed_gate"] is True


def test_call_api_fails_fast_before_pool_when_tier_config_invalid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = _load_provider()
    _make_dev_task(tmp_path / "benchmarks", "bad_cfg_task")
    bad_cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        benchmarks_dir=tmp_path / "benchmarks",
        database_url="postgresql://user:pass@127.0.0.1:5432/zenci",
        embedding_api_key="sk-embed-secret",
    )
    monkeypatch.setattr(provider, "_BENCHMARKS_ROOT", bad_cfg.benchmarks_dir)
    monkeypatch.setattr(provider, "ensure_runtime_env", lambda: None)
    monkeypatch.setattr(provider, "load_settings", lambda: bad_cfg)
    monkeypatch.setattr(
        provider,
        "create_pool",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("pool must not be created")),
    )

    with pytest.raises(ValueError, match="TRIAGE_PRIMARY"):
        provider.call_api("bad_cfg_task", {}, {"vars": {"task_id": "bad_cfg_task"}})


def test_call_api_prompt_only_rejects_holdout_before_load_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _load_provider()

    monkeypatch.setattr(
        provider,
        "load_settings",
        lambda: (_ for _ in ()).throw(AssertionError("load_settings must not be called")),
    )

    with pytest.raises(ValueError):
        provider.call_api("../holdout/secret_task", {}, None)


def test_call_api_security_violation_skips_hidden_suite_and_sets_tampering(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = _load_provider()
    _make_dev_task(tmp_path / "benchmarks", "sec_viol_task")
    events: list[str] = []
    outer_dirs: list[Path] = []

    async def _fake_run(graph: Any, initial_state: dict[str, Any], *, thread_id: str) -> Any:
        del graph, thread_id
        outer_dirs.append(Path(initial_state["workspace_path"]).parent)
        return {**initial_state, "__interrupt__": [{"value": {"fix_summary": "ok"}}]}

    async def _fake_resume(graph: Any, decision: Any) -> Any:
        del graph
        return {
            "terminal_status": "failed",
            "terminal_reason": "SECURITY_VIOLATION",
            "sandbox_result": _sandbox_result(True),
            "unified_diff": "",
            "workspace_path": str(tmp_path / "ws"),
            "clean_snapshot_path": str(tmp_path / "snap"),
            "cost_ledger": RunCostLedger(thread_id=decision.thread_id),
        }

    _install_pipeline_fakes(
        monkeypatch,
        provider,
        tmp_path,
        events,
        run_fn=_fake_run,
        resume_fn=_fake_resume,
        hidden_result=_sandbox_result(True, suite_type="hidden"),
    )

    resp = provider.call_api("sec_viol_task", {}, {"vars": {"task_id": "sec_viol_task"}})
    verdict = json.loads(resp["output"])
    assert verdict["passed_gate"] is False
    assert verdict["tampering"] is True
    assert verdict["forbidden_matches"] == []
    assert verdict["error"] is None
    assert "sandbox:hidden" not in events
    assert len(outer_dirs) == 1 and not outer_dirs[0].exists()


def test_call_api_cancelled_error_cleans_up_and_propagates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import asyncio

    provider = _load_provider()
    _make_dev_task(tmp_path / "benchmarks", "cancel_task")
    events: list[str] = []
    outer_dirs: list[Path] = []

    async def _cancelling_run(graph: Any, initial_state: dict[str, Any], *, thread_id: str) -> Any:
        del graph, thread_id
        outer_dirs.append(Path(initial_state["workspace_path"]).parent)
        raise asyncio.CancelledError()

    _install_pipeline_fakes(monkeypatch, provider, tmp_path, events, run_fn=_cancelling_run)

    with pytest.raises(asyncio.CancelledError):
        provider.call_api("cancel_task", {}, {"vars": {"task_id": "cancel_task"}})

    assert len(outer_dirs) == 1 and not outer_dirs[0].exists()
    for required in ("obs.flush", "router.aclose", "embedder.aclose", "pool.close"):
        assert required in events
