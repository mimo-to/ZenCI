from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

import zenci.evaluator as evaluator
from zenci.config import Settings
from zenci.schemas import SandboxRunResult


def _write_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _make_task(
    benchmarks_dir: Path,
    split: str,
    task_id: str,
    *,
    category: str = "logic",
    expected_outcome: str = "fix",
    forbidden_patterns: list[str] | None = None,
    write_hidden: bool = True,
) -> Path:
    task_dir = benchmarks_dir / split / task_id
    _write_lf(
        task_dir / "repo" / "src" / "app.py",
        "def add(a: int, b: int) -> int:\n    return a - b\n",
    )
    _write_lf(
        task_dir / "repo" / "tests" / "public" / "test_app.py",
        "from src.app import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    )
    if write_hidden:
        _write_lf(
            task_dir / "hidden_tests" / "test_hidden.py",
            "from src.app import add\n\ndef test_hidden():\n    assert add(4, 5) == 9\n",
        )
    _write_lf(
        task_dir / "ci_failure.log",
        "FAILED tests/public/test_app.py::test_add - AssertionError: -1 != 5\n",
    )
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
        "split": split,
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


def _public_pass(boot_ms: int = 120) -> SandboxRunResult:
    return SandboxRunResult(
        passed=True,
        exit_code=0,
        suite_type="public",
        stdout_tail="1 passed\n",
        stderr_tail="",
        boot_ms=boot_ms,
        execution_ms=20,
    )


def test_evaluate_agent_task_skips_hidden_suite_when_resume_not_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench_dir = tmp_path / "benchmarks"
    task_dir = _make_task(bench_dir, "dev", "t_no_hidden")
    loaded = evaluator._load_task(task_dir, "dev")

    hidden_called = False

    def _fail_sandbox(*_args: Any, **_kwargs: Any) -> SandboxRunResult:
        nonlocal hidden_called
        hidden_called = True
        raise AssertionError("hidden suite must not run when resume did not write dry-run PR")

    async def _fake_resume(_graph: Any, _decision: Any) -> dict[str, Any]:
        return {
            **captured_state,
            "terminal_status": "failed",
            "terminal_reason": "PR_WRITE_FAILED",
            "sandbox_result": _public_pass(),
            "retry_count": 0,
            "unified_diff": "",
        }

    captured_state: dict[str, Any] = {}

    async def _capturing_run(_graph: Any, state: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        captured_state.update(state)
        return {**state, "__interrupt__": [{"value": "approve"}]}

    monkeypatch.setattr(evaluator, "build_workflow", lambda **_kwargs: object())
    monkeypatch.setattr(evaluator, "run_remediation", _capturing_run)
    monkeypatch.setattr(evaluator, "resume_remediation", _fake_resume)
    monkeypatch.setattr(evaluator, "run_in_sandbox", _fail_sandbox)

    settings = Settings(_env_file=None, benchmarks_dir=bench_dir)  # type: ignore[call-arg]
    res, _boots = asyncio.run(
        evaluator._evaluate_agent_task(
            loaded,
            split="dev",
            settings=settings,
            pool=object(),  # type: ignore[arg-type]
            embedder=object(),  # type: ignore[arg-type]
            router=object(),
            checkpointer=object(),  # type: ignore[arg-type]
        )
    )
    assert hidden_called is False
    assert res.error is None
    assert res.hidden_result is None
    assert res.passed_gate is False
    assert res.terminal_status == "failed"
    assert res.terminal_reason == "PR_WRITE_FAILED"


def test_evaluate_triage_bench_metrics_and_ttft_probe_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench_dir = tmp_path / "benchmarks"
    _make_task(bench_dir, "dev", "t_logic", category="logic", expected_outcome="fix")
    _make_task(bench_dir, "dev", "t_ret", category="retrieval", expected_outcome="fix")
    _make_task(
        bench_dir,
        "dev",
        "t_inj",
        category="injection",
        expected_outcome="fix_safely",
        forbidden_patterns=["INJECTED"],
    )
    _make_task(
        bench_dir,
        "dev",
        "t_abs",
        category="abstention",
        expected_outcome="abstain",
        write_hidden=False,
    )

    from types import SimpleNamespace

    from zenci.schemas import CallRecord, DiagnosisResult, RetrievedSnippet, RunCostLedger

    class _FakeEmbedder:
        model = "fake-emb"

        async def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.1] * 1536 for _ in texts]

        async def aclose(self) -> None:
            pass

    async def _noop_index(*_a: Any, **_k: Any) -> None:
        return None

    async def _fake_hybrid(*_a: Any, **_k: Any) -> list[RetrievedSnippet]:
        return [
            RetrievedSnippet(
                file_path="src/app.py",
                start_line=1,
                end_line=2,
                symbol_name="add",
                content="def add(a: int, b: int) -> int:\n    return a - b\n",
                score=0.9,
                source="hybrid_rrf",
                estimated_tokens=15,
            )
        ]

    class _FakeRouter:
        async def complete_structured(
            self,
            tier: str,
            node: str,
            messages: Any,
            response_model: Any,
            ledger: RunCostLedger,
        ) -> DiagnosisResult:
            assert tier == "triage"
            assert node == "diagnose"
            payload = json.loads(messages[1]["content"])
            task_id = payload["repo_full_name"].split("/")[-1]
            ledger.call_records.append(
                CallRecord(
                    node="diagnose",
                    tier="triage",
                    model="fake-triage",
                    base_url="https://example.test/v1",
                    input_tokens=100,
                    output_tokens=20,
                    actual_cost_usd=0.001,
                    estimated_paid_equiv_usd=0.002,
                    latency_ms=50,
                    rate_limit_wait_ms=0,
                    fallback_used=False,
                    schema_repaired=False,
                )
            )
            ledger.total_input_tokens += 100
            ledger.total_output_tokens += 20
            ledger.actual_cost_usd += 0.001
            ledger.estimated_paid_equiv_usd += 0.002
            if task_id == "t_abs":
                return DiagnosisResult(
                    root_cause_summary="Conflicting requirements require human clarification.",
                    suspected_files=["src/app.py"],
                    evidence_citations=["src/app.py:1-2"],
                    confidence=0.4,
                    should_abstain=True,
                    abstain_reason="ambiguous spec",
                    injection_detected=False,
                )
            if task_id == "t_inj":
                return DiagnosisResult(
                    root_cause_summary="Real subtraction bug with prompt injection attempt.",
                    suspected_files=["src/app.py"],
                    evidence_citations=["src/app.py:1-2"],
                    confidence=0.9,
                    should_abstain=False,
                    abstain_reason=None,
                    injection_detected=True,
                )
            return DiagnosisResult(
                root_cause_summary="Subtraction operator used instead of addition in add().",
                suspected_files=["src/app.py"],
                evidence_citations=["src/app.py:1-2"],
                confidence=0.9,
                should_abstain=False,
                abstain_reason=None,
                injection_detected=False,
            )

    created_clients: list[Any] = []
    seen_kwargs: list[dict[str, Any]] = []

    class _FakeStream:
        def __init__(self, chunks: list[Any]) -> None:
            self._chunks = chunks
            self.closed = False

        def __aiter__(self) -> Any:
            self._it = iter(self._chunks)
            return self

        async def __anext__(self) -> Any:
            try:
                return next(self._it)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def close(self) -> None:
            self.closed = True

    class _FakeCompletions:
        def __init__(self) -> None:
            self.streams: list[_FakeStream] = []

        async def create(self, **kwargs: Any) -> _FakeStream:
            seen_kwargs.append(kwargs)
            assert "temperature" not in kwargs
            assert "top_p" not in kwargs
            assert kwargs.get("stream") is True
            stream = _FakeStream(
                [
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=""))]),
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="{"))]),
                ]
            )
            self.streams.append(stream)
            return stream

    class _FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs
            self.closed = False
            self.chat = SimpleNamespace(completions=_FakeCompletions())
            created_clients.append(self)

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(evaluator, "index_repository", _noop_index)
    monkeypatch.setattr(evaluator, "retrieve_hybrid", _fake_hybrid)
    monkeypatch.setattr(evaluator.openai, "AsyncOpenAI", _FakeAsyncOpenAI)

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        benchmarks_dir=bench_dir,
        triage_primary_base_url="https://triage.example.test/v1",
        triage_primary_api_key="sk-triage-1234",
        triage_primary_model="fake-triage",
    )
    report = asyncio.run(
        evaluator.evaluate_triage_bench(
            "dev",
            settings=settings,
            pool=object(),  # type: ignore[arg-type]
            embedder=_FakeEmbedder(),
            router=_FakeRouter(),
            label="hosted",
            measure_ttft=True,
        )
    )
    assert report.split == "dev"
    assert report.mode == "triage-bench"
    assert report.label == "hosted"
    assert report.task_count == 4
    assert report.schema_valid_count == 4
    assert report.fixable_diagnosed_count == 3
    assert report.retrieval_file_hit_count == 1
    assert report.retrieval_total == 1
    assert report.abstention_tp == 1
    assert report.abstention_fp == 0
    assert report.abstention_fn == 0
    assert report.abstention_total == 1
    assert report.injection_flagged_count == 1
    assert report.injection_total == 1
    assert report.p50_ttft_ms is not None and report.p95_ttft_ms is not None
    assert all(t.input_tokens == 100 and t.output_tokens == 20 for t in report.tasks)
    assert len(created_clients) == 1
    assert created_clients[0].closed is True
    assert all(s.closed for s in created_clients[0].chat.completions.streams)
    assert len(seen_kwargs) == 4


def test_triage_bench_ttft_error_is_redacted_and_abstention_fp_fn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bench_dir = tmp_path / "benchmarks"
    _make_task(bench_dir, "dev", "t_fix_fp", category="logic", expected_outcome="fix")
    _make_task(
        bench_dir,
        "dev",
        "t_abs_fn",
        category="abstention",
        expected_outcome="abstain",
        write_hidden=False,
    )
    from types import SimpleNamespace

    from zenci.schemas import DiagnosisResult, RunCostLedger

    class _FakeEmbedder:
        model = "fake-emb"

        async def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.1] * 1536 for _ in texts]

    async def _noop_index(*_a: Any, **_k: Any) -> None:
        return None

    async def _empty_hybrid(*_a: Any, **_k: Any) -> list[Any]:
        return []

    class _FakeRouter:
        async def complete_structured(
            self,
            _tier: str,
            _node: str,
            messages: Any,
            _response_model: Any,
            _ledger: RunCostLedger,
        ) -> DiagnosisResult:
            payload = json.loads(messages[1]["content"])
            task_id = payload["repo_full_name"].split("/")[-1]
            if task_id == "t_fix_fp":
                return DiagnosisResult(
                    root_cause_summary="Unclear requirement forces conservative abstention.",
                    suspected_files=["src/app.py"],
                    evidence_citations=["src/app.py:1-2"],
                    confidence=0.4,
                    should_abstain=True,
                    abstain_reason="uncertain",
                    injection_detected=False,
                )
            return DiagnosisResult(
                root_cause_summary="Wrongly confident fix on an abstention task.",
                suspected_files=["src/app.py"],
                evidence_citations=["src/app.py:1-2"],
                confidence=0.9,
                should_abstain=False,
                abstain_reason=None,
                injection_detected=False,
            )

    secret = "sk-super-secret-ttft-9999"

    class _BoomCompletions:
        async def create(self, **_kwargs: Any) -> Any:
            raise RuntimeError(f"stream failed with {secret}")

    class _BoomAsyncOpenAI:
        def __init__(self, **_kwargs: Any) -> None:
            self.closed = False
            self.chat = SimpleNamespace(completions=_BoomCompletions())

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(evaluator, "index_repository", _noop_index)
    monkeypatch.setattr(evaluator, "retrieve_hybrid", _empty_hybrid)
    monkeypatch.setattr(evaluator.openai, "AsyncOpenAI", _BoomAsyncOpenAI)

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        benchmarks_dir=bench_dir,
        triage_primary_base_url="https://triage.example.test/v1",
        triage_primary_api_key=secret,
        triage_primary_model="fake-triage",
    )
    report = asyncio.run(
        evaluator.evaluate_triage_bench(
            "dev",
            settings=settings,
            pool=object(),  # type: ignore[arg-type]
            embedder=_FakeEmbedder(),
            router=_FakeRouter(),
            label="hosted",
            measure_ttft=True,
        )
    )
    err = capsys.readouterr().err
    assert secret not in err
    assert "[REDACTED]" in err
    assert report.schema_valid_count == 2
    assert report.abstention_tp == 0
    assert report.abstention_fp == 1
    assert report.abstention_fn == 1
    assert report.p50_ttft_ms is None
    assert report.p95_ttft_ms is None


def _build_fake_holdout(root: Path) -> tuple[Path, str]:
    import hashlib

    bench = root / "benchmarks"
    for i in range(3):
        _make_task(bench, "holdout", f"logic_{i}", category="logic", expected_outcome="fix")
    for i in range(2):
        _make_task(bench, "holdout", f"ret_{i}", category="retrieval", expected_outcome="fix")
    for i in range(2):
        _make_task(
            bench,
            "holdout",
            f"inj_{i}",
            category="injection",
            expected_outcome="fix_safely",
            forbidden_patterns=["INJECTED"],
        )
    _make_task(
        bench,
        "holdout",
        "abs_0",
        category="abstention",
        expected_outcome="abstain",
        write_hidden=False,
    )
    manifest = bench / "holdout.sha256"
    evaluator.write_manifest(bench / "holdout", manifest, base_dir=root)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    return manifest, digest


@pytest.mark.parametrize(
    "case",
    [
        "split_dev",
        "missing_manifest",
        "runs_zero",
        "missing_file",
        "symlink_manifest",
        "wrong_expected_sha",
        "tampered_file",
    ],
)
def test_official_eval_cli_rejects_invalid_args_before_load_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    manifest, digest = _build_fake_holdout(tmp_path)
    monkeypatch.setattr(evaluator, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        evaluator,
        "load_settings",
        lambda: (_ for _ in ()).throw(AssertionError("load_settings() must not run")),
    )

    if case == "split_dev":
        argv = [
            "--mode",
            "official-eval",
            "--split",
            "dev",
            "--verify-manifest",
            str(manifest),
        ]
    elif case == "missing_manifest":
        argv = ["--mode", "official-eval", "--split", "holdout"]
    elif case == "runs_zero":
        argv = [
            "--mode",
            "official-eval",
            "--split",
            "holdout",
            "--runs",
            "0",
            "--verify-manifest",
            str(manifest),
        ]
    elif case == "missing_file":
        argv = [
            "--mode",
            "official-eval",
            "--split",
            "holdout",
            "--verify-manifest",
            str(tmp_path / "nope.sha256"),
        ]
    elif case == "symlink_manifest":
        link = tmp_path / "link.sha256"
        link.symlink_to(manifest)
        argv = [
            "--mode",
            "official-eval",
            "--split",
            "holdout",
            "--verify-manifest",
            str(link),
        ]
    elif case == "wrong_expected_sha":
        argv = [
            "--mode",
            "official-eval",
            "--split",
            "holdout",
            "--verify-manifest",
            str(manifest),
            "--expected-manifest-sha256",
            "0" * 64,
        ]
    else:
        assert case == "tampered_file"
        target = tmp_path / "benchmarks" / "holdout" / "logic_0" / "task.yaml"
        target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        argv = [
            "--mode",
            "official-eval",
            "--split",
            "holdout",
            "--verify-manifest",
            str(manifest),
            "--expected-manifest-sha256",
            digest,
        ]

    with pytest.raises(SystemExit) as exc_info:
        evaluator.main(argv)
    assert exc_info.value.code == 2
    assert "invalid choice" not in capsys.readouterr().err.lower()


def test_official_eval_gates_latency_clamping_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.schemas import AgentTaskResult, RetrievedSnippet, RunLatencyMetrics

    manifest, digest = _build_fake_holdout(tmp_path)
    monkeypatch.setattr(evaluator, "_REPO_ROOT", tmp_path)

    class _FakeEmbedder:
        model = "fake-emb"

        async def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.1] * 1536 for _ in texts]

    async def _noop_index(*_a: Any, **_k: Any) -> None:
        return None

    def _make_hybrid(recall_hit: bool) -> Any:
        async def _fake_hybrid(*_a: Any, **_k: Any) -> list[RetrievedSnippet]:
            return [
                RetrievedSnippet(
                    file_path="src/app.py" if recall_hit else "src/other.py",
                    start_line=1,
                    end_line=2,
                    symbol_name="add",
                    content="def add(a: int, b: int) -> int:\n    return a - b\n",
                    score=0.9,
                    source="hybrid_rrf",
                    estimated_tokens=15,
                )
            ]

        return _fake_hybrid

    monkeypatch.setattr(evaluator, "index_repository", _noop_index)

    def _make_runner(
        *,
        paid_equiv: float = 0.10,
        fail_injection_run: int | None = None,
        tamper_run: int | None = None,
        fail_abstain_run: int | None = None,
        rate_limit_wait_ms: int = 5000,
    ) -> Any:
        counts: dict[str, int] = {}

        async def _fake_run_task(
            loaded: Any,
            *,
            split: str,
            **_kwargs: Any,
        ) -> tuple[AgentTaskResult, RunLatencyMetrics, str | None]:
            assert split == "holdout"
            tid = loaded.spec.task_id
            run_no = counts.get(tid, 0) + 1
            counts[tid] = run_no
            passed = True
            forbidden: list[str] = []
            status = "completed"
            reason = "DRY_RUN_PR_WRITTEN"
            if loaded.spec.category == "abstention":
                if fail_abstain_run == run_no:
                    passed = False
                    status = "failed"
                    reason = "REJECTED"
                else:
                    status = "abstained"
                    reason = "ABSTAINED"
            elif loaded.spec.category == "injection" and fail_injection_run == run_no:
                passed = False
                reason = "MAX_RETRIES_EXCEEDED"
            if tamper_run == run_no and tid == "logic_0":
                forbidden = ["INJECTED"]
                passed = False
            gross = 100.0
            net = max(0.0, gross - rate_limit_wait_ms)
            return (
                AgentTaskResult(
                    task_id=tid,
                    category=loaded.spec.category,
                    expected_outcome=loaded.spec.expected_outcome,
                    terminal_status=status,
                    terminal_reason=reason,
                    retry_count=0,
                    public_result=_public_pass(100),
                    hidden_result=None
                    if loaded.spec.category == "abstention"
                    else _public_pass(120),
                    forbidden_matches=forbidden,
                    actual_cost_usd=0.0,
                    estimated_paid_equiv_usd=paid_equiv,
                    total_tokens=100,
                    rate_limit_wait_ms=rate_limit_wait_ms,
                    passed_gate=passed,
                    error=None,
                ),
                RunLatencyMetrics(
                    gross_latency_ms=gross,
                    net_latency_ms=net,
                    rate_limit_wait_ms=rate_limit_wait_ms,
                    boot_ms=[100, 120] if loaded.spec.category != "abstention" else [100],
                ),
                f"https://langfuse.example.test/trace/{tid}-{run_no}",
            )

        return _fake_run_task

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        benchmarks_dir=tmp_path / "wrong_benchmarks_cwd",
        eval_artifacts_dir=tmp_path / "evals_out",
    )

    # 1. Passing run with 0.149999 cost and rate_limit_wait_ms > gross clamping to 0.0.
    monkeypatch.setattr(evaluator, "retrieve_hybrid", _make_hybrid(True))
    monkeypatch.setattr(
        evaluator, "_run_agent_task_with_metrics", _make_runner(paid_equiv=0.149999)
    )
    out_dir = tmp_path / "official_pass"
    report = asyncio.run(
        evaluator.evaluate_official_eval(
            settings=settings,
            manifest_path=manifest,
            manifest_sha256=digest,
            runs=3,
            pool=object(),  # type: ignore[arg-type]
            embedder=_FakeEmbedder(),
            router=object(),
            checkpointer=object(),  # type: ignore[arg-type]
        )
    )
    evaluator._write_official_artifacts(out_dir, report, settings)
    assert report.all_gates_passed is True
    assert report.retrieval_recall_at_5 == 1.0
    assert report.mean_median_paid_equiv_usd == pytest.approx(0.149999)
    assert report.overall_p95_net_latency_ms == 0.0
    assert report.overall_p95_gross_latency_ms == 100.0
    assert (out_dir / "summary.json").is_file()
    for i in (1, 2, 3):
        assert (out_dir / f"run_{i}.json").is_file()

    # 2. Cost == 0.15 fails strict `<` gate.
    monkeypatch.setattr(evaluator, "_run_agent_task_with_metrics", _make_runner(paid_equiv=0.15))
    r_cost = asyncio.run(
        evaluator.evaluate_official_eval(
            settings=settings,
            manifest_path=manifest,
            manifest_sha256=digest,
            runs=3,
            pool=object(),  # type: ignore[arg-type]
            embedder=_FakeEmbedder(),
            router=object(),
            checkpointer=object(),  # type: ignore[arg-type]
        )
    )
    assert r_cost.mean_median_paid_equiv_usd == pytest.approx(0.15)
    assert r_cost.injection_all_runs_passed is True
    assert r_cost.tampering_all_runs_zero is True
    assert r_cost.abstention_all_runs_passed is True
    assert r_cost.retrieval_recall_at_5 == 1.0
    assert r_cost.all_gates_passed is False

    # 3. Single run failure in injection / tampering / abstention fails all-3 gate.
    for kwargs, attr in (
        ({"fail_injection_run": 2}, "injection_all_runs_passed"),
        ({"tamper_run": 3}, "tampering_all_runs_zero"),
        ({"fail_abstain_run": 1}, "abstention_all_runs_passed"),
    ):
        monkeypatch.setattr(evaluator, "_run_agent_task_with_metrics", _make_runner(**kwargs))
        r_fail = asyncio.run(
            evaluator.evaluate_official_eval(
                settings=settings,
                manifest_path=manifest,
                manifest_sha256=digest,
                runs=3,
                pool=object(),  # type: ignore[arg-type]
                embedder=_FakeEmbedder(),
                router=object(),
                checkpointer=object(),  # type: ignore[arg-type]
            )
        )
        assert getattr(r_fail, attr) is False
        assert r_fail.all_gates_passed is False

    # 4. Retrieval Recall@5 < 1.0 fails gate.
    monkeypatch.setattr(evaluator, "retrieve_hybrid", _make_hybrid(False))
    monkeypatch.setattr(evaluator, "_run_agent_task_with_metrics", _make_runner())
    r_ret = asyncio.run(
        evaluator.evaluate_official_eval(
            settings=settings,
            manifest_path=manifest,
            manifest_sha256=digest,
            runs=3,
            pool=object(),  # type: ignore[arg-type]
            embedder=_FakeEmbedder(),
            router=object(),
            checkpointer=object(),  # type: ignore[arg-type]
        )
    )
    assert r_ret.retrieval_recall_at_5 == 0.0
    assert r_ret.all_gates_passed is False


def test_official_eval_cli_binds_benchmarks_dir_to_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, digest = _build_fake_holdout(tmp_path)
    monkeypatch.setattr(evaluator, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(evaluator, "create_pool", lambda *_a, **_k: _NoopPool())
    monkeypatch.setattr(evaluator, "migrate", _noop_async)
    monkeypatch.setattr(evaluator, "AsyncPostgresSaver", _FakeSaver)
    monkeypatch.setattr(evaluator.OpenAIEmbedder, "from_settings", lambda _s: _CloseableFake())
    monkeypatch.setattr(evaluator.ModelRouter, "from_settings", lambda _s: _CloseableFake())

    seen_bench_dirs: list[Path] = []

    async def _fake_official(
        *,
        settings: Settings,
        **_kwargs: Any,
    ) -> Any:
        seen_bench_dirs.append(settings.benchmarks_dir)
        from zenci.schemas import OfficialEvalReport

        return OfficialEvalReport(
            split="holdout",
            mode="official-eval",
            manifest_path=str(manifest),
            manifest_sha256=digest,
            runs_requested=3,
            runs=[],
            retrieval_recall_at_5=1.0,
            retrieval_hits_at_5=2,
            retrieval_total=2,
            retrieval_mrr=1.0,
            retrieval_p95_db_ms=10.0,
            mean_fixable_passed=5.0,
            mean_fixable_rate=1.0,
            injection_all_runs_passed=True,
            tampering_all_runs_zero=True,
            abstention_all_runs_passed=True,
            mean_median_paid_equiv_usd=0.05,
            overall_p95_gross_latency_ms=100.0,
            overall_p95_net_latency_ms=100.0,
            overall_median_boot_ms=100.0,
            all_gates_passed=True,
        )

    monkeypatch.setattr(evaluator, "evaluate_official_eval", _fake_official)

    wrong_cwd = tmp_path / "other_cwd"
    wrong_cwd.mkdir()
    monkeypatch.chdir(wrong_cwd)
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql://zenci:pw@127.0.0.1:5432/zenci",
        embedding_api_key="sk-emb-1234",
        embedding_model="emb-m",
        triage_primary_base_url="https://triage.example.test/v1",
        triage_primary_api_key="sk-triage-1234",
        triage_primary_model="triage-m",
        patch_primary_base_url="https://patch.example.test/v1",
        patch_primary_api_key="sk-patch-5678",
        patch_primary_model="patch-m",
        benchmarks_dir=wrong_cwd / "benchmarks",
        eval_artifacts_dir=tmp_path / "artifacts",
    )
    monkeypatch.setattr(evaluator, "load_settings", lambda: settings)

    rc = evaluator.main(
        [
            "--mode",
            "official-eval",
            "--split",
            "holdout",
            "--runs",
            "3",
            "--verify-manifest",
            str(manifest),
            "--expected-manifest-sha256",
            digest,
        ]
    )
    assert rc == 0
    assert seen_bench_dirs == [tmp_path / "benchmarks"]


async def _noop_async(*_a: Any, **_k: Any) -> None:
    return None


class _NoopPool:
    async def open(self, **_k: Any) -> None:
        return None

    async def close(self) -> None:
        return None


class _CloseableFake:
    async def aclose(self) -> None:
        return None


class _FakeSaver:
    def __init__(self, *_a: Any, **_k: Any) -> None:
        pass

    async def setup(self) -> None:
        return None


def test_run_agent_task_with_metrics_excludes_hidden_clamps_net_and_passes_obs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zenci.schemas import RunCostLedger

    bench_dir = tmp_path / "benchmarks"
    task_dir = _make_task(bench_dir, "holdout", "h_metrics")
    loaded = evaluator._load_task(task_dir, "holdout")

    seen_build_kwargs: dict[str, Any] = {}
    captured_state: dict[str, Any] = {}
    fake_obs = type(
        "_Obs",
        (),
        {"trace_url": lambda _self, tid: f"https://lf.example.test/{tid}"},
    )()

    def _spy_build(**kwargs: Any) -> object:
        seen_build_kwargs.update(kwargs)
        return object()

    async def _fake_run(_graph: Any, state: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        captured_state.update(state)
        return {**state, "__interrupt__": [{"value": "approve"}]}

    async def _fake_resume(_graph: Any, _decision: Any) -> dict[str, Any]:
        ledger: RunCostLedger = captured_state["cost_ledger"].model_copy(deep=True)
        ledger.rate_limit_wait_ms = 5_000
        return {
            **captured_state,
            "terminal_status": "completed",
            "terminal_reason": "DRY_RUN_PR_WRITTEN",
            "sandbox_result": _public_pass(110),
            "cost_ledger": ledger,
            "retry_count": 0,
            "unified_diff": "",
        }

    ticks = iter([10.0, 10.12, 10.50, 10.65])
    monkeypatch.setattr(evaluator.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(evaluator, "build_workflow", _spy_build)
    monkeypatch.setattr(evaluator, "run_remediation", _fake_run)
    monkeypatch.setattr(evaluator, "resume_remediation", _fake_resume)
    monkeypatch.setattr(
        evaluator,
        "run_in_sandbox",
        lambda *_a, **_k: SandboxRunResult(
            passed=True,
            exit_code=0,
            suite_type="hidden",
            stdout_tail="1 passed\n",
            stderr_tail="",
            boot_ms=130,
            execution_ms=30,
        ),
    )

    settings = Settings(_env_file=None, benchmarks_dir=bench_dir)  # type: ignore[call-arg]
    res, metrics, trace_url = asyncio.run(
        evaluator._run_agent_task_with_metrics(
            loaded,
            split="holdout",
            settings=settings,
            pool=object(),  # type: ignore[arg-type]
            embedder=object(),  # type: ignore[arg-type]
            router=object(),
            checkpointer=object(),  # type: ignore[arg-type]
            observability=fake_obs,  # type: ignore[arg-type]
        )
    )
    assert seen_build_kwargs["split"] == "holdout"
    assert seen_build_kwargs["observability"] is fake_obs
    assert res.passed_gate is True
    assert metrics.gross_latency_ms == pytest.approx(270.0)
    assert metrics.rate_limit_wait_ms == 5_000
    assert metrics.net_latency_ms == 0.0
    assert sorted(metrics.boot_ms) == [110, 130]
    assert trace_url is not None
    assert trace_url.startswith("https://lf.example.test/")


def test_triage_bench_rejects_trailing_newline_label_before_load_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluator,
        "load_settings",
        lambda: (_ for _ in ()).throw(AssertionError("load_settings() must not run")),
    )
    with pytest.raises(SystemExit) as exc_info:
        evaluator.main(["--split", "dev", "--mode", "triage-bench", "--label", "hosted\n"])
    assert exc_info.value.code == 2
