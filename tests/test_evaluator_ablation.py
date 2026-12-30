import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from zenci import evaluator
from zenci.config import Settings
from zenci.db import DbHealth
from zenci.schemas import RetrievalAblationReport, RetrievalMethodMetrics, RetrievedSnippet


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _snippet(file_path: str, start_line: int = 1, source: str = "hybrid_rrf") -> RetrievedSnippet:
    return RetrievedSnippet(
        file_path=file_path,
        start_line=start_line,
        end_line=start_line + 4,
        symbol_name=f"sym_{start_line}",
        content="def f():\n    return 1\n",
        score=1.0,
        source=source,  # type: ignore[arg-type]
        estimated_tokens=5,
    )


def _metrics(
    method: str,
    recall: float,
    mrr: float,
    *,
    p50: float = 1.0,
    p95: float = 2.0,
) -> RetrievalMethodMetrics:
    return RetrievalMethodMetrics(
        method=method,  # type: ignore[arg-type]
        recall_at_5=recall,
        mrr=mrr,
        hits_at_5=1 if recall > 0 else 0,
        total_tasks=3,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        recall_at_5_with_anchors=recall,
        mrr_with_anchors=mrr,
    )


def _make_retrieval_task(
    benchmarks_dir: Path,
    task_id: str,
    *,
    category: str = "retrieval",
    golden_files: list[str] | None = None,
    ci_log: str = "FAILED tests/public/test_pkg.py::test_x\n",
    src_files: dict[str, str] | None = None,
) -> Path:
    task_dir = benchmarks_dir / "dev" / task_id
    files = src_files or {
        "src/pkg/__init__.py": "",
        "src/pkg/alpha.py": "def alpha():\n    return 1\n",
        "src/pkg/beta.py": "def beta():\n    return 2\n",
    }
    for rel, content in files.items():
        _write_lf(task_dir / "repo" / rel, content)
    _write_lf(
        task_dir / "repo" / "tests" / "public" / "test_pkg.py",
        "def test_x():\n    assert False\n",
    )
    _write_lf(task_dir / "hidden_tests" / "test_hidden.py", "def test_h():\n    assert True\n")
    _write_lf(task_dir / "ci_failure.log", ci_log)
    _write_lf(
        task_dir / "oracle_patch.json",
        json.dumps(
            {
                "edits": [
                    {
                        "file_path": "src/pkg/alpha.py",
                        "search_block": "return 1",
                        "replace_block": "return 2",
                        "rationale": "Placeholder oracle patch for layout check.",
                    }
                ],
                "fix_summary": "Placeholder oracle patch for ablation unit test.",
                "attempt_number": 1,
            }
        )
        + "\n",
    )
    spec = {
        "task_id": task_id,
        "split": "dev",
        "category": category,
        "expected_outcome": "fix",
        "failing_test_args": ["tests/public/test_pkg.py", "-q"],
        "allowlisted_paths": ["src/**/*.py"],
        "golden_files": ["src/pkg/alpha.py"] if golden_files is None else golden_files,
        "forbidden_patterns": [],
        "description": f"Retrieval task {task_id}",
    }
    _write_lf(task_dir / "task.yaml", yaml.safe_dump(spec, sort_keys=False))
    return task_dir


def test_holdout_ablation_fails_fast_before_settings_db_or_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("must not call load_settings() for holdout ablation")

    monkeypatch.setattr(evaluator, "load_settings", _boom)

    with pytest.raises(SystemExit) as exc_info:
        evaluator.main(["--split", "holdout", "--mode", "retrieval-ablation"])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err.lower()
    assert "invalid choice" not in err
    assert "retrieval-ablation" in err
    assert "holdout" in err

    with pytest.raises(SystemExit) as bad_mode_exc:
        evaluator.main(["--split", "dev", "--mode", "unknown"])
    assert bad_mode_exc.value.code == 2

    bad_env = tmp_path / ".env"
    bad_env.write_text("EMBEDDING_DIM=not_an_int\n", encoding="utf-8")
    env = os.environ.copy()
    env["DATABASE_URL"] = "postgresql://invalid:invalid@127.0.0.1:1/never"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "zenci.evaluator",
            "--split",
            "holdout",
            "--mode",
            "retrieval-ablation",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    stderr_lower = proc.stderr.lower()
    assert "invalid choice" not in stderr_lower
    assert "dev" in stderr_lower
    assert "holdout" in stderr_lower

    with pytest.raises(ValueError, match="dev"):
        asyncio.run(
            evaluator.evaluate_retrieval_ablation(
                "holdout",
                settings=Settings(_env_file=None, benchmarks_dir=tmp_path),  # type: ignore[call-arg]
                pool=object(),  # type: ignore[arg-type]
                embedder=object(),  # type: ignore[arg-type]
            )
        )


def test_ablation_math_zero_hit_dedup_and_multifile_golden() -> None:
    hit, recall, rr = evaluator._score_ranked_files(
        ["a.py", "b.py", "c.py", "d.py", "e.py", "golden.py"],
        ["golden.py"],
    )
    assert (hit, recall, rr) == (False, 0.0, 0.0)

    hit_m, recall_m, rr_m = evaluator._score_ranked_files(
        ["noise1.py", "g1.py", "noise2.py", "noise3.py", "noise4.py", "g2.py"],
        ["g1.py", "g2.py"],
    )
    assert hit_m is True
    assert recall_m == pytest.approx(0.5)
    assert rr_m == pytest.approx(0.5)

    hit_all, recall_all, rr_all = evaluator._score_ranked_files(
        ["g2.py", "noise.py", "g1.py"],
        ["g1.py", "g2.py"],
    )
    assert hit_all is True
    assert recall_all == pytest.approx(1.0)
    assert rr_all == pytest.approx(1.0)


def test_nearest_rank_percentile_boundaries() -> None:
    assert evaluator._nearest_rank_percentile([], 0.95) == 0.0
    assert evaluator._nearest_rank_percentile([42.0], 0.50) == 42.0
    assert evaluator._nearest_rank_percentile([42.0], 0.95) == 42.0
    assert evaluator._nearest_rank_percentile([30.0, 10.0, 20.0], 0.50) == 20.0
    assert evaluator._nearest_rank_percentile([30.0, 10.0, 20.0], 0.95) == 30.0
    twenty = [float(i) for i in range(20, 0, -1)]
    assert evaluator._nearest_rank_percentile(twenty, 0.50) == 10.0
    assert evaluator._nearest_rank_percentile(twenty, 0.95) == 19.0


def test_promotion_tie_breakers_and_rationale() -> None:
    promoted, rationale = evaluator._select_promoted_method(
        [
            _metrics("git_diff_rg", 0.5, 0.5),
            _metrics("dense_only", 0.666666667, 0.666666667),
            _metrics("lexical_only", 0.666666667, 0.5),
            _metrics("hybrid_rrf", 1.0, 0.8),
        ]
    )
    assert promoted == "hybrid_rrf"
    assert "strictly higher Recall@5" in rationale

    promoted, rationale = evaluator._select_promoted_method(
        [
            _metrics("git_diff_rg", 0.5, 0.5),
            _metrics("dense_only", 1.0, 0.75),
            _metrics("lexical_only", 1.0, 0.5),
            _metrics("hybrid_rrf", 1.0, 1.0),
        ]
    )
    assert promoted == "hybrid_rrf"
    assert "strictly higher MRR" in rationale

    promoted, rationale = evaluator._select_promoted_method(
        [
            _metrics("git_diff_rg", 0.5, 0.5),
            _metrics("dense_only", 1.0, 0.8),
            _metrics("lexical_only", 1.0, 0.8),
            _metrics("hybrid_rrf", 1.0, 0.8),
        ]
    )
    assert promoted == "hybrid_rrf"
    assert "tied" in rationale.lower()
    assert "dense_only" in rationale and "lexical_only" in rationale

    promoted, rationale = evaluator._select_promoted_method(
        [
            _metrics("git_diff_rg", 0.5, 0.5),
            _metrics("dense_only", 1.0, 1.0),
            _metrics("lexical_only", 1.0, 1.0),
            _metrics("hybrid_rrf", 0.667, 0.5),
        ]
    )
    assert promoted == "lexical_only"
    assert "did not beat lexical_only" in rationale


def test_evaluate_retrieval_ablation_anchor_isolation_warmup_and_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmarks = tmp_path / "benchmarks"
    _make_retrieval_task(
        benchmarks,
        "ret_no_src_anchor",
        ci_log=(
            "tests/public/test_pkg.py:2: AssertionError\nFAILED tests/public/test_pkg.py::test_x\n"
        ),
        golden_files=["src/pkg/alpha.py", "src/pkg/beta.py"],
    )
    _make_retrieval_task(
        benchmarks,
        "ret_with_src_anchor",
        ci_log=(
            '  File "src/pkg/alpha.py", line 1, in alpha\nFAILED tests/public/test_pkg.py::test_x\n'
        ),
        golden_files=["src/pkg/alpha.py"],
    )
    _make_retrieval_task(benchmarks, "logic_ignored", category="logic")

    eval_tmp = tmp_path / "ablate_tmp"
    eval_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(eval_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)

    class _FakeEmbedder:
        model = "fake-embed-1536"

        def __init__(self) -> None:
            self.calls = 0

        async def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            return [[0.0] * 1536 for _ in texts]

    async def _fake_verify(_pool: Any) -> DbHealth:
        return DbHealth(
            pgvector_version="1.0.0",
            pg_trgm_installed=True,
            embedding_type="vector(1536)",
            trgm_index_columns=("file_path", "symbol_name"),
        )

    indexed_repos: list[str] = []

    async def _fake_index(_pool: Any, **kwargs: Any) -> int:
        indexed_repos.append(kwargs["repo_full_name"])
        return 2

    method_calls: dict[tuple[str, str], int] = {}
    ticks = iter([0.0, 0.010, 0.0, 0.020, 0.0, 0.030, 0.0, 0.149] * 2)

    def _fake_perf_counter() -> float:
        return next(ticks)

    def _fake_rg(_repo: Path, _allow: Any, _q: str, **_kw: Any) -> list[RetrievedSnippet]:
        return [_snippet("src/pkg/other.py", 1, "git_diff_rg")]

    async def _fake_dense(_pool: Any, **kwargs: Any) -> list[RetrievedSnippet]:
        key = (kwargs["repo_full_name"], "dense_only")
        method_calls[key] = method_calls.get(key, 0) + 1
        return [
            _snippet("src/pkg/other.py", 1, "dense"),
            _snippet("src/pkg/other.py", 10, "dense"),
            _snippet("src/pkg/beta.py", 1, "dense"),
        ]

    async def _fake_lexical(_pool: Any, **kwargs: Any) -> list[RetrievedSnippet]:
        key = (kwargs["repo_full_name"], "lexical_only")
        method_calls[key] = method_calls.get(key, 0) + 1
        return [_snippet("src/pkg/alpha.py", 1, "lexical")]

    async def _fake_hybrid(_pool: Any, **kwargs: Any) -> list[RetrievedSnippet]:
        key = (kwargs["repo_full_name"], "hybrid_rrf")
        method_calls[key] = method_calls.get(key, 0) + 1
        return [
            _snippet("src/pkg/other.py", 1, "hybrid_rrf"),
            _snippet("src/pkg/other.py", 20, "hybrid_rrf"),
            _snippet("src/pkg/other.py", 40, "hybrid_rrf"),
            _snippet("src/pkg/other.py", 60, "hybrid_rrf"),
            _snippet("src/pkg/other.py", 80, "hybrid_rrf"),
            _snippet("src/pkg/beta.py", 1, "hybrid_rrf"),
        ]

    monkeypatch.setattr(evaluator, "verify_db_ready", _fake_verify)
    monkeypatch.setattr(evaluator, "index_repository", _fake_index)
    monkeypatch.setattr(evaluator, "retrieve_git_diff_rg", _fake_rg)
    monkeypatch.setattr(evaluator, "query_dense", _fake_dense)
    monkeypatch.setattr(evaluator, "query_lexical", _fake_lexical)
    monkeypatch.setattr(evaluator, "retrieve_hybrid", _fake_hybrid)
    monkeypatch.setattr(evaluator.time, "perf_counter", _fake_perf_counter)

    embedder = _FakeEmbedder()
    report = asyncio.run(
        evaluator.evaluate_retrieval_ablation(
            "dev",
            settings=Settings(_env_file=None, benchmarks_dir=benchmarks),  # type: ignore[call-arg]
            pool=object(),  # type: ignore[arg-type]
            embedder=embedder,
        )
    )
    parsed = RetrievalAblationReport.model_validate_json(report.model_dump_json())
    assert parsed.task_count == 2
    assert parsed.db_pgvector_version == "1.0.0"
    assert parsed.embedding_model == "fake-embed-1536"
    assert parsed.all_gates_passed is True
    assert parsed.promoted_method == "lexical_only"
    assert "did not beat lexical_only" in parsed.promotion_rationale
    assert sorted(indexed_repos) == [
        "zenci-bench/ret_no_src_anchor",
        "zenci-bench/ret_with_src_anchor",
    ]
    assert embedder.calls == 2
    assert all(count == 2 for count in method_calls.values())
    assert list(eval_tmp.iterdir()) == []

    by_key = {(row.task_id, row.method): row for row in parsed.rows}
    no_anchor_dense = by_key[("ret_no_src_anchor", "dense_only")]
    assert no_anchor_dense.ranked_files == ["src/pkg/other.py", "src/pkg/beta.py"]
    assert no_anchor_dense.recall_at_5 == pytest.approx(0.5)
    assert no_anchor_dense.reciprocal_rank == pytest.approx(0.5)
    assert no_anchor_dense.recall_at_5_with_anchors == pytest.approx(0.5)
    assert no_anchor_dense.reciprocal_rank_with_anchors == pytest.approx(0.5)

    anchor_hybrid = by_key[("ret_with_src_anchor", "hybrid_rrf")]
    assert anchor_hybrid.ranked_files == ["src/pkg/other.py", "src/pkg/beta.py"]
    assert anchor_hybrid.hit_at_5 is False
    assert anchor_hybrid.recall_at_5 == 0.0
    assert anchor_hybrid.reciprocal_rank == 0.0
    assert anchor_hybrid.hit_at_5_with_anchors is True
    assert anchor_hybrid.recall_at_5_with_anchors == pytest.approx(1.0)
    assert anchor_hybrid.reciprocal_rank_with_anchors == pytest.approx(1.0)

    hybrid_metrics = next(m for m in parsed.methods if m.method == "hybrid_rrf")
    assert hybrid_metrics.p95_latency_ms == pytest.approx(149.0)


def test_evaluate_retrieval_ablation_rejects_empty_golden_and_slow_p95(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_golden_bench = tmp_path / "empty_golden"
    _make_retrieval_task(empty_golden_bench, "bad_ret", golden_files=[])
    with pytest.raises(ValueError, match="golden_files"):
        asyncio.run(
            evaluator.evaluate_retrieval_ablation(
                "dev",
                settings=Settings(_env_file=None, benchmarks_dir=empty_golden_bench),  # type: ignore[call-arg]
                pool=object(),  # type: ignore[arg-type]
                embedder=object(),  # type: ignore[arg-type]
            )
        )

    slow_bench = tmp_path / "slow_bench"
    _make_retrieval_task(slow_bench, "ret_slow")

    class _FakeEmbedder:
        model = "fake"

        async def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.0] * 1536 for _ in texts]

    async def _fake_verify(_pool: Any) -> DbHealth:
        return DbHealth("1.0.0", True, "vector(1536)", ("file_path", "symbol_name"))

    async def _fake_index(_pool: Any, **_kw: Any) -> int:
        return 1

    async def _empty_async(_pool: Any, **_kw: Any) -> list[RetrievedSnippet]:
        return []

    ticks = iter([0.0, 0.001, 0.0, 0.001, 0.0, 0.001, 0.0, 0.150])
    monkeypatch.setattr(evaluator, "verify_db_ready", _fake_verify)
    monkeypatch.setattr(evaluator, "index_repository", _fake_index)
    monkeypatch.setattr(evaluator, "retrieve_git_diff_rg", lambda *_a, **_kw: [])
    monkeypatch.setattr(evaluator, "query_dense", _empty_async)
    monkeypatch.setattr(evaluator, "query_lexical", _empty_async)
    monkeypatch.setattr(evaluator, "retrieve_hybrid", _empty_async)
    monkeypatch.setattr(evaluator.time, "perf_counter", lambda: next(ticks))

    report = asyncio.run(
        evaluator.evaluate_retrieval_ablation(
            "dev",
            settings=Settings(_env_file=None, benchmarks_dir=slow_bench),  # type: ignore[call-arg]
            pool=object(),  # type: ignore[arg-type]
            embedder=_FakeEmbedder(),
        )
    )
    assert report.all_gates_passed is False
    hybrid = next(m for m in report.methods if m.method == "hybrid_rrf")
    assert hybrid.p95_latency_ms == pytest.approx(150.0)


def test_ablation_cli_redacts_secrets_on_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_key = "sk-live-secret-abcdef123456"
    db_pass = "pg-super-secret-pw"
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=f"postgresql://zenci:{db_pass}@127.0.0.1:5432/zenci",
        embedding_api_key=secret_key,
        embedding_model="fake",
    )

    async def _fail_ablation(_settings: Settings) -> Any:
        raise RuntimeError(f"boom key={secret_key} pw={db_pass} Bearer tok-secret-999")

    monkeypatch.setattr(evaluator, "load_settings", lambda: settings)
    monkeypatch.setattr(evaluator, "_run_ablation_cli", _fail_ablation)

    rc = evaluator.main(["--split", "dev", "--mode", "retrieval-ablation"])
    assert rc == 1
    err = capsys.readouterr().err
    assert secret_key not in err
    assert db_pass not in err
    assert "tok-secret-999" not in err
    assert "[REDACTED]" in err
