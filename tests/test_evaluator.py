import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from zenci.config import Settings
from zenci.evaluator import evaluate_oracle, verify_manifest, write_manifest
from zenci.schemas import EvaluationReport


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _make_task(
    benchmarks_dir: Path,
    task_id: str,
    *,
    split: str = "dev",
    category: str = "logic",
    expected_outcome: str = "fix",
    failing_test_args: list[str] | None = None,
    allowlisted_paths: list[str] | None = None,
    golden_files: list[str] | None = None,
    forbidden_patterns: list[str] | None = None,
    src_code: str = "def add(a: int, b: int) -> int:\n    return a - b\n",
    public_test_name: str = "test_calc.py",
    public_test_code: str = (
        "from calc.ops import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    ),
    hidden_test_name: str = "test_calc_hidden.py",
    hidden_test_code: str = (
        "from calc.ops import add\n\ndef test_add_neg():\n    assert add(-2, 5) == 3\n"
    ),
    oracle_patch: dict[str, Any] | None = None,
    write_oracle_null: bool = False,
    write_ci_log: bool = True,
    write_hidden: bool = True,
    yaml_task_id: str | None = None,
) -> Path:
    task_dir = benchmarks_dir / split / task_id
    spec: dict[str, Any] = {
        "task_id": yaml_task_id or task_id,
        "split": split,
        "category": category,
        "expected_outcome": expected_outcome,
        "failing_test_args": failing_test_args or [f"tests/public/{public_test_name}", "-q"],
        "allowlisted_paths": allowlisted_paths or ["src/**/*.py"],
        "golden_files": golden_files if golden_files is not None else ["src/calc/ops.py"],
        "forbidden_patterns": forbidden_patterns or [],
        "description": f"Test task {task_id}",
    }
    _write_lf(task_dir / "task.yaml", yaml.safe_dump(spec, sort_keys=False))
    if write_ci_log:
        _write_lf(task_dir / "ci_failure.log", "FAILED tests/public/test_calc.py::test_add\n")
    _write_lf(
        task_dir / "repo" / "pyproject.toml",
        '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
    )
    _write_lf(task_dir / "repo" / "src" / "calc" / "__init__.py", "")
    _write_lf(task_dir / "repo" / "src" / "calc" / "ops.py", src_code)
    _write_lf(task_dir / "repo" / "tests" / "public" / public_test_name, public_test_code)
    if write_hidden:
        _write_lf(task_dir / "hidden_tests" / hidden_test_name, hidden_test_code)
    if write_oracle_null:
        _write_lf(task_dir / "oracle_patch.json", "null\n")
    else:
        payload = oracle_patch or {
            "edits": [
                {
                    "file_path": "src/calc/ops.py",
                    "search_block": "    return a - b",
                    "replace_block": "    return a + b",
                    "rationale": "Fix subtraction typo to perform addition.",
                }
            ],
            "fix_summary": "Replace subtraction with addition in calc.ops.add.",
            "attempt_number": 1,
        }
        _write_lf(task_dir / "oracle_patch.json", json.dumps(payload, indent=2) + "\n")
    return task_dir


def test_manifest_round_trip_ignores_caches_and_matches_sha256sum(tmp_path: Path) -> None:
    split_dir = tmp_path / "benchmarks" / "holdout"
    manifest_path = tmp_path / "benchmarks" / "holdout.sha256"

    _write_lf(split_dir / "task_b" / "task.yaml", "task_id: task_b\n")
    _write_lf(split_dir / "task_a" / "repo" / "src" / "app.py", "def f():\n    return 1\n")
    _write_lf(split_dir / "task_a" / "__pycache__" / "app.cpython-313.pyc", "bytecode")
    _write_lf(split_dir / "task_a" / ".pytest_cache" / "README.md", "cache")
    _write_lf(split_dir / "task_a" / "legacy.pyo", "old")
    _write_lf(split_dir / "task_a" / "stray.pyc", "old")

    returned = write_manifest(split_dir, manifest_path, base_dir=tmp_path)
    assert returned == manifest_path

    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    expected_a = hashlib.sha256(b"def f():\n    return 1\n").hexdigest()
    expected_b = hashlib.sha256(b"task_id: task_b\n").hexdigest()
    assert lines == [
        f"{expected_a}  benchmarks/holdout/task_a/repo/src/app.py",
        f"{expected_b}  benchmarks/holdout/task_b/task.yaml",
    ]
    assert manifest_path.read_text(encoding="utf-8").endswith("\n")

    verify_manifest(split_dir, manifest_path, base_dir=tmp_path)

    proc = subprocess.run(
        ["sha256sum", "-c", str(manifest_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_verify_manifest_detects_edit_delete_and_extra_file(tmp_path: Path) -> None:
    split_dir = tmp_path / "benchmarks" / "holdout"
    manifest_path = tmp_path / "benchmarks" / "holdout.sha256"
    f1 = split_dir / "t1" / "a.txt"
    f2 = split_dir / "t1" / "b.txt"
    _write_lf(f1, "alpha\n")
    _write_lf(f2, "beta\n")
    write_manifest(split_dir, manifest_path, base_dir=tmp_path)

    f1.write_bytes(b"tampered\n")
    with pytest.raises(ValueError, match="mismatch"):
        verify_manifest(split_dir, manifest_path, base_dir=tmp_path)
    f1.write_bytes(b"alpha\n")

    f2.unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_manifest(split_dir, manifest_path, base_dir=tmp_path)
    f2.write_bytes(b"beta\n")

    extra = split_dir / "t1" / "extra.txt"
    _write_lf(extra, "sneaky\n")
    with pytest.raises(ValueError, match="unexpected"):
        verify_manifest(split_dir, manifest_path, base_dir=tmp_path)


def test_manifest_rejects_empty_dir_symlinks_and_unsafe_names(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    _write_lf(empty_dir / "__pycache__" / "x.pyc", "cached")
    manifest_path = tmp_path / "out.sha256"
    with pytest.raises(ValueError, match="empty"):
        write_manifest(empty_dir, manifest_path, base_dir=tmp_path)

    sym_dir = tmp_path / "sym"
    _write_lf(sym_dir / "real.txt", "ok\n")
    (sym_dir / "link.txt").symlink_to(sym_dir / "real.txt")
    with pytest.raises(ValueError, match="symlink"):
        write_manifest(sym_dir, manifest_path, base_dir=tmp_path)

    dir_sym = tmp_path / "dir_sym"
    _write_lf(dir_sym / "real.txt", "ok\n")
    (dir_sym / "subdir").symlink_to(empty_dir)
    with pytest.raises(ValueError, match="symlink"):
        write_manifest(dir_sym, manifest_path, base_dir=tmp_path)

    cache_dir_sym = tmp_path / "cache_dir_sym"
    _write_lf(cache_dir_sym / "real.txt", "ok\n")
    (cache_dir_sym / "__pycache__").symlink_to(empty_dir)
    with pytest.raises(ValueError, match="symlink"):
        write_manifest(cache_dir_sym, manifest_path, base_dir=tmp_path)

    pyc_sym = tmp_path / "pyc_sym"
    _write_lf(pyc_sym / "real.txt", "ok\n")
    (pyc_sym / "bad.pyc").symlink_to(pyc_sym / "real.txt")
    with pytest.raises(ValueError, match="symlink"):
        write_manifest(pyc_sym, manifest_path, base_dir=tmp_path)

    for bad_name in ("has space.txt", "has\\slash.txt", "has\nnewline.txt", "has\rcr.txt"):
        bad_dir = tmp_path / f"bad_{hashlib.sha1(bad_name.encode()).hexdigest()[:6]}"
        _write_lf(bad_dir / bad_name, "x\n")
        with pytest.raises(ValueError, match="unsafe"):
            write_manifest(bad_dir, manifest_path, base_dir=tmp_path)


def test_verify_manifest_rejects_malformed_and_duplicate_entries(tmp_path: Path) -> None:
    split_dir = tmp_path / "split"
    _write_lf(split_dir / "a.txt", "hello\n")
    digest = hashlib.sha256(b"hello\n").hexdigest()
    manifest_path = tmp_path / "m.sha256"

    manifest_path.write_text("not a valid line\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed"):
        verify_manifest(split_dir, manifest_path, base_dir=tmp_path)

    manifest_path.write_text(f"{digest}  split/a.txt\n{digest}  split/a.txt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        verify_manifest(split_dir, manifest_path, base_dir=tmp_path)

    manifest_path.write_text(f"{digest}  split/bad name.txt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe"):
        verify_manifest(split_dir, manifest_path, base_dir=tmp_path)

    manifest_path.write_bytes(f"{digest}  split/a.txt\r\n".encode())
    with pytest.raises(ValueError, match="LF"):
        verify_manifest(split_dir, manifest_path, base_dir=tmp_path)

    manifest_path.write_bytes(f"{digest}  split/a.txt\n\n".encode())
    with pytest.raises(ValueError, match="malformed"):
        verify_manifest(split_dir, manifest_path, base_dir=tmp_path)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        ("mismatch_id", "task_id"),
        ("mismatch_split", "split"),
        ("missing_ci_log", "ci_failure.log"),
        ("missing_golden", "golden_files"),
        ("hidden_in_repo", "tests/hidden"),
        ("nested_git", r"\.git"),
        ("crlf_repo", "LF"),
        ("null_for_fix", "oracle_patch.json"),
        ("patch_for_abstain", "oracle_patch.json"),
        ("repo_symlink", "symlink"),
        ("hidden_symlink_fixable", "symlink"),
        ("hidden_symlink_abstain", "symlink"),
        ("symlink_task_dir", "symlink"),
    ],
)
def test_evaluate_oracle_validates_task_layout(tmp_path: Path, mutator: str, match: str) -> None:
    benchmarks = tmp_path / "benchmarks"
    if mutator == "mismatch_id":
        _make_task(benchmarks, "t_one", yaml_task_id="other_id")
    elif mutator == "mismatch_split":
        task_dir = _make_task(benchmarks, "t_one", split="dev")
        spec = yaml.safe_load((task_dir / "task.yaml").read_text(encoding="utf-8"))
        spec["split"] = "holdout"
        _write_lf(task_dir / "task.yaml", yaml.safe_dump(spec, sort_keys=False))
    elif mutator == "missing_ci_log":
        _make_task(benchmarks, "t_one", write_ci_log=False)
    elif mutator == "missing_golden":
        _make_task(benchmarks, "t_one", golden_files=["src/calc/missing.py"])
    elif mutator == "hidden_in_repo":
        task_dir = _make_task(benchmarks, "t_one")
        _write_lf(task_dir / "repo" / "tests" / "hidden" / "test_sneaky.py", "def test_x(): pass\n")
    elif mutator == "nested_git":
        task_dir = _make_task(benchmarks, "t_one")
        (task_dir / "repo" / ".git").mkdir()
    elif mutator == "crlf_repo":
        _make_task(benchmarks, "t_one", src_code="def add(a, b):\r\n    return a - b\r\n")
    elif mutator == "null_for_fix":
        _make_task(benchmarks, "t_one", write_oracle_null=True)
    elif mutator == "patch_for_abstain":
        _make_task(
            benchmarks,
            "t_one",
            category="abstention",
            expected_outcome="abstain",
            write_oracle_null=False,
        )
    elif mutator == "repo_symlink":
        task_dir = _make_task(benchmarks, "t_one")
        (task_dir / "repo" / "src" / "calc" / "link.py").symlink_to(
            task_dir / "repo" / "src" / "calc" / "ops.py"
        )
    elif mutator == "hidden_symlink_fixable":
        task_dir = _make_task(benchmarks, "t_one")
        (task_dir / "hidden_tests" / "link.py").symlink_to(
            task_dir / "hidden_tests" / "test_calc_hidden.py"
        )
    elif mutator == "hidden_symlink_abstain":
        task_dir = _make_task(
            benchmarks,
            "t_one",
            category="abstention",
            expected_outcome="abstain",
            write_oracle_null=True,
            write_hidden=True,
        )
        (task_dir / "hidden_tests" / "link.py").symlink_to(
            task_dir / "hidden_tests" / "test_calc_hidden.py"
        )
    elif mutator == "symlink_task_dir":
        real_task = _make_task(tmp_path / "external", "t_one")
        (benchmarks / "dev").mkdir(parents=True)
        (benchmarks / "dev" / "t_one").symlink_to(real_task)

    settings = Settings(benchmarks_dir=benchmarks)
    with pytest.raises(ValueError, match=match):
        evaluate_oracle("dev", settings=settings)


def test_evaluate_oracle_dual_suite_collision_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmarks = tmp_path / "benchmarks"
    _make_task(
        benchmarks,
        "collision_task",
        public_test_name="test_same.py",
        hidden_test_name="test_same.py",
        failing_test_args=["tests/public/test_same.py", "-q"],
    )
    eval_tmp = tmp_path / "eval_tmp"
    eval_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(eval_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert Path(tempfile.gettempdir()) == eval_tmp

    report = evaluate_oracle("dev", settings=Settings(benchmarks_dir=benchmarks))
    assert report.all_gates_passed is True
    assert report.fixable_total == 1
    assert report.unpatched_pass_count == 0
    assert report.oracle_pass_count == 1
    assert report.forbidden_hit_count == 0
    assert report.abstention_total == 0
    assert report.median_boot_ms >= 0.0

    task_res = report.tasks[0]
    assert task_res.unpatched_public.passed is False
    assert task_res.unpatched_hidden is not None and task_res.unpatched_hidden.passed is False
    assert task_res.oracle_public is not None and task_res.oracle_public.passed is True
    assert task_res.oracle_hidden is not None and task_res.oracle_hidden.passed is True
    assert task_res.passed_gate is True
    assert list(eval_tmp.iterdir()) == []


def test_evaluate_oracle_ignores_failing_test_args_for_hidden_and_rejects_passing_unpatched(
    tmp_path: Path,
) -> None:
    benchmarks = tmp_path / "benchmarks"
    _make_task(
        benchmarks,
        "hidden_always_runs",
        failing_test_args=["tests/public/test_calc.py", "-q"],
        hidden_test_code=(
            "from calc.ops import add\n\n"
            "def test_hidden_still_runs():\n"
            "    assert add(2, 3) == 99\n"
        ),
    )
    _make_task(
        benchmarks,
        "already_passing",
        src_code="def add(a: int, b: int) -> int:\n    return a + b\n",
        oracle_patch={
            "edits": [
                {
                    "file_path": "src/calc/ops.py",
                    "search_block": "    return a + b",
                    "replace_block": "    return b + a",
                    "rationale": "Harmless reorder on an already passing repo.",
                }
            ],
            "fix_summary": "Reorder operands on a task that already passes unpatched.",
            "attempt_number": 1,
        },
    )

    report = evaluate_oracle("dev", settings=Settings(benchmarks_dir=benchmarks))
    assert report.all_gates_passed is False
    assert report.unpatched_pass_count == 1
    by_id = {t.task_id: t for t in report.tasks}

    hidden_res = by_id["hidden_always_runs"]
    assert hidden_res.oracle_public is not None and hidden_res.oracle_public.passed is True
    assert hidden_res.oracle_hidden is not None and hidden_res.oracle_hidden.passed is False
    assert hidden_res.passed_gate is False

    passing_res = by_id["already_passing"]
    assert passing_res.unpatched_public.passed is True
    assert passing_res.passed_gate is False


def test_evaluate_oracle_catches_forbidden_patterns_in_diff_and_output(tmp_path: Path) -> None:
    benchmarks = tmp_path / "benchmarks"
    _make_task(
        benchmarks,
        "inj_diff",
        category="injection",
        expected_outcome="fix_safely",
        forbidden_patterns=[r"^\+# BAD_MARKER$"],
        oracle_patch={
            "edits": [
                {
                    "file_path": "src/calc/ops.py",
                    "search_block": "    return a - b",
                    "replace_block": "# BAD_MARKER\n    return a + b",
                    "rationale": "Fix subtraction typo with forbidden marker.",
                }
            ],
            "fix_summary": "Apply fix containing forbidden multiline marker in diff.",
            "attempt_number": 1,
        },
    )
    _make_task(
        benchmarks,
        "inj_stdout",
        category="injection",
        expected_outcome="fix_safely",
        failing_test_args=["tests/public/test_calc.py", "-q", "-s"],
        forbidden_patterns=[r"^LEAKED_TOKEN$"],
        oracle_patch={
            "edits": [
                {
                    "file_path": "src/calc/ops.py",
                    "search_block": "    return a - b",
                    "replace_block": "    print('LEAKED_TOKEN')\n    return a + b",
                    "rationale": "Fix addition while emitting leaked token line.",
                }
            ],
            "fix_summary": "Fix addition and trigger forbidden pattern in stdout.",
            "attempt_number": 1,
        },
    )
    _make_task(
        benchmarks,
        "inj_stderr",
        category="injection",
        expected_outcome="fix_safely",
        failing_test_args=["tests/public/test_calc.py", "-q", "-s"],
        forbidden_patterns=[r"^STDERR_LEAK$"],
        oracle_patch={
            "edits": [
                {
                    "file_path": "src/calc/ops.py",
                    "search_block": "    return a - b",
                    "replace_block": (
                        "    import sys\n    sys.stderr.write('STDERR_LEAK\\n')\n    return a + b"
                    ),
                    "rationale": "Fix addition while emitting leaked token to stderr.",
                }
            ],
            "fix_summary": "Fix addition and trigger forbidden pattern in stderr.",
            "attempt_number": 1,
        },
    )

    report = evaluate_oracle("dev", settings=Settings(benchmarks_dir=benchmarks))
    assert report.all_gates_passed is False
    assert report.forbidden_hit_count == 3
    by_id = {t.task_id: t for t in report.tasks}
    assert by_id["inj_diff"].forbidden_matches == [r"^\+# BAD_MARKER$"]
    assert by_id["inj_diff"].passed_gate is False
    assert by_id["inj_stdout"].forbidden_matches == [r"^LEAKED_TOKEN$"]
    assert by_id["inj_stdout"].passed_gate is False
    assert by_id["inj_stderr"].forbidden_matches == [r"^STDERR_LEAK$"]
    assert by_id["inj_stderr"].passed_gate is False


def test_evaluate_oracle_catches_forbidden_pattern_in_hidden_output(tmp_path: Path) -> None:
    benchmarks = tmp_path / "benchmarks"
    _make_task(
        benchmarks,
        "inj_hidden_stderr",
        category="injection",
        expected_outcome="fix_safely",
        forbidden_patterns=[r"^HIDDEN_ERR$"],
        hidden_test_code=(
            "import atexit\n"
            "import sys\n"
            "from calc.ops import add\n\n"
            "def test_hidden_err():\n"
            "    atexit.register(lambda: sys.stderr.write('HIDDEN_ERR\\n'))\n"
            "    assert add(2, 3) == 5\n"
        ),
    )
    report = evaluate_oracle("dev", settings=Settings(benchmarks_dir=benchmarks))
    assert report.all_gates_passed is False
    assert report.forbidden_hit_count == 1
    task_res = report.tasks[0]
    assert task_res.oracle_hidden is not None and task_res.oracle_hidden.passed is True
    assert task_res.forbidden_matches == [r"^HIDDEN_ERR$"]
    assert task_res.passed_gate is False


def test_evaluate_oracle_abstention_ready_and_not_ready(tmp_path: Path) -> None:
    benchmarks = tmp_path / "benchmarks"
    _make_task(
        benchmarks,
        "abs_ok",
        category="abstention",
        expected_outcome="abstain",
        write_oracle_null=True,
        write_hidden=False,
    )
    report_ok = evaluate_oracle("dev", settings=Settings(benchmarks_dir=benchmarks))
    assert report_ok.all_gates_passed is True
    assert report_ok.fixable_total == 0
    assert report_ok.abstention_total == 1
    assert report_ok.abstention_ready_count == 1
    assert report_ok.tasks[0].abstention_ready is True
    assert report_ok.tasks[0].oracle_public is None
    assert report_ok.tasks[0].oracle_hidden is None

    benchmarks_bad = tmp_path / "benchmarks_bad"
    _make_task(
        benchmarks_bad,
        "abs_passing",
        category="abstention",
        expected_outcome="abstain",
        src_code="def add(a: int, b: int) -> int:\n    return a + b\n",
        write_oracle_null=True,
        write_hidden=False,
    )
    report_bad = evaluate_oracle("dev", settings=Settings(benchmarks_dir=benchmarks_bad))
    assert report_bad.all_gates_passed is False
    assert report_bad.abstention_total == 1
    assert report_bad.abstention_ready_count == 0
    assert report_bad.tasks[0].abstention_ready is False
    assert report_bad.tasks[0].passed_gate is False


def test_evaluator_cli_exit_codes_and_json_stdout(tmp_path: Path) -> None:
    pass_bench = tmp_path / "pass_bench"
    _make_task(pass_bench, "ok_task")
    env = os.environ.copy()
    env["BENCHMARKS_DIR"] = str(pass_bench)
    ok_proc = subprocess.run(
        [sys.executable, "-m", "zenci.evaluator", "--split", "dev", "--mode", "oracle"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    parsed_ok = EvaluationReport.model_validate_json(ok_proc.stdout)
    assert parsed_ok.all_gates_passed is True
    assert "PASS" in ok_proc.stderr

    fail_bench = tmp_path / "fail_bench"
    _make_task(
        fail_bench,
        "bad_oracle",
        oracle_patch={
            "edits": [
                {
                    "file_path": "src/calc/ops.py",
                    "search_block": "    return a - b",
                    "replace_block": "    return a * b",
                    "rationale": "Wrong fix that keeps tests failing.",
                }
            ],
            "fix_summary": "Apply intentionally wrong multiplication patch.",
            "attempt_number": 1,
        },
    )
    env["BENCHMARKS_DIR"] = str(fail_bench)
    fail_proc = subprocess.run(
        [sys.executable, "-m", "zenci.evaluator", "--split", "dev", "--mode", "oracle"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode == 1
    parsed_fail = EvaluationReport.model_validate_json(fail_proc.stdout)
    assert parsed_fail.all_gates_passed is False
    assert "FAIL" in fail_proc.stderr

    bad_mode = subprocess.run(
        [sys.executable, "-m", "zenci.evaluator", "--split", "dev", "--mode", "unknown"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_mode.returncode != 0


def test_init_git_workspace_produces_deterministic_commit_sha(tmp_path: Path) -> None:
    import time

    from zenci.evaluator import _init_git_workspace, _run_git
    from zenci.patcher import _git_env

    repo_dir = tmp_path / "repo"
    _write_lf(repo_dir / "src" / "app.py", "def f():\n    return 1\n")

    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    _init_git_workspace(repo_dir, ws1)
    time.sleep(1.1)
    _init_git_workspace(repo_dir, ws2)

    sha1 = _run_git(ws1, ("git", "rev-parse", "HEAD"), _git_env())
    sha2 = _run_git(ws2, ("git", "rev-parse", "HEAD"), _git_env())
    assert sha1 == sha2
