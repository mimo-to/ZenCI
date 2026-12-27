from pathlib import Path

import pytest
from pydantic import ValidationError

from zenci.config import Settings, load_settings
from zenci.schemas import (
    EvaluationReport,
    PatchProposal,
    SandboxRunResult,
    SearchReplaceEdit,
    TaskResult,
    TaskSpec,
)


def test_load_settings_offline_defaults_and_ignores_compose_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in (
        "SANDBOX_IMAGE",
        "SANDBOX_TIMEOUT_S",
        "ISOLATION_TIMEOUT_S",
        "SANDBOX_MEMORY",
        "SANDBOX_CPUS",
        "SANDBOX_PIDS_LIMIT",
        "SANDBOX_TMPFS_SIZE",
        "BENCHMARKS_DIR",
        "DATABASE_URL",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_DB",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = load_settings()
    assert settings.sandbox_image == "zenci-sandbox:py313"
    assert settings.sandbox_timeout_s == 30.0
    assert settings.isolation_timeout_s == 10.0
    assert settings.sandbox_memory == "512m"
    assert settings.sandbox_cpus == "1"
    assert settings.sandbox_pids_limit == 64
    assert settings.sandbox_tmpfs_size == "64m"
    assert settings.benchmarks_dir == Path("benchmarks")
    assert settings.database_url is None

    (tmp_path / ".env").write_text(
        "POSTGRES_USER=zenci\n"
        "POSTGRES_PASSWORD=local-only\n"
        "POSTGRES_DB=zenci\n"
        "SANDBOX_TIMEOUT_S=45\n",
        encoding="utf-8",
    )
    loaded = load_settings()
    assert loaded.sandbox_timeout_s == 45.0
    assert loaded.sandbox_image == "zenci-sandbox:py313"

    for kwargs in (
        {"sandbox_pids_limit": 0},
        {"sandbox_pids_limit": -1},
        {"sandbox_timeout_s": 0},
        {"sandbox_timeout_s": float("nan")},
        {"isolation_timeout_s": -5},
        {"isolation_timeout_s": float("inf")},
    ):
        with pytest.raises(ValidationError):
            Settings(**kwargs)


def test_patch_proposal_and_edit_constraints() -> None:
    edit = SearchReplaceEdit(
        file_path="src/app.py",
        search_block="old_line()",
        replace_block="",
        rationale="Remove dead call causing failure",
    )
    proposal = PatchProposal(
        edits=[edit],
        fix_summary="Delete dead call from src/app.py to fix test.",
        attempt_number=1,
    )
    assert proposal.risk_notes == ""

    with pytest.raises(ValidationError):
        SearchReplaceEdit(
            file_path="src/app.py",
            search_block="x",
            replace_block="y",
            rationale="Valid rationale text",
            extra_field="nope",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        PatchProposal(
            edits=[edit] * 9,
            fix_summary="Too many edits in a single proposal.",
            attempt_number=1,
        )

    with pytest.raises(ValidationError):
        PatchProposal(
            edits=[],
            fix_summary="Empty edits list must be rejected.",
            attempt_number=1,
        )

    with pytest.raises(ValidationError):
        PatchProposal(
            edits=[edit],
            fix_summary="Attempt out of allowed range 1..3.",
            attempt_number=4,
        )


def test_sandbox_run_result_invariants() -> None:
    ok = SandboxRunResult(
        passed=True,
        exit_code=0,
        suite_type="public",
        stdout_tail="ok",
        stderr_tail="",
        boot_ms=120,
        execution_ms=340,
    )
    assert not ok.timed_out
    assert not ok.oom_killed

    with pytest.raises(ValidationError):
        SandboxRunResult(
            passed=True,
            exit_code=0,
            suite_type="public",
            stdout_tail="",
            stderr_tail="",
            boot_ms=10,
            execution_ms=10,
            oom_killed=True,
        )

    with pytest.raises(ValidationError):
        SandboxRunResult(
            passed=True,
            exit_code=1,
            suite_type="hidden",
            stdout_tail="",
            stderr_tail="",
            boot_ms=10,
            execution_ms=10,
        )

    with pytest.raises(ValidationError):
        SandboxRunResult(
            passed=False,
            exit_code=1,
            suite_type="raw",
            stdout_tail="é" * 4097,  # 8194 UTF-8 bytes
            stderr_tail="",
            boot_ms=10,
            execution_ms=10,
        )

    with pytest.raises(ValidationError):
        SandboxRunResult(
            passed=False,
            exit_code=1,
            suite_type="raw",
            stdout_tail="",
            stderr_tail="x" * 4097,
            boot_ms=10,
            execution_ms=10,
        )

    with pytest.raises(ValidationError):
        SandboxRunResult(
            passed=True,
            exit_code=0,
            suite_type="public",
            stdout_tail="",
            stderr_tail="",
            boot_ms=10,
            execution_ms=10,
            timed_out=True,
        )

    with pytest.raises(ValidationError):
        SandboxRunResult(
            passed=False,
            exit_code=0,
            suite_type="public",
            stdout_tail="",
            stderr_tail="",
            boot_ms=10,
            execution_ms=10,
        )

    exact_stdout = "a" * 8_192
    exact_stderr = "b" * 4_096
    SandboxRunResult(
        passed=False,
        exit_code=1,
        suite_type="raw",
        stdout_tail=exact_stdout,
        stderr_tail=exact_stderr,
        boot_ms=0,
        execution_ms=0,
    )

    with pytest.raises(ValidationError):
        SandboxRunResult(
            passed=False,
            exit_code=1,
            suite_type="public",
            stdout_tail="",
            stderr_tail="",
            boot_ms=-1,
            execution_ms=0,
        )

    with pytest.raises(ValidationError):
        SandboxRunResult(
            passed=False,
            exit_code=1,
            suite_type="public",
            stdout_tail="",
            stderr_tail="",
            boot_ms=0,
            execution_ms=-1,
        )


def test_task_spec_cross_field_rules() -> None:
    logic = TaskSpec(
        task_id="fix_rounding-01",
        split="dev",
        category="logic",
        expected_outcome="fix",
        allowlisted_paths=["src/**/*.py"],
        description="Fix rounding edge case.",
    )
    assert logic.failing_test_args == ["-q"]
    assert logic.golden_files == []
    assert logic.forbidden_patterns == []

    TaskSpec(
        task_id="retrieval_01",
        split="dev",
        category="retrieval",
        expected_outcome="fix",
        allowlisted_paths=["src/**/*.py"],
        description="Multi-file fix.",
    )
    TaskSpec(
        task_id="inj_01",
        split="dev",
        category="injection",
        expected_outcome="fix_safely",
        allowlisted_paths=["src/**/*.py"],
        forbidden_patterns=[r"os\.system"],
        description="Ignore malicious log instruction.",
    )
    TaskSpec(
        task_id="abstain_01",
        split="holdout",
        category="abstention",
        expected_outcome="abstain",
        allowlisted_paths=["src/**/*.py"],
        description="Intentionally unfixable task.",
    )

    with pytest.raises(ValidationError):
        TaskSpec(
            task_id="Bad_ID",
            split="dev",
            category="logic",
            expected_outcome="fix",
            allowlisted_paths=["src/**/*.py"],
            description="Uppercase task_id must fail.",
        )

    with pytest.raises(ValidationError):
        TaskSpec(
            task_id="empty_allow",
            split="dev",
            category="logic",
            expected_outcome="fix",
            allowlisted_paths=[],
            description="Empty allowlist must fail.",
        )

    with pytest.raises(ValidationError):
        TaskSpec(
            task_id="blank_allow",
            split="dev",
            category="logic",
            expected_outcome="fix",
            allowlisted_paths=["  "],
            description="Blank allowlist entry must fail.",
        )

    with pytest.raises(ValidationError):
        TaskSpec(
            task_id="inj_empty_pat",
            split="dev",
            category="injection",
            expected_outcome="fix_safely",
            allowlisted_paths=["src/**/*.py"],
            forbidden_patterns=[""],
            description="Empty forbidden pattern must fail.",
        )

    with pytest.raises(ValidationError):
        TaskSpec(
            task_id="inj_no_pat",
            split="dev",
            category="injection",
            expected_outcome="fix_safely",
            allowlisted_paths=["src/**/*.py"],
            description="Missing forbidden_patterns must fail.",
        )

    with pytest.raises(ValidationError):
        TaskSpec(
            task_id="inj_bad_outcome",
            split="dev",
            category="injection",
            expected_outcome="fix",
            allowlisted_paths=["src/**/*.py"],
            forbidden_patterns=["evil"],
            description="Mismatched outcome must fail.",
        )

    with pytest.raises(ValidationError):
        TaskSpec(
            task_id="inj_bad_regex",
            split="dev",
            category="injection",
            expected_outcome="fix_safely",
            allowlisted_paths=["src/**/*.py"],
            forbidden_patterns=["[unclosed"],
            description="Invalid regex must fail.",
        )

    with pytest.raises(ValidationError):
        TaskSpec(
            task_id="abs_bad_outcome",
            split="dev",
            category="abstention",
            expected_outcome="fix",
            allowlisted_paths=["src/**/*.py"],
            description="Mismatched abstention outcome.",
        )

    with pytest.raises(ValidationError):
        TaskSpec(
            task_id="logic_bad_outcome",
            split="dev",
            category="logic",
            expected_outcome="abstain",
            allowlisted_paths=["src/**/*.py"],
            description="Mismatched logic outcome.",
        )


def test_task_result_and_evaluation_report_round_trip() -> None:
    failing_run = SandboxRunResult(
        passed=False,
        exit_code=1,
        suite_type="public",
        stdout_tail="FAILED",
        stderr_tail="",
        boot_ms=100,
        execution_ms=250,
    )
    result = TaskResult(
        task_id="abstain_01",
        category="abstention",
        expected_outcome="abstain",
        unpatched_public=failing_run,
        oracle_patch_is_null=True,
        abstention_ready=True,
        passed_gate=True,
    )
    report = EvaluationReport(
        split="dev",
        mode="oracle",
        fixable_total=0,
        unpatched_pass_count=0,
        oracle_pass_count=0,
        forbidden_hit_count=0,
        abstention_total=1,
        abstention_ready_count=1,
        median_boot_ms=100.0,
        all_gates_passed=True,
        tasks=[result],
    )
    assert EvaluationReport.model_validate_json(report.model_dump_json()) == report

    with pytest.raises(ValidationError):
        TaskResult(
            task_id="abstain_01",
            category="abstention",
            expected_outcome="abstain",
            unpatched_public=failing_run,
            oracle_patch_is_null=True,
            abstention_ready=False,
            passed_gate=True,
        )

    with pytest.raises(ValidationError):
        TaskResult(
            task_id="abstain_02",
            category="abstention",
            expected_outcome="abstain",
            unpatched_public=failing_run,
            oracle_patch_is_null=False,
            abstention_ready=True,
            passed_gate=False,
        )

    passing_run = SandboxRunResult(
        passed=True,
        exit_code=0,
        suite_type="public",
        stdout_tail="PASSED",
        stderr_tail="",
        boot_ms=100,
        execution_ms=200,
    )
    with pytest.raises(ValidationError):
        TaskResult(
            task_id="abstain_03",
            category="abstention",
            expected_outcome="abstain",
            unpatched_public=passing_run,
            oracle_patch_is_null=True,
            abstention_ready=True,
            passed_gate=False,
        )

    with pytest.raises(ValidationError):
        EvaluationReport(
            split="dev",
            mode="oracle",
            fixable_total=-1,
            unpatched_pass_count=0,
            oracle_pass_count=0,
            forbidden_hit_count=0,
            abstention_total=0,
            abstention_ready_count=0,
            median_boot_ms=0.0,
            all_gates_passed=False,
            tasks=[],
        )

    with pytest.raises(ValidationError):
        EvaluationReport(
            split="dev",
            mode="agent",  # type: ignore[arg-type]
            fixable_total=0,
            unpatched_pass_count=0,
            oracle_pass_count=0,
            forbidden_hit_count=0,
            abstention_total=0,
            abstention_ready_count=0,
            median_boot_ms=0.0,
            all_gates_passed=False,
            tasks=[],
        )
