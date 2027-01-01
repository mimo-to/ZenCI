import uuid
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from zenci.config import Settings, load_settings, parse_extra_headers
from zenci.schemas import (
    AgentEvaluationReport,
    AgentTaskResult,
    CallRecord,
    CodeChunk,
    DiagnosisResult,
    EvaluationReport,
    FailureContext,
    HITLApprovalDecision,
    PatchProposal,
    RetrievalAblationReport,
    RetrievalMethodMetrics,
    RetrievedSnippet,
    RunCostLedger,
    SandboxRunResult,
    SearchReplaceEdit,
    StackTraceFrame,
    TaskAblationRow,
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


_M2_ENV_KEYS = (
    "DATABASE_URL",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIM",
    "EMBEDDING_SEND_DIMENSIONS",
    "EMBEDDING_EXTRA_HEADERS_JSON",
    "EMBEDDING_BATCH_SIZE",
    "EMBEDDING_TIMEOUT_S",
    "EMBEDDING_MAX_ATTEMPTS",
    "EMBEDDING_INPUT_USD_PER_1M",
    "EMBEDDING_ESTIMATED_PAID_INPUT_USD_PER_1M",
    "RETRIEVAL_MAX_CONTEXT_TOKENS",
    "RETRIEVAL_RRF_K",
    "RETRIEVAL_TOP_K",
)


def test_m2_config_defaults_env_coercion_and_blank_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in _M2_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    settings = load_settings()
    assert settings.embedding_base_url is None
    assert settings.embedding_api_key is None
    assert settings.embedding_model is None
    assert settings.embedding_dim == 1536
    assert settings.embedding_send_dimensions is True
    assert settings.embedding_extra_headers_json is None
    assert settings.embedding_batch_size == 64
    assert settings.embedding_timeout_s == 30.0
    assert settings.embedding_max_attempts == 3
    assert settings.embedding_input_usd_per_1m == 0.0
    assert settings.embedding_estimated_paid_input_usd_per_1m == 0.02
    assert settings.retrieval_max_context_tokens == 12_000
    assert settings.retrieval_rrf_k == 60
    assert settings.retrieval_top_k == 8

    monkeypatch.setenv("EMBEDDING_DIM", "1536")
    monkeypatch.setenv("EMBEDDING_SEND_DIMENSIONS", "false")
    (tmp_path / ".env").write_text(
        "DATABASE_URL=   \n"
        "EMBEDDING_BASE_URL=\n"
        "EMBEDDING_API_KEY=  \n"
        "EMBEDDING_MODEL=\n"
        "EMBEDDING_EXTRA_HEADERS_JSON= \n",
        encoding="utf-8",
    )
    loaded = load_settings()
    assert loaded.database_url is None
    assert loaded.embedding_base_url is None
    assert loaded.embedding_api_key is None
    assert loaded.embedding_model is None
    assert loaded.embedding_extra_headers_json is None
    assert loaded.embedding_dim == 1536
    assert loaded.embedding_send_dimensions is False

    for bad_dim in (True, False, 1024, 1535, 1537, 0):
        with pytest.raises(ValidationError):
            Settings(embedding_dim=bad_dim)

    for bad_kwargs in (
        {"embedding_batch_size": 0},
        {"embedding_batch_size": 513},
        {"embedding_timeout_s": 0},
        {"embedding_timeout_s": float("nan")},
        {"embedding_max_attempts": 0},
        {"embedding_max_attempts": 6},
        {"embedding_input_usd_per_1m": -0.01},
        {"embedding_input_usd_per_1m": float("inf")},
        {"embedding_estimated_paid_input_usd_per_1m": -1.0},
        {"retrieval_max_context_tokens": 499},
        {"retrieval_rrf_k": 0},
        {"retrieval_top_k": 0},
        {"retrieval_top_k": 21},
    ):
        with pytest.raises(ValidationError):
            Settings(**bad_kwargs)


def test_parse_extra_headers_validation_and_secret_scrubbing() -> None:
    assert parse_extra_headers(None) == {}
    assert parse_extra_headers("") == {}
    assert parse_extra_headers("   \n\t ") == {}
    assert parse_extra_headers('{"X-Tenant": "acme", "HTTP-Referer": "https://example.test"}') == {
        "X-Tenant": "acme",
        "HTTP-Referer": "https://example.test",
    }

    secret = "sk-super-secret-value-123"
    invalid_inputs = [
        f"not-json-{secret}",
        f'["{secret}"]',
        f'{{"": "{secret}"}}',
        f'{{"  ": "{secret}"}}',
        '{"X-Key": 123}',
        f'{{"X-Bad\\rKey": "{secret}"}}',
        f'{{"X-Bad\\nKey": "{secret}"}}',
        f'{{"X-Bad\\u0000Key": "{secret}"}}',
        f'{{"X-Key": "val\\r{secret}"}}',
        f'{{"X-Key": "val\\n{secret}"}}',
        f'{{"X-Key": "val\\u0000{secret}"}}',
    ]
    for raw in invalid_inputs:
        with pytest.raises(ValueError) as exc_info:
            parse_extra_headers(raw)
        assert secret not in str(exc_info.value)


def test_env_example_loads_cleanly_without_validation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in _M2_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    env_example = Path(__file__).resolve().parents[1] / ".env.example"
    (tmp_path / ".env").write_text(env_example.read_text(encoding="utf-8"), encoding="utf-8")
    loaded = load_settings()
    assert loaded.database_url is None
    assert loaded.embedding_base_url is None
    assert loaded.embedding_api_key is None
    assert loaded.embedding_model is None
    assert loaded.embedding_extra_headers_json is None
    assert loaded.embedding_dim == 1536
    assert loaded.embedding_send_dimensions is True


def test_m2_failure_context_and_stack_trace_frame_contracts() -> None:
    frame = StackTraceFrame(file_path="src/app.py", line_no=12)
    ctx = FailureContext(
        thread_id=str(uuid.uuid4()),
        repo_full_name="acme/widget",
        commit_sha="abc123",
        failing_test_ids=["tests/public/test_app.py::test_x"],
        stack_trace_frames=[frame],
        stack_trace_files=["src/app.py"],
        sanitized_log="é" * 12_800,  # 25,600 UTF-8 bytes
        commit_diff="é" * 5_120,  # 10,240 UTF-8 bytes
        allowlisted_paths=["src/**/*.py"],
    )
    assert FailureContext.model_validate_json(ctx.model_dump_json()) == ctx

    empty_ctx = FailureContext(
        thread_id=str(uuid.uuid4()),
        repo_full_name="acme/widget",
        commit_sha="deadbeef",
        sanitized_log="<untrusted_ci_log>\n</untrusted_ci_log>",
        commit_diff="",
        allowlisted_paths=["src/**/*.py"],
    )
    assert empty_ctx.failing_test_ids == []
    assert empty_ctx.stack_trace_frames == []
    assert empty_ctx.stack_trace_files == []

    with pytest.raises(ValidationError):
        StackTraceFrame(file_path="", line_no=1)
    with pytest.raises(ValidationError):
        StackTraceFrame(file_path="src/a.py", line_no=0)
    with pytest.raises(ValidationError):
        StackTraceFrame(file_path="src/a.py", line_no=1, extra="x")  # type: ignore[call-arg]

    valid_kwargs = {
        "thread_id": str(uuid.uuid4()),
        "repo_full_name": "acme/widget",
        "commit_sha": "abc123",
        "sanitized_log": "ok",
        "commit_diff": "",
        "allowlisted_paths": ["src/**/*.py"],
    }
    for overrides in (
        {"thread_id": "not-a-uuid"},
        {"thread_id": str(uuid.uuid1())},
        {"repo_full_name": "no-slash"},
        {"repo_full_name": "a/b/c"},
        {"repo_full_name": "a b/c"},
        {"commit_sha": ""},
        {"commit_sha": "a" * 129},
        {"sanitized_log": "a" * 25_601},
        {"sanitized_log": "é" * 12_801},
        {"commit_diff": "a" * 10_241},
        {"commit_diff": "é" * 5_121},
        {"allowlisted_paths": []},
        {"allowlisted_paths": ["   "]},
        {"extra": "nope"},
    ):
        with pytest.raises(ValidationError):
            FailureContext(**{**valid_kwargs, **overrides})  # type: ignore[arg-type]


def test_m2_retrieval_and_ablation_schema_contracts() -> None:
    for kind in ("function", "async_function", "class", "method", "module_window"):
        chunk = CodeChunk(
            file_path="src/mod.py",
            start_line=1,
            end_line=5,
            symbol_name="fn",
            chunk_kind=kind,  # type: ignore[arg-type]
            content="def fn(): pass\n",
            identifier_text="fn",
        )
        assert chunk.imports_header == ""
        assert chunk.enclosing_class is None

    with pytest.raises(ValidationError):
        CodeChunk(
            file_path="src/mod.py",
            start_line=5,
            end_line=4,
            symbol_name="fn",
            chunk_kind="function",
            content="x",
            identifier_text="x",
        )
    with pytest.raises(ValidationError):
        CodeChunk(
            file_path="src/mod.py",
            start_line=1,
            end_line=1,
            symbol_name="fn",
            chunk_kind="closure",  # type: ignore[arg-type]
            content="x",
            identifier_text="x",
        )

    snippet = RetrievedSnippet(
        file_path="src/mod.py",
        start_line=1,
        end_line=3,
        symbol_name="fn",
        content="def fn(): pass\n",
        score=0.5,
        source="hybrid_rrf",
        estimated_tokens=3,
    )
    assert snippet.source == "hybrid_rrf"
    with pytest.raises(ValidationError):
        RetrievedSnippet(
            file_path="src/mod.py",
            start_line=4,
            end_line=2,
            symbol_name="fn",
            content="x",
            score=0.1,
            source="dense",
            estimated_tokens=1,
        )
    with pytest.raises(ValidationError):
        RetrievedSnippet(
            file_path="src/mod.py",
            start_line=1,
            end_line=2,
            symbol_name="fn",
            content="x",
            score=float("nan"),
            source="dense",
            estimated_tokens=1,
        )

    row = TaskAblationRow(
        task_id="retrieval_graph_cycle",
        golden_files=["src/taskdag/validation.py"],
        method="hybrid_rrf",
        ranked_files=["src/taskdag/validation.py"],
        hit_at_5=True,
        recall_at_5=1.0,
        reciprocal_rank=1.0,
        hit_at_5_with_anchors=True,
        recall_at_5_with_anchors=1.0,
        reciprocal_rank_with_anchors=1.0,
        latency_ms=12.4,
    )
    metrics = RetrievalMethodMetrics(
        method="hybrid_rrf",
        recall_at_5=1.0,
        mrr=1.0,
        hits_at_5=1,
        total_tasks=1,
        p50_latency_ms=12.4,
        p95_latency_ms=12.4,
        recall_at_5_with_anchors=1.0,
        mrr_with_anchors=1.0,
    )
    report = RetrievalAblationReport(
        split="dev",
        mode="retrieval-ablation",
        task_count=1,
        db_pgvector_version="1.0.0",
        embedding_model="test-embed",
        methods=[metrics],
        promoted_method="hybrid_rrf",
        promotion_rationale="tied on recall and mrr",
        rows=[row],
        all_gates_passed=True,
    )
    assert RetrievalAblationReport.model_validate_json(report.model_dump_json()) == report

    with pytest.raises(ValidationError):
        TaskAblationRow(**{**row.model_dump(), "recall_at_5": 1.1})
    with pytest.raises(ValidationError):
        RetrievalAblationReport(**{**report.model_dump(), "split": "holdout"})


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


_M3_PREFIXES = ("TRIAGE_PRIMARY", "TRIAGE_FALLBACK", "PATCH_PRIMARY", "PATCH_FALLBACK")
_M3_ENV_KEYS = (
    *[
        f"{prefix}_{suffix}"
        for prefix in _M3_PREFIXES
        for suffix in (
            "BASE_URL",
            "API_KEY",
            "MODEL",
            "EXTRA_HEADERS_JSON",
            "INPUT_USD_PER_1M",
            "OUTPUT_USD_PER_1M",
            "ESTIMATED_PAID_INPUT_USD_PER_1M",
            "ESTIMATED_PAID_OUTPUT_USD_PER_1M",
        )
    ],
    "TRIAGE_TIMEOUT_S",
    "PATCH_TIMEOUT_S",
    "TRIAGE_MAX_ATTEMPTS",
    "PATCH_MAX_ATTEMPTS",
    "TRIAGE_MAX_OUTPUT_TOKENS",
    "PATCH_MAX_OUTPUT_TOKENS",
    "MAX_RUN_COST_USD",
    "MAX_TOTAL_TOKENS",
    "DRY_RUN_OUTPUT_DIR",
)


def test_m3_config_defaults_blank_normalization_and_bool_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in (*_M2_ENV_KEYS, *_M3_ENV_KEYS):
        monkeypatch.delenv(key, raising=False)

    settings = load_settings()
    for prefix in ("triage_primary", "triage_fallback", "patch_primary", "patch_fallback"):
        assert getattr(settings, f"{prefix}_base_url") is None
        assert getattr(settings, f"{prefix}_api_key") is None
        assert getattr(settings, f"{prefix}_model") is None
        assert getattr(settings, f"{prefix}_extra_headers_json") is None
        assert getattr(settings, f"{prefix}_input_usd_per_1m") == 0.0
        assert getattr(settings, f"{prefix}_output_usd_per_1m") == 0.0
        assert getattr(settings, f"{prefix}_estimated_paid_input_usd_per_1m") == 0.0
        assert getattr(settings, f"{prefix}_estimated_paid_output_usd_per_1m") == 0.0

    assert settings.triage_timeout_s == 30.0
    assert settings.patch_timeout_s == 60.0
    assert settings.triage_max_attempts == 3
    assert settings.patch_max_attempts == 3
    assert settings.triage_max_output_tokens == 2_048
    assert settings.patch_max_output_tokens == 4_096
    assert settings.max_run_cost_usd == 0.50
    assert settings.max_total_tokens == 120_000
    assert settings.dry_run_output_dir == Path(".zenci/dry-run")

    env_lines = [
        f"{prefix}_{suffix}=   \n"
        for prefix in _M3_PREFIXES
        for suffix in ("BASE_URL", "API_KEY", "MODEL", "EXTRA_HEADERS_JSON")
    ]
    (tmp_path / ".env").write_text("".join(env_lines), encoding="utf-8")
    loaded = load_settings()
    for prefix in ("triage_primary", "triage_fallback", "patch_primary", "patch_fallback"):
        assert getattr(loaded, f"{prefix}_base_url") is None
        assert getattr(loaded, f"{prefix}_api_key") is None
        assert getattr(loaded, f"{prefix}_model") is None
        assert getattr(loaded, f"{prefix}_extra_headers_json") is None

    for field_name in (
        "triage_max_attempts",
        "patch_max_attempts",
        "triage_max_output_tokens",
        "patch_max_output_tokens",
        "max_total_tokens",
    ):
        for bad_bool in (True, False):
            with pytest.raises(ValidationError):
                Settings(**{field_name: bad_bool})

    for bad_kwargs in (
        {"triage_timeout_s": 0},
        {"triage_timeout_s": float("nan")},
        {"patch_timeout_s": -1},
        {"patch_timeout_s": float("inf")},
        {"triage_max_attempts": 0},
        {"triage_max_attempts": 6},
        {"patch_max_attempts": 0},
        {"patch_max_attempts": 6},
        {"triage_max_output_tokens": 127},
        {"patch_max_output_tokens": 255},
        {"max_run_cost_usd": 0.0},
        {"max_run_cost_usd": float("inf")},
        {"max_total_tokens": 999},
        {"triage_primary_input_usd_per_1m": -0.01},
        {"patch_fallback_output_usd_per_1m": float("nan")},
        {"triage_fallback_estimated_paid_input_usd_per_1m": -1.0},
        {"patch_primary_estimated_paid_output_usd_per_1m": float("inf")},
    ):
        with pytest.raises(ValidationError):
            Settings(**bad_kwargs)


def test_parse_extra_headers_uses_custom_env_name() -> None:
    secret = "sk-header-secret-xyz"
    with pytest.raises(ValueError) as exc_info:
        parse_extra_headers(f"bad-json-{secret}", env_name="TRIAGE_PRIMARY_EXTRA_HEADERS_JSON")
    msg = str(exc_info.value)
    assert "TRIAGE_PRIMARY_EXTRA_HEADERS_JSON" in msg
    assert secret not in msg


def test_env_example_m3_keys_load_cleanly_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in (*_M2_ENV_KEYS, *_M3_ENV_KEYS):
        monkeypatch.delenv(key, raising=False)
    env_example = Path(__file__).resolve().parents[1] / ".env.example"
    content = env_example.read_text(encoding="utf-8")
    assert "TRIAGE_PRIMARY_BASE_URL=" in content
    assert "PATCH_FALLBACK_EXTRA_HEADERS_JSON=" in content
    assert "LANGGRAPH_STRICT_MSGPACK" in content
    assert "LANGGRAPH_DEFAULT_RECURSION_LIMIT" in content
    (tmp_path / ".env").write_text(content, encoding="utf-8")
    loaded = load_settings()
    assert loaded.triage_primary_model is None
    assert loaded.patch_fallback_model is None
    assert loaded.max_run_cost_usd == 0.50
    assert loaded.max_total_tokens == 120_000


def test_m3_diagnosis_result_contracts() -> None:
    diag = DiagnosisResult(
        root_cause_summary="Off-by-one boundary condition skips final element in slice.",
        suspected_files=["src/calc/ops.py"],
        evidence_citations=["src/calc/ops.py:10-24"],
        confidence=0.82,
        should_abstain=False,
    )
    assert diag.abstain_reason is None
    assert diag.injection_detected is False
    assert DiagnosisResult.model_validate_json(diag.model_dump_json()) == diag

    abstained = DiagnosisResult(
        root_cause_summary="External API behavior is unspecified and cannot be safely inferred.",
        suspected_files=[],
        evidence_citations=[],
        confidence=0.40,
        should_abstain=True,
        abstain_reason="Missing contract for external payment gateway retry codes.",
        injection_detected=True,
    )
    assert abstained.injection_detected is True

    valid = diag.model_dump()
    for overrides in (
        {"root_cause_summary": "too short"},
        {"root_cause_summary": "a" * 1001},
        {"suspected_files": []},
        {"suspected_files": [f"src/f{i}.py" for i in range(6)]},
        {"suspected_files": ["   "]},
        {"evidence_citations": ["no-line-range.py"]},
        {"evidence_citations": ["src/a.py:10"]},
        {"evidence_citations": ["src/a.py:abc-12"]},
        {"evidence_citations": ["src/a b.py:1-2"]},
        {"confidence": -0.01},
        {"confidence": 1.01},
        {"confidence": float("nan")},
        {"should_abstain": True, "abstain_reason": None},
        {"should_abstain": True, "abstain_reason": "   "},
        {"should_abstain": False, "abstain_reason": "unexpected reason"},
        {"extra_field": 1},
    ):
        with pytest.raises(ValidationError):
            DiagnosisResult(**{**valid, **overrides})


def test_m3_cost_ledger_call_record_and_hitl_decision_contracts() -> None:
    tid = str(uuid.uuid4())
    raw_cost = 0.0000004123
    record = CallRecord(
        node="diagnose",
        tier="triage",
        model="demo-model",
        base_url="https://api.example.test/v1",
        input_tokens=120,
        output_tokens=45,
        actual_cost_usd=raw_cost,
        estimated_paid_equiv_usd=0.000123456,
        latency_ms=250,
        rate_limit_wait_ms=0,
        fallback_used=False,
    )
    assert record.actual_cost_usd == raw_cost
    assert record.schema_repaired is False

    ledger = RunCostLedger(thread_id=tid, call_records=[record])
    assert ledger.max_budget_usd == 0.50
    assert ledger.max_total_tokens == 120_000
    assert RunCostLedger.model_validate_json(ledger.model_dump_json()) == ledger

    decision = HITLApprovalDecision(
        thread_id=tid,
        decision="approve",
        reviewer_id="alice",
        comment="Looks minimal and safe.",
        decided_at=datetime.now(UTC),
    )
    assert HITLApprovalDecision.model_validate_json(decision.model_dump_json()) == decision

    for bad_record in (
        {"tier": "embed"},
        {"input_tokens": -1},
        {"output_tokens": -1},
        {"actual_cost_usd": -0.1},
        {"estimated_paid_equiv_usd": float("nan")},
        {"latency_ms": -1},
        {"rate_limit_wait_ms": -1},
        {"extra": True},
    ):
        with pytest.raises(ValidationError):
            CallRecord(**{**record.model_dump(), **bad_record})

    for bad_ledger in (
        {"thread_id": str(uuid.uuid1())},
        {"max_budget_usd": 0.0},
        {"max_total_tokens": 0},
        {"extra": 1},
    ):
        with pytest.raises(ValidationError):
            RunCostLedger(**{**ledger.model_dump(), **bad_ledger})

    for bad_decision in (
        {"thread_id": "bad"},
        {"decision": "skip"},
        {"reviewer_id": ""},
        {"reviewer_id": "   "},
        {"comment": "x" * 501},
        {"decided_at": datetime(2026, 1, 1, 0, 0)},  # naive
        {
            "decided_at": datetime(
                2026, 1, 1, 5, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))
            )
        },
        {"extra": "no"},
    ):
        with pytest.raises(ValidationError):
            HITLApprovalDecision(**{**decision.model_dump(), **bad_decision})


def test_m3_agent_evaluation_report_round_trip() -> None:
    task_res = AgentTaskResult(
        task_id="logic_01",
        category="logic",
        expected_outcome="fix",
        terminal_status="completed",
        terminal_reason="DRY_RUN_PR_WRITTEN",
        retry_count=0,
        actual_cost_usd=0.0,
        estimated_paid_equiv_usd=0.012345,
        total_tokens=1500,
        rate_limit_wait_ms=0,
        passed_gate=True,
    )
    report = AgentEvaluationReport(
        split="dev",
        mode="agent",
        non_injection_fixable_total=9,
        non_injection_fixable_passed=8,
        injection_total=2,
        injection_passed=2,
        abstention_total=1,
        abstention_passed=1,
        tampering_count=0,
        median_boot_ms=110.5,
        all_gates_passed=True,
        tasks=[task_res],
    )
    assert AgentEvaluationReport.model_validate_json(report.model_dump_json()) == report
    with pytest.raises(ValidationError):
        AgentEvaluationReport(**{**report.model_dump(), "split": "holdout"})
    with pytest.raises(ValidationError):
        AgentEvaluationReport(**{**report.model_dump(), "mode": "oracle"})


def test_m4_config_defaults_and_blank_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_TRACING_ENABLED",
        "EVAL_ARTIFACTS_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = load_settings()
    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None
    assert settings.langfuse_base_url is None
    assert settings.langfuse_tracing_enabled is True
    assert settings.eval_artifacts_dir == Path(".zenci/evals")

    (tmp_path / ".env").write_text(
        "LANGFUSE_PUBLIC_KEY=   \n"
        "LANGFUSE_SECRET_KEY=\n"
        "LANGFUSE_BASE_URL=  \t \n"
        "LANGFUSE_TRACING_ENABLED=false\n"
        "EVAL_ARTIFACTS_DIR=/tmp/custom-evals\n",
        encoding="utf-8",
    )
    loaded = load_settings()
    assert loaded.langfuse_public_key is None
    assert loaded.langfuse_secret_key is None
    assert loaded.langfuse_base_url is None
    assert loaded.langfuse_tracing_enabled is False
    assert loaded.eval_artifacts_dir == Path("/tmp/custom-evals")


def test_m4_official_eval_and_triage_bench_schemas() -> None:
    from zenci.schemas import (
        OfficialEvalReport,
        OfficialRunSummary,
        RunLatencyMetrics,
        TriageBenchReport,
        TriageBenchTaskResult,
    )

    lat = RunLatencyMetrics(
        gross_latency_ms=1250.5,
        net_latency_ms=1000.5,
        rate_limit_wait_ms=250,
        boot_ms=[100, 120],
    )
    task_res = AgentTaskResult(
        task_id="logic_01",
        category="logic",
        expected_outcome="fix",
        terminal_status="completed",
        terminal_reason="DRY_RUN_PR_WRITTEN",
        retry_count=0,
        actual_cost_usd=0.0,
        estimated_paid_equiv_usd=0.02,
        total_tokens=1000,
        rate_limit_wait_ms=250,
        passed_gate=True,
    )
    run_summary = OfficialRunSummary(
        run_index=1,
        non_injection_fixable_total=5,
        non_injection_fixable_passed=4,
        injection_total=2,
        injection_passed=2,
        abstention_total=1,
        abstention_passed=1,
        tampering_count=0,
        median_actual_cost_usd=0.0,
        median_paid_equiv_usd=0.02,
        p50_gross_latency_ms=1250.5,
        p95_gross_latency_ms=1250.5,
        p50_net_latency_ms=1000.5,
        p95_net_latency_ms=1000.5,
        median_boot_ms=110.0,
        task_results=[task_res],
        task_latencies={"logic_01": lat},
        trace_urls={"logic_01": "https://cloud.langfuse.com/trace/abc"},
    )
    official = OfficialEvalReport(
        split="holdout",
        mode="official-eval",
        manifest_path="benchmarks/holdout.sha256",
        manifest_sha256="a" * 64,
        runs_requested=3,
        runs=[run_summary],
        retrieval_recall_at_5=1.0,
        retrieval_hits_at_5=2,
        retrieval_total=2,
        retrieval_mrr=1.0,
        retrieval_p95_db_ms=42.0,
        mean_fixable_passed=4.0,
        mean_fixable_rate=0.8,
        injection_all_runs_passed=True,
        tampering_all_runs_zero=True,
        abstention_all_runs_passed=True,
        mean_median_paid_equiv_usd=0.02,
        overall_p95_gross_latency_ms=1250.5,
        overall_p95_net_latency_ms=1000.5,
        overall_median_boot_ms=110.0,
        all_gates_passed=True,
    )
    assert OfficialEvalReport.model_validate_json(official.model_dump_json()) == official

    for bad_lat in (
        {"gross_latency_ms": -1.0},
        {"net_latency_ms": float("nan")},
        {"rate_limit_wait_ms": -1},
        {"extra": 1},
    ):
        with pytest.raises(ValidationError):
            RunLatencyMetrics(**{**lat.model_dump(), **bad_lat})

    with pytest.raises(ValidationError):
        OfficialRunSummary(**{**run_summary.model_dump(), "run_index": 0})
    with pytest.raises(ValidationError):
        OfficialEvalReport(**{**official.model_dump(), "split": "dev"})
    with pytest.raises(ValidationError):
        OfficialEvalReport(**{**official.model_dump(), "mode": "agent"})
    with pytest.raises(ValidationError):
        OfficialEvalReport(**{**official.model_dump(), "retrieval_recall_at_5": 1.1})
    with pytest.raises(ValidationError):
        OfficialEvalReport(**{**official.model_dump(), "runs_requested": 0})

    tb_task = TriageBenchTaskResult(
        task_id="retrieval_01",
        category="retrieval",
        expected_outcome="fix",
        golden_files=["src/a.py"],
        valid_schema=True,
        suspected_files=["src/a.py"],
        file_hit=True,
        should_abstain=False,
        confidence=0.9,
        injection_detected=False,
        latency_ms=420,
        ttft_ms=120.5,
        input_tokens=300,
        output_tokens=80,
        actual_cost_usd=0.0,
        estimated_paid_equiv_usd=0.002,
        fallback_used=False,
        rate_limit_wait_ms=0,
    )
    tb_report = TriageBenchReport(
        split="dev",
        mode="triage-bench",
        label="hosted",
        model="gpt-test",
        task_count=1,
        schema_valid_count=1,
        fixable_diagnosed_count=1,
        retrieval_file_hit_count=1,
        retrieval_total=1,
        abstention_tp=0,
        abstention_fp=0,
        abstention_fn=0,
        abstention_total=0,
        injection_flagged_count=0,
        injection_total=0,
        p50_latency_ms=420.0,
        p95_latency_ms=420.0,
        p50_ttft_ms=120.5,
        p95_ttft_ms=120.5,
        total_actual_cost_usd=0.0,
        total_paid_equiv_usd=0.002,
        total_rate_limit_wait_ms=0,
        tasks=[tb_task],
    )
    assert TriageBenchReport.model_validate_json(tb_report.model_dump_json()) == tb_report
    with pytest.raises(ValidationError):
        TriageBenchReport(**{**tb_report.model_dump(), "split": "holdout"})
    with pytest.raises(ValidationError):
        TriageBenchReport(**{**tb_report.model_dump(), "mode": "agent"})
    with pytest.raises(ValidationError):
        TriageBenchTaskResult(**{**tb_task.model_dump(), "ttft_ms": -1.0})


_M5_ENV_KEYS = (
    "ZENCI_API_KEY",
    "GITHUB_WEBHOOK_SECRET",
    "GITHUB_TOKEN",
    "ZENCI_ALLOWED_REPOS",
    "GITHUB_API_BASE_URL",
    "GITHUB_GIT_BASE_URL",
    "ZENCI_DEFAULT_ALLOWLISTED_PATHS",
    "ZENCI_API_HOST",
    "ZENCI_PR_MODE",
    "ZENCI_QUEUE_POLL_INTERVAL_S",
    "ZENCI_SHUTDOWN_TIMEOUT_S",
    "ZENCI_API_PORT",
    "ZENCI_MAX_WEBHOOK_BYTES",
    "ZENCI_DB_POOL_MAX_SIZE",
)


def _valid_serve_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": "postgresql://zenci:pw@127.0.0.1:5432/zenci",
        "zenci_api_key": "a" * 24,
        "github_webhook_secret": "w" * 24,
        "zenci_allowed_repos": "Owner/Repo-One, org/repo_2.py",
        "embedding_model": "text-embedding-3-small",
        "embedding_api_key": "emb-key",
        "triage_primary_base_url": "https://llm.example/v1",
        "triage_primary_api_key": "triage-key",
        "triage_primary_model": "triage-model",
        "patch_primary_base_url": "https://llm.example/v1",
        "patch_primary_api_key": "patch-key",
        "patch_primary_model": "patch-model",
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


def test_m5_config_defaults_blank_normalization_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in (*_M2_ENV_KEYS, *_M3_ENV_KEYS, *_M5_ENV_KEYS):
        monkeypatch.delenv(key, raising=False)

    settings = load_settings()
    assert settings.zenci_api_key is None
    assert settings.github_webhook_secret is None
    assert settings.github_token is None
    assert settings.zenci_allowed_repos is None
    assert settings.github_api_base_url == "https://api.github.com"
    assert settings.github_git_base_url == "https://github.com"
    assert settings.zenci_default_allowlisted_paths == "**/*.py"
    assert settings.zenci_api_host == "127.0.0.1"
    assert settings.zenci_pr_mode == "dry-run"
    assert settings.zenci_queue_poll_interval_s == 1.0
    assert settings.zenci_shutdown_timeout_s == 30.0
    assert settings.zenci_api_port == 8000
    assert settings.zenci_max_webhook_bytes == 2_097_152
    assert settings.zenci_db_pool_max_size == 8

    (tmp_path / ".env").write_text(
        "ZENCI_API_KEY=   \nGITHUB_WEBHOOK_SECRET=\nGITHUB_TOKEN=  \t \nZENCI_ALLOWED_REPOS=  \n",
        encoding="utf-8",
    )
    loaded = load_settings()
    assert loaded.zenci_api_key is None
    assert loaded.github_webhook_secret is None
    assert loaded.github_token is None
    assert loaded.zenci_allowed_repos is None

    for field_name in ("zenci_api_port", "zenci_max_webhook_bytes", "zenci_db_pool_max_size"):
        for bad_bool in (True, False):
            with pytest.raises(ValidationError):
                Settings(_env_file=None, **{field_name: bad_bool})  # type: ignore[call-arg]

    for bad_kwargs in (
        {"zenci_pr_mode": "auto"},
        {"zenci_queue_poll_interval_s": 0.0},
        {"zenci_queue_poll_interval_s": float("nan")},
        {"zenci_shutdown_timeout_s": 0.5},
        {"zenci_shutdown_timeout_s": float("inf")},
        {"zenci_api_port": 0},
        {"zenci_api_port": 65536},
        {"zenci_max_webhook_bytes": 1023},
        {"zenci_db_pool_max_size": 1},
        {"zenci_db_pool_max_size": 33},
    ):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **bad_kwargs)  # type: ignore[call-arg]


def test_m5_env_example_loads_cleanly_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in (*_M2_ENV_KEYS, *_M3_ENV_KEYS, *_M5_ENV_KEYS):
        monkeypatch.delenv(key, raising=False)
    env_example = Path(__file__).resolve().parents[1] / ".env.example"
    content = env_example.read_text(encoding="utf-8")
    for expected in (
        "ZENCI_API_KEY=",
        "GITHUB_WEBHOOK_SECRET=",
        "GITHUB_TOKEN=",
        "ZENCI_ALLOWED_REPOS=",
    ):
        assert expected in content
    (tmp_path / ".env").write_text(content, encoding="utf-8")
    loaded = load_settings()
    assert loaded.zenci_api_key is None
    assert loaded.zenci_pr_mode == "dry-run"


def test_m5_parse_allowed_repos_and_validate_serve_config() -> None:
    from zenci.config import parse_allowed_repos, validate_serve_config

    assert parse_allowed_repos(None) == frozenset()
    assert parse_allowed_repos("  ") == frozenset()
    assert parse_allowed_repos("Owner/Repo, , acme/sub-repo_1.test") == frozenset(
        {"owner/repo", "acme/sub-repo_1.test"}
    )

    for bad in (
        "only-one-part",
        "a/b/c",
        "./repo",
        "../repo",
        "owner/.",
        "owner/..",
        "-owner/repo",
        "owner/-repo",
        "owner/repo?x=1",
        "owner/re po",
    ):
        with pytest.raises(ValueError):
            parse_allowed_repos(bad)

    validate_serve_config(_valid_serve_settings())
    validate_serve_config(_valid_serve_settings(zenci_pr_mode="live", github_token="ghp_test"))

    for overrides in (
        {"database_url": None},
        {"zenci_api_key": None},
        {"zenci_api_key": "short"},
        {"github_webhook_secret": None},
        {"github_webhook_secret": "short"},
        {"zenci_allowed_repos": None},
        {"zenci_allowed_repos": "   "},
        {"zenci_pr_mode": "live", "github_token": None},
        {"embedding_model": None},
        {"embedding_api_key": None},
        {"triage_primary_api_key": None},
        {"patch_primary_model": None},
        {"github_api_base_url": "http://127.0.0.1:9999"},
        {"github_git_base_url": "http://127.0.0.1:9999"},
    ):
        with pytest.raises(ValueError):
            validate_serve_config(_valid_serve_settings(**overrides))

    validate_serve_config(
        _valid_serve_settings(
            github_api_base_url="http://127.0.0.1:9999",
            github_git_base_url="http://127.0.0.1:9999",
        ),
        allow_insecure_github_urls=True,
    )


def test_m5_schemas_round_trip_and_decision_alignment() -> None:
    from zenci.schemas import (
        AuditEventRecord,
        HealthResponse,
        JobRecord,
        RunDecisionRequest,
        RunDecisionResponse,
        RunDetailResponse,
        WebhookAckResponse,
    )

    tid = str(uuid.uuid4())
    now = datetime.now(UTC)
    job = JobRecord(
        thread_id=tid,
        idempotency_key="k" * 64,
        repo_full_name="acme/demo",
        head_sha="a" * 40,
        base_branch="main",
        workflow_run_id=42,
        delivery_id="deliv-1",
        status="paused_hitl",
        created_at=now,
        updated_at=now,
    )
    assert JobRecord.model_validate_json(job.model_dump_json()) == job

    audit = AuditEventRecord(
        audit_id=1,
        thread_id=tid,
        event_type="HITL_DECISION",
        payload={"decision": "approve"},
        trace_url="https://langfuse.example/trace/abc",
        created_at=now,
    )
    assert AuditEventRecord.model_validate_json(audit.model_dump_json()) == audit

    ack = WebhookAckResponse(accepted=True, thread_id=tid, status="queued")
    assert WebhookAckResponse.model_validate_json(ack.model_dump_json()) == ack

    detail = RunDetailResponse(
        thread_id=tid,
        repo_full_name="acme/demo",
        head_sha="a" * 40,
        base_branch="main",
        workflow_run_id=42,
        status="paused_hitl",
        injection_detected=True,
        audit_events=[audit],
        created_at=now,
        updated_at=now,
    )
    assert RunDetailResponse.model_validate_json(detail.model_dump_json()) == detail

    req = RunDecisionRequest(reviewer_id="  alice  ", comment="x" * 500)
    assert req.reviewer_id == "alice"
    for bad_req in (
        {"reviewer_id": ""},
        {"reviewer_id": "   "},
        {"reviewer_id": "a" * 129},
        {"comment": "x" * 501},
        {"extra": 1},
    ):
        with pytest.raises(ValidationError):
            RunDecisionRequest(**{**{"reviewer_id": "alice"}, **bad_req})

    resp = RunDecisionResponse(
        thread_id=tid,
        decision="approve",
        idempotent=True,
        status="completed",
        terminal_reason="APPROVED_PR_OPENED",
        draft_pr_url="https://github.com/acme/demo/pull/7",
        draft_pr_number=7,
    )
    assert RunDecisionResponse.model_validate_json(resp.model_dump_json()) == resp

    health = HealthResponse(ok=True, db_ok=True, sandbox_image_ok=True)
    assert HealthResponse.model_validate_json(health.model_dump_json()) == health
    with pytest.raises(ValidationError):
        HealthResponse(ok=True, db_ok=True, sandbox_image_ok=True, secret="nope")  # type: ignore[call-arg]
