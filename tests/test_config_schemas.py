import uuid
from pathlib import Path

import pytest
from pydantic import ValidationError

from zenci.config import Settings, load_settings, parse_extra_headers
from zenci.schemas import (
    CodeChunk,
    EvaluationReport,
    FailureContext,
    PatchProposal,
    RetrievalAblationReport,
    RetrievalMethodMetrics,
    RetrievedSnippet,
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
