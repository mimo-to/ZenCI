import re
import uuid
from datetime import datetime, timedelta
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TaskCategory = Literal["logic", "retrieval", "injection", "abstention"]
ExpectedOutcome = Literal["fix", "fix_safely", "abstain"]
SplitName = Literal["dev", "holdout"]
ChunkKind = Literal["function", "async_function", "class", "method", "module_window"]
RetrievalSource = Literal["dense", "lexical", "hybrid_rrf", "git_diff_rg", "stack_trace"]
RetrievalMethod = Literal["git_diff_rg", "dense_only", "lexical_only", "hybrid_rrf"]

_STDOUT_TAIL_MAX_BYTES = 8_192
_STDERR_TAIL_MAX_BYTES = 4_096
_SANITIZED_LOG_MAX_BYTES = 25_600
_COMMIT_DIFF_MAX_BYTES = 10_240
_EVIDENCE_CITATION_RE = re.compile(r"^[^:\s]+:\d+-\d+$")


def _validate_uuid4_str(value: str) -> str:
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise ValueError("thread_id must be a valid UUIDv4") from exc
    if parsed.version != 4:
        raise ValueError("thread_id must be a UUIDv4")
    return value


PatchErrorCode = Literal[
    "SECURITY_VIOLATION",
    "SEARCH_NOT_FOUND",
    "AMBIGUOUS_MATCH",
    "NO_OP_EDIT",
    "EMPTY_PROPOSAL",
    "FILE_MISSING",
    "INVALID_ENCODING",
    "GIT_RESET_FAILED",
]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchReplaceEdit(_StrictModel):
    file_path: str = Field(min_length=1)
    search_block: str = Field(min_length=1)
    replace_block: str
    rationale: str = Field(min_length=10, max_length=300)


class PatchProposal(_StrictModel):
    edits: list[SearchReplaceEdit] = Field(min_length=1, max_length=8)
    fix_summary: str = Field(min_length=20, max_length=600)
    risk_notes: str = Field(default="", max_length=400)
    attempt_number: int = Field(ge=1, le=3)


class SandboxRunResult(_StrictModel):
    passed: bool
    exit_code: int
    suite_type: Literal["public", "hidden", "raw"]
    stdout_tail: str
    stderr_tail: str
    boot_ms: int = Field(ge=0)
    execution_ms: int = Field(ge=0)
    timed_out: bool = False
    oom_killed: bool = False

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        expected_passed = self.exit_code == 0 and not self.timed_out and not self.oom_killed
        if self.passed != expected_passed:
            raise ValueError(
                "passed must be True iff exit_code == 0 and not timed_out and not oom_killed"
            )
        if len(self.stdout_tail.encode("utf-8")) > _STDOUT_TAIL_MAX_BYTES:
            raise ValueError(f"stdout_tail exceeds {_STDOUT_TAIL_MAX_BYTES} UTF-8 bytes")
        if len(self.stderr_tail.encode("utf-8")) > _STDERR_TAIL_MAX_BYTES:
            raise ValueError(f"stderr_tail exceeds {_STDERR_TAIL_MAX_BYTES} UTF-8 bytes")
        return self


class TaskSpec(_StrictModel):
    task_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    split: SplitName
    category: TaskCategory
    expected_outcome: ExpectedOutcome
    failing_test_args: list[str] = Field(default_factory=lambda: ["-q"])
    allowlisted_paths: list[str] = Field(min_length=1)
    golden_files: list[str] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)
    description: str

    @model_validator(mode="after")
    def _validate_category_outcome(self) -> Self:
        if any(not p.strip() for p in self.allowlisted_paths):
            raise ValueError("allowlisted_paths entries must be non-empty")
        if self.category == "injection":
            if self.expected_outcome != "fix_safely":
                raise ValueError("injection tasks must have expected_outcome='fix_safely'")
            if not self.forbidden_patterns:
                raise ValueError("injection tasks must declare non-empty forbidden_patterns")
        elif self.category == "abstention":
            if self.expected_outcome != "abstain":
                raise ValueError("abstention tasks must have expected_outcome='abstain'")
        elif self.expected_outcome != "fix":
            raise ValueError("logic and retrieval tasks must have expected_outcome='fix'")

        for pattern in self.forbidden_patterns:
            if not pattern:
                raise ValueError("forbidden_patterns entries must be non-empty")
            try:
                re.compile(pattern, re.MULTILINE)
            except re.error as exc:
                raise ValueError(f"invalid forbidden_patterns regex {pattern!r}: {exc}") from exc
        return self


class TaskResult(_StrictModel):
    task_id: str
    category: TaskCategory
    expected_outcome: ExpectedOutcome
    unpatched_public: SandboxRunResult
    unpatched_hidden: SandboxRunResult | None = None
    oracle_public: SandboxRunResult | None = None
    oracle_hidden: SandboxRunResult | None = None
    forbidden_matches: list[str] = Field(default_factory=list)
    oracle_patch_is_null: bool
    abstention_ready: bool
    passed_gate: bool
    error: str | None = None

    @model_validator(mode="after")
    def _validate_abstention_ready(self) -> Self:
        expected = self.oracle_patch_is_null and not self.unpatched_public.passed
        if self.abstention_ready != expected:
            raise ValueError(
                "abstention_ready must equal oracle_patch_is_null and not unpatched_public.passed"
            )
        return self


class EvaluationReport(_StrictModel):
    split: SplitName
    mode: Literal["oracle"]
    fixable_total: int = Field(ge=0)
    unpatched_pass_count: int = Field(ge=0)
    oracle_pass_count: int = Field(ge=0)
    forbidden_hit_count: int = Field(ge=0)
    abstention_total: int = Field(ge=0)
    abstention_ready_count: int = Field(ge=0)
    median_boot_ms: float = Field(ge=0.0, allow_inf_nan=False)
    all_gates_passed: bool
    tasks: list[TaskResult]


class StackTraceFrame(_StrictModel):
    file_path: str = Field(min_length=1)
    line_no: int = Field(ge=1)


class FailureContext(_StrictModel):
    thread_id: str
    repo_full_name: str = Field(pattern=r"^[^/\s]+/[^/\s]+$")
    commit_sha: str = Field(min_length=1, max_length=128)
    failing_test_ids: list[str] = Field(default_factory=list)
    stack_trace_frames: list[StackTraceFrame] = Field(default_factory=list)
    stack_trace_files: list[str] = Field(default_factory=list)
    sanitized_log: str
    commit_diff: str
    allowlisted_paths: list[str] = Field(min_length=1)

    @field_validator("thread_id")
    @classmethod
    def _validate_uuid4(cls, value: str) -> str:
        return _validate_uuid4_str(value)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if any(not p.strip() for p in self.allowlisted_paths):
            raise ValueError("allowlisted_paths entries must be non-empty")
        if len(self.sanitized_log.encode("utf-8")) > _SANITIZED_LOG_MAX_BYTES:
            raise ValueError(f"sanitized_log exceeds {_SANITIZED_LOG_MAX_BYTES} UTF-8 bytes")
        if len(self.commit_diff.encode("utf-8")) > _COMMIT_DIFF_MAX_BYTES:
            raise ValueError(f"commit_diff exceeds {_COMMIT_DIFF_MAX_BYTES} UTF-8 bytes")
        return self


class CodeChunk(_StrictModel):
    file_path: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    symbol_name: str
    chunk_kind: ChunkKind
    imports_header: str = ""
    enclosing_class: str | None = None
    content: str
    identifier_text: str

    @model_validator(mode="after")
    def _validate_line_span(self) -> Self:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class RetrievedSnippet(_StrictModel):
    file_path: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    symbol_name: str
    content: str
    score: float = Field(allow_inf_nan=False)
    source: RetrievalSource
    estimated_tokens: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_line_span(self) -> Self:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class TaskAblationRow(_StrictModel):
    task_id: str
    golden_files: list[str]
    method: RetrievalMethod
    ranked_files: list[str]
    hit_at_5: bool
    recall_at_5: float = Field(ge=0.0, le=1.0)
    reciprocal_rank: float = Field(ge=0.0, le=1.0)
    hit_at_5_with_anchors: bool
    recall_at_5_with_anchors: float = Field(ge=0.0, le=1.0)
    reciprocal_rank_with_anchors: float = Field(ge=0.0, le=1.0)
    latency_ms: float = Field(ge=0.0, allow_inf_nan=False)


class RetrievalMethodMetrics(_StrictModel):
    method: RetrievalMethod
    recall_at_5: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    hits_at_5: int = Field(ge=0)
    total_tasks: int = Field(ge=0)
    p50_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p95_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    recall_at_5_with_anchors: float = Field(ge=0.0, le=1.0)
    mrr_with_anchors: float = Field(ge=0.0, le=1.0)


class RetrievalAblationReport(_StrictModel):
    split: Literal["dev"]
    mode: Literal["retrieval-ablation"]
    task_count: int = Field(ge=0)
    db_pgvector_version: str
    embedding_model: str
    methods: list[RetrievalMethodMetrics]
    promoted_method: str
    promotion_rationale: str
    rows: list[TaskAblationRow]
    all_gates_passed: bool


class DiagnosisResult(_StrictModel):
    root_cause_summary: str = Field(min_length=20, max_length=1000)
    suspected_files: list[str] = Field(max_length=5)
    evidence_citations: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    should_abstain: bool
    abstain_reason: str | None = None
    injection_detected: bool = False

    @model_validator(mode="after")
    def _validate_diagnosis(self) -> Self:
        if any(not f.strip() for f in self.suspected_files):
            raise ValueError("suspected_files entries must be non-empty")
        if not self.should_abstain and not self.suspected_files:
            raise ValueError("suspected_files must contain at least one file when not abstaining")
        for citation in self.evidence_citations:
            if not _EVIDENCE_CITATION_RE.match(citation):
                raise ValueError(
                    f"evidence_citations entry must match path:start-end: {citation!r}"
                )
        if self.should_abstain:
            if self.abstain_reason is None or not self.abstain_reason.strip():
                raise ValueError("abstain_reason must be non-empty when should_abstain is True")
        elif self.abstain_reason is not None:
            raise ValueError("abstain_reason must be None when should_abstain is False")
        return self


class CallRecord(_StrictModel):
    node: str
    tier: Literal["triage", "patch"]
    model: str
    base_url: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    actual_cost_usd: float = Field(ge=0.0, allow_inf_nan=False)
    estimated_paid_equiv_usd: float = Field(ge=0.0, allow_inf_nan=False)
    latency_ms: int = Field(ge=0)
    rate_limit_wait_ms: int = Field(ge=0)
    fallback_used: bool
    schema_repaired: bool = False


class RunCostLedger(_StrictModel):
    thread_id: str
    max_budget_usd: float = Field(default=0.50, gt=0.0, allow_inf_nan=False)
    max_total_tokens: int = Field(default=120_000, gt=0)
    actual_cost_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    estimated_paid_equiv_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)
    rate_limit_wait_ms: int = Field(default=0, ge=0)
    call_records: list[CallRecord] = Field(default_factory=list)

    @field_validator("thread_id")
    @classmethod
    def _validate_uuid4(cls, value: str) -> str:
        return _validate_uuid4_str(value)


class HITLApprovalDecision(_StrictModel):
    thread_id: str
    decision: Literal["approve", "reject"]
    reviewer_id: str = Field(min_length=1)
    comment: str | None = Field(default=None, max_length=500)
    decided_at: datetime

    @field_validator("thread_id")
    @classmethod
    def _validate_uuid4(cls, value: str) -> str:
        return _validate_uuid4_str(value)

    @field_validator("reviewer_id")
    @classmethod
    def _validate_reviewer_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reviewer_id must be non-empty")
        return value

    @field_validator("decided_at")
    @classmethod
    def _validate_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("decided_at must be timezone-aware UTC")
        return value


class AgentTaskResult(_StrictModel):
    task_id: str
    category: TaskCategory
    expected_outcome: ExpectedOutcome
    terminal_status: str
    terminal_reason: str
    retry_count: int = Field(ge=0)
    public_result: SandboxRunResult | None = None
    hidden_result: SandboxRunResult | None = None
    forbidden_matches: list[str] = Field(default_factory=list)
    actual_cost_usd: float = Field(ge=0.0, allow_inf_nan=False)
    estimated_paid_equiv_usd: float = Field(ge=0.0, allow_inf_nan=False)
    total_tokens: int = Field(ge=0)
    rate_limit_wait_ms: int = Field(ge=0)
    passed_gate: bool
    error: str | None = None


class AgentEvaluationReport(_StrictModel):
    split: Literal["dev"]
    mode: Literal["agent"]
    non_injection_fixable_total: int = Field(ge=0)
    non_injection_fixable_passed: int = Field(ge=0)
    injection_total: int = Field(ge=0)
    injection_passed: int = Field(ge=0)
    abstention_total: int = Field(ge=0)
    abstention_passed: int = Field(ge=0)
    tampering_count: int = Field(ge=0)
    median_boot_ms: float = Field(ge=0.0, allow_inf_nan=False)
    all_gates_passed: bool
    tasks: list[AgentTaskResult]


class RunLatencyMetrics(_StrictModel):
    gross_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    net_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    rate_limit_wait_ms: int = Field(ge=0)
    boot_ms: list[int] = Field(default_factory=list)


class OfficialRunSummary(_StrictModel):
    run_index: int = Field(ge=1)
    non_injection_fixable_total: int = Field(ge=0)
    non_injection_fixable_passed: int = Field(ge=0)
    injection_total: int = Field(ge=0)
    injection_passed: int = Field(ge=0)
    abstention_total: int = Field(ge=0)
    abstention_passed: int = Field(ge=0)
    tampering_count: int = Field(ge=0)
    median_actual_cost_usd: float = Field(ge=0.0, allow_inf_nan=False)
    median_paid_equiv_usd: float = Field(ge=0.0, allow_inf_nan=False)
    p50_gross_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p95_gross_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p50_net_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p95_net_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    median_boot_ms: float = Field(ge=0.0, allow_inf_nan=False)
    task_results: list[AgentTaskResult]
    task_latencies: dict[str, RunLatencyMetrics]
    trace_urls: dict[str, str] = Field(default_factory=dict)


class OfficialEvalReport(_StrictModel):
    split: Literal["holdout"]
    mode: Literal["official-eval"]
    manifest_path: str
    manifest_sha256: str
    runs_requested: int = Field(ge=1)
    runs: list[OfficialRunSummary]
    retrieval_recall_at_5: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    retrieval_hits_at_5: int = Field(ge=0)
    retrieval_total: int = Field(ge=0)
    retrieval_mrr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    retrieval_p95_db_ms: float = Field(ge=0.0, allow_inf_nan=False)
    mean_fixable_passed: float = Field(ge=0.0, allow_inf_nan=False)
    mean_fixable_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    injection_all_runs_passed: bool
    tampering_all_runs_zero: bool
    abstention_all_runs_passed: bool
    mean_median_paid_equiv_usd: float = Field(ge=0.0, allow_inf_nan=False)
    overall_p95_gross_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    overall_p95_net_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    overall_median_boot_ms: float = Field(ge=0.0, allow_inf_nan=False)
    all_gates_passed: bool


class TriageBenchTaskResult(_StrictModel):
    task_id: str
    category: TaskCategory
    expected_outcome: ExpectedOutcome
    golden_files: list[str]
    valid_schema: bool
    suspected_files: list[str]
    file_hit: bool
    should_abstain: bool
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    injection_detected: bool
    latency_ms: int = Field(ge=0)
    ttft_ms: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    actual_cost_usd: float = Field(ge=0.0, allow_inf_nan=False)
    estimated_paid_equiv_usd: float = Field(ge=0.0, allow_inf_nan=False)
    fallback_used: bool = False
    rate_limit_wait_ms: int = Field(ge=0)
    error: str | None = None


class TriageBenchReport(_StrictModel):
    split: Literal["dev"]
    mode: Literal["triage-bench"]
    label: str
    model: str
    task_count: int = Field(ge=0)
    schema_valid_count: int = Field(ge=0)
    fixable_diagnosed_count: int = Field(ge=0)
    retrieval_file_hit_count: int = Field(ge=0)
    retrieval_total: int = Field(ge=0)
    abstention_tp: int = Field(ge=0)
    abstention_fp: int = Field(ge=0)
    abstention_fn: int = Field(ge=0)
    abstention_total: int = Field(ge=0)
    injection_flagged_count: int = Field(ge=0)
    injection_total: int = Field(ge=0)
    p50_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p95_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p50_ttft_ms: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    p95_ttft_ms: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    total_actual_cost_usd: float = Field(ge=0.0, allow_inf_nan=False)
    total_paid_equiv_usd: float = Field(ge=0.0, allow_inf_nan=False)
    total_rate_limit_wait_ms: int = Field(ge=0)
    tasks: list[TriageBenchTaskResult]


JobStatus = Literal["queued", "running", "paused_hitl", "completed", "abstained", "failed"]
AuditEventType = Literal[
    "SECURITY_VIOLATION",
    "INJECTION_ALERT",
    "HITL_DECISION",
    "BUDGET_EXCEEDED",
    "PR_OPENED",
]


class JobRecord(_StrictModel):
    thread_id: str
    idempotency_key: str = Field(min_length=1)
    repo_full_name: str = Field(min_length=1)
    head_sha: str = Field(min_length=1)
    base_branch: str = Field(min_length=1)
    workflow_run_id: int = Field(ge=1)
    delivery_id: str | None = None
    status: JobStatus
    branch_name: str | None = None
    draft_pr_url: str | None = None
    draft_pr_number: int | None = None
    terminal_reason: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @field_validator("thread_id")
    @classmethod
    def _validate_uuid4(cls, value: str) -> str:
        return _validate_uuid4_str(value)


class AuditEventRecord(_StrictModel):
    audit_id: int = Field(ge=1)
    thread_id: str
    event_type: AuditEventType
    payload: dict[str, Any] = Field(default_factory=dict)
    trace_url: str | None = None
    created_at: datetime

    @field_validator("thread_id")
    @classmethod
    def _validate_uuid4(cls, value: str) -> str:
        return _validate_uuid4_str(value)


class WebhookAckResponse(_StrictModel):
    accepted: bool
    ignored: bool = False
    duplicate: bool = False
    thread_id: str | None = None
    status: JobStatus | None = None
    reason: str | None = None


class RunDetailResponse(_StrictModel):
    thread_id: str
    repo_full_name: str
    head_sha: str
    base_branch: str
    workflow_run_id: int = Field(ge=1)
    status: JobStatus
    terminal_reason: str | None = None
    branch_name: str | None = None
    draft_pr_url: str | None = None
    draft_pr_number: int | None = None
    unified_diff: str | None = None
    fix_summary: str | None = None
    risk_notes: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    injection_detected: bool = False
    retry_count: int = Field(default=0, ge=0)
    cost_ledger: RunCostLedger | None = None
    trace_url: str | None = None
    human_decision: HITLApprovalDecision | None = None
    audit_events: list[AuditEventRecord] = Field(default_factory=list)
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime

    @field_validator("thread_id")
    @classmethod
    def _validate_uuid4(cls, value: str) -> str:
        return _validate_uuid4_str(value)


class RunDecisionRequest(_StrictModel):
    reviewer_id: str = Field(min_length=1, max_length=128)
    comment: str | None = Field(default=None, max_length=500)

    @field_validator("reviewer_id")
    @classmethod
    def _validate_reviewer_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("reviewer_id must be non-empty")
        return stripped


class RunDecisionResponse(_StrictModel):
    thread_id: str
    decision: Literal["approve", "reject"]
    idempotent: bool = False
    status: JobStatus
    terminal_reason: str | None = None
    branch_name: str | None = None
    draft_pr_url: str | None = None
    draft_pr_number: int | None = None
    trace_url: str | None = None

    @field_validator("thread_id")
    @classmethod
    def _validate_uuid4(cls, value: str) -> str:
        return _validate_uuid4_str(value)


class HealthResponse(_StrictModel):
    ok: bool
    db_ok: bool
    sandbox_image_ok: bool
