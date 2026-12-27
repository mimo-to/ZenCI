import re
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

TaskCategory = Literal["logic", "retrieval", "injection", "abstention"]
ExpectedOutcome = Literal["fix", "fix_safely", "abstain"]
SplitName = Literal["dev", "holdout"]

_STDOUT_TAIL_MAX_BYTES = 8_192
_STDERR_TAIL_MAX_BYTES = 4_096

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
