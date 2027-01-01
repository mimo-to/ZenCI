from __future__ import annotations

import os
from typing import Any, TypedDict

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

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
)

ALLOWED_MSGPACK_MODULES: list[tuple[str, str]] = [
    (cls.__module__, cls.__name__)
    for cls in (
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
]


class ZenCIState(TypedDict, total=False):
    thread_id: str
    repo_full_name: str
    commit_sha: str
    repo_source_dir: str
    workspace_path: str
    clean_snapshot_path: str
    allowlisted_paths: list[str]
    pytest_args: list[str]
    forbidden_patterns: list[str]
    raw_ci_log: str
    commit_diff: str
    failure_context: FailureContext | None
    retrieved_chunks: list[dict[str, Any]]
    diagnosis: DiagnosisResult | None
    patch_proposal: PatchProposal | None
    unified_diff: str
    sandbox_result: SandboxRunResult | None
    retry_count: int
    error_delta: str
    cost_ledger: RunCostLedger
    human_decision: HITLApprovalDecision | None
    draft_pr_url: str | None
    draft_pr_number: int | None
    base_branch: str | None
    workflow_run_id: int | None
    terminal_status: str | None
    terminal_reason: str | None
    injection_detected: bool
    dry_run_output_dir: str | None


def build_checkpointer_serde() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_MSGPACK_MODULES)


def ensure_runtime_env() -> None:
    strict = os.environ.get("LANGGRAPH_STRICT_MSGPACK", "")
    if strict.lower() != "true":
        raise RuntimeError("LANGGRAPH_STRICT_MSGPACK must be set to 'true' before starting Python")
    rec_limit = os.environ.get("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "")
    if rec_limit != "25":
        raise RuntimeError(
            "LANGGRAPH_DEFAULT_RECURSION_LIMIT must be set to '25' before starting Python"
        )
