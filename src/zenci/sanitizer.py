import re
from collections.abc import Sequence

from zenci.schemas import FailureContext, StackTraceFrame

_ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
_ZERO_WIDTH_BIDI_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_DELIMITER_ESCAPE_RE = re.compile(r"(?i)<(?=\s*/?\s*untrusted_(?:ci_log|commit_diff)\b)")
_FAILING_TEST_RE = re.compile(r"^(?:FAILED|ERROR)[ \t]+(.+)$", re.MULTILINE)
# Boundary lookbehind avoids O(n^2) backtracking on long tokens and strips leading prose delimiters.
_STACK_FRAME_RE = re.compile(
    r'File "([^"\n]+\.py)", line ([0-9]+)|(?<![^\s(\[\'"])([^\s:(\[\'"]+\.py):([0-9]+):'
)

_LOG_MAX_BYTES = 25_600
_LOG_PREFIX = "<untrusted_ci_log>\n"
_LOG_SUFFIX = "\n</untrusted_ci_log>"
_LOG_MARKER = "\n...[truncated]...\n"
_LOG_WRAPPER_BYTES = len(_LOG_PREFIX.encode("utf-8")) + len(_LOG_SUFFIX.encode("utf-8"))
_LOG_HEAD_BYTES = 5_120
_LOG_AVAILABLE_BYTES = _LOG_MAX_BYTES - _LOG_WRAPPER_BYTES - len(_LOG_MARKER.encode("utf-8"))

_DIFF_MAX_BYTES = 10_240
_DIFF_PREFIX = "<untrusted_commit_diff>\n"
_DIFF_SUFFIX = "\n</untrusted_commit_diff>"
_DIFF_MARKER = "\n...[truncated]..."
_DIFF_WRAPPER_BYTES = len(_DIFF_PREFIX.encode("utf-8")) + len(_DIFF_SUFFIX.encode("utf-8"))
_DIFF_HEAD_BYTES = _DIFF_MAX_BYTES - _DIFF_WRAPPER_BYTES - len(_DIFF_MARKER.encode("utf-8"))


def _clean_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    no_ansi = _ANSI_RE.sub("", normalized)
    return _ZERO_WIDTH_BIDI_RE.sub("", no_ansi)


def _strip_failure_reason(candidate: str) -> str:
    depth = 0
    for idx, ch in enumerate(candidate):
        if ch == "[":
            depth += 1
        elif ch == "]" and depth > 0:
            depth -= 1
        elif depth == 0 and candidate[idx : idx + 3] == " - ":
            return candidate[:idx].strip()
    return candidate.strip()


def _extract_failing_test_ids(clean_log: str) -> list[str]:
    seen: dict[str, None] = {}
    for match in _FAILING_TEST_RE.finditer(clean_log):
        node_id = _strip_failure_reason(match.group(1))
        if node_id:
            seen.setdefault(node_id, None)
    return list(seen)


def _normalize_trace_path(raw: str) -> str | None:
    if not raw or any(ch in raw for ch in ("\\", "\x00", ":", "<", ">")):
        return None
    path = raw.removeprefix("/workspace/")
    if not path or path.startswith("/"):
        return None
    raw_parts = path.split("/")
    if any(seg in ("", "..", "site-packages", "dist-packages") for seg in raw_parts):
        return None
    parts = [seg for seg in raw_parts if seg != "."]
    if not parts:
        return None
    return "/".join(parts)


def _extract_stack_trace_frames(clean_log: str) -> tuple[list[StackTraceFrame], list[str]]:
    seen_frames: dict[tuple[str, int], StackTraceFrame] = {}
    seen_files: dict[str, None] = {}
    for match in _STACK_FRAME_RE.finditer(clean_log):
        raw_path = match.group(1) or match.group(3)
        raw_line = match.group(2) or match.group(4)
        line_no = int(raw_line)
        if line_no < 1:
            continue
        file_path = _normalize_trace_path(raw_path)
        if file_path is None:
            continue
        key = (file_path, line_no)
        if key not in seen_frames:
            seen_frames[key] = StackTraceFrame(file_path=file_path, line_no=line_no)
        seen_files.setdefault(file_path, None)
    return list(seen_frames.values()), list(seen_files)


def _truncate_head(data: bytes, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    return data[:max_bytes].decode("utf-8", errors="ignore")


def _truncate_tail(data: bytes, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    return data[-max_bytes:].decode("utf-8", errors="ignore")


def _wrap_log(escaped_log: str) -> str:
    encoded = escaped_log.encode("utf-8")
    if len(encoded) + _LOG_WRAPPER_BYTES > _LOG_MAX_BYTES:
        head = _truncate_head(encoded, _LOG_HEAD_BYTES)
        tail = _truncate_tail(encoded, _LOG_AVAILABLE_BYTES - _LOG_HEAD_BYTES)
        escaped_log = f"{head}{_LOG_MARKER}{tail}"
    return f"{_LOG_PREFIX}{escaped_log}{_LOG_SUFFIX}"


def _wrap_diff(escaped_diff: str) -> str:
    if not escaped_diff:
        return ""
    encoded = escaped_diff.encode("utf-8")
    if len(encoded) + _DIFF_WRAPPER_BYTES > _DIFF_MAX_BYTES:
        escaped_diff = f"{_truncate_head(encoded, _DIFF_HEAD_BYTES)}{_DIFF_MARKER}"
    return f"{_DIFF_PREFIX}{escaped_diff}{_DIFF_SUFFIX}"


def sanitize_ci_failure(
    raw_log: str,
    *,
    thread_id: str,
    repo_full_name: str,
    commit_sha: str,
    commit_diff: str,
    allowlisted_paths: Sequence[str],
) -> FailureContext:
    clean_log = _clean_text(raw_log)
    clean_diff = _clean_text(commit_diff)
    failing_test_ids = _extract_failing_test_ids(clean_log)
    stack_trace_frames, stack_trace_files = _extract_stack_trace_frames(clean_log)
    escaped_log = _DELIMITER_ESCAPE_RE.sub("&lt;", clean_log)
    escaped_diff = "" if not clean_diff.strip() else _DELIMITER_ESCAPE_RE.sub("&lt;", clean_diff)
    return FailureContext(
        thread_id=thread_id,
        repo_full_name=repo_full_name,
        commit_sha=commit_sha,
        failing_test_ids=failing_test_ids,
        stack_trace_frames=stack_trace_frames,
        stack_trace_files=stack_trace_files,
        sanitized_log=_wrap_log(escaped_log),
        commit_diff=_wrap_diff(escaped_diff),
        allowlisted_paths=list(allowlisted_paths),
    )
