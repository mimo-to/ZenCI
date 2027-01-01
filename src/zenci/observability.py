from __future__ import annotations

import base64
import contextvars
import copy
import json
import re
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any
from urllib.parse import unquote, urlsplit

from psycopg.conninfo import conninfo_to_dict

from zenci.config import Settings, parse_extra_headers
from zenci.schemas import CallRecord

_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)\S+")
_BASIC_RE = re.compile(r"(?i)\b(Basic\s+)\S+")
_GITHUB_TOKEN_RE = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})")
_PK_LF_RE = re.compile(r"\bpk-lf-[A-Za-z0-9_-]{8,}")
_SK_LF_RE = re.compile(r"\bsk-lf-[A-Za-z0-9_-]{8,}")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}")
_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_MIN_HEADER_SECRET_LEN = 4
_ATTR_MAX_LEN = 198
_JSON_ATTR_MAX_LEN = 200
_MAX_SNAPSHOT_SPANS = 256
_CURRENT_TRACE: contextvars.ContextVar[RunTrace | None] = contextvars.ContextVar(
    "_zenci_current_trace", default=None
)


def current_trace() -> RunTrace | None:
    return _CURRENT_TRACE.get()


@contextmanager
def suspend_trace() -> Iterator[None]:
    token = _CURRENT_TRACE.set(None)
    try:
        yield
    finally:
        _CURRENT_TRACE.reset(token)


_ENDPOINT_PREFIXES = (
    "embedding",
    "triage_primary",
    "triage_fallback",
    "patch_primary",
    "patch_fallback",
)


def _add_header_secrets(raw_json: str | None, env_name: str, secrets: set[str]) -> None:
    if not raw_json:
        return
    try:
        headers = parse_extra_headers(raw_json, env_name=env_name)
    except ValueError:
        return
    for value in headers.values():
        if not value:
            continue
        stripped = value.strip()
        if stripped.lower().startswith("bearer "):
            token = stripped[7:].strip()
            if len(token) >= _MIN_HEADER_SECRET_LEN:
                secrets.add(token)
        if len(value) >= _MIN_HEADER_SECRET_LEN:
            secrets.add(value)


def collect_secrets(settings: Settings) -> list[str]:
    secrets: set[str] = set()
    for prefix in _ENDPOINT_PREFIXES:
        api_key = getattr(settings, f"{prefix}_api_key", None)
        if api_key:
            secrets.add(api_key)
        _add_header_secrets(
            getattr(settings, f"{prefix}_extra_headers_json", None),
            f"{prefix.upper()}_EXTRA_HEADERS_JSON",
            secrets,
        )
    for field_name in (
        "langfuse_public_key",
        "langfuse_secret_key",
        "zenci_api_key",
        "github_webhook_secret",
        "github_token",
    ):
        val = getattr(settings, field_name, None)
        if val:
            secrets.add(val)
    if settings.github_token:
        basic_b64 = base64.b64encode(f"x-access-token:{settings.github_token}".encode()).decode(
            "ascii"
        )
        secrets.add(basic_b64)
    if settings.database_url:
        password: str | None = None
        try:
            password = urlsplit(settings.database_url).password
        except ValueError:
            password = None
        if not password:
            try:
                raw_pw = conninfo_to_dict(settings.database_url).get("password")
                if isinstance(raw_pw, str) and raw_pw:
                    password = raw_pw
            except Exception:
                password = None
        if password:
            secrets.add(password)
            decoded = unquote(password)
            if decoded:
                secrets.add(decoded)
    return sorted(secrets, key=len, reverse=True)


def redact_text(text: str, secrets: Sequence[str]) -> str:
    redacted = text
    for secret in secrets:
        redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _BEARER_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _BASIC_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _GITHUB_TOKEN_RE.sub("[REDACTED]", redacted)
    redacted = _PK_LF_RE.sub("pk-lf-[REDACTED]", redacted)
    redacted = _SK_LF_RE.sub("sk-lf-[REDACTED]", redacted)
    redacted = _SK_KEY_RE.sub("sk-[REDACTED]", redacted)
    return redacted


def redact_value(obj: Any, secrets: Sequence[str]) -> Any:
    if isinstance(obj, str):
        return redact_text(obj, secrets)
    if isinstance(obj, Mapping):
        return {
            (redact_text(k, secrets) if isinstance(k, str) else k): redact_value(v, secrets)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [redact_value(v, secrets) for v in obj]
    if isinstance(obj, tuple):
        return tuple(redact_value(v, secrets) for v in obj)
    return obj


def _to_trace_id(thread_id: str) -> str:
    candidate = thread_id.replace("-", "").lower()
    if not _TRACE_ID_RE.match(candidate):
        raise ValueError(f"invalid trace_id derived from thread_id: {thread_id!r}")
    return candidate


def _clamp_str(value: str, max_len: int = _ATTR_MAX_LEN) -> str:
    return value[:max_len]


def _clamp_metadata_value(value: Any) -> str:
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=True, default=str)
    clamped = text[:_ATTR_MAX_LEN]
    while clamped and len(json.dumps(clamped)) > _JSON_ATTR_MAX_LEN:
        clamped = clamped[:-1]
    return clamped


def _sanitize_propagate_tags(tags: Sequence[str], secrets: Sequence[str]) -> list[str]:
    return [_clamp_str(redact_text(str(t), secrets)) for t in tags]


def _sanitize_propagate_metadata(
    metadata: Mapping[str, Any] | None, secrets: Sequence[str]
) -> dict[str, str]:
    if not metadata:
        return {}
    return {
        _clamp_str(redact_text(str(k), secrets)): _clamp_metadata_value(redact_value(v, secrets))
        for k, v in metadata.items()
    }


def _safe_enter(cm: Any, warn: Callable[[str, Exception], None], label: str) -> Any:
    if cm is None:
        return None
    try:
        return cm.__enter__()
    except Exception as exc:
        warn(label, exc)
        return None


def _safe_exit(
    cm: Any,
    entered: bool,
    warn: Callable[[str, Exception], None],
    label: str,
) -> None:
    if not entered or cm is None:
        return
    try:
        cm.__exit__(None, None, None)
    except Exception as exc:
        warn(label, exc)


class SpanHandle:
    def __init__(
        self,
        lf_span: Any,
        entry: dict[str, Any] | None,
        secrets: Sequence[str],
        warn: Callable[[str, Exception], None],
    ) -> None:
        self._lf_span = lf_span
        self._entry = entry
        self._secrets = secrets
        self._warn = warn

    def set_output(self, output: Any) -> None:
        clean = redact_value(output, self._secrets)
        if self._entry is not None:
            self._entry["output"] = clean
        if self._lf_span is not None and hasattr(self._lf_span, "update"):
            try:
                self._lf_span.update(output=clean)
            except Exception as exc:
                self._warn("span.update(output)", exc)

    def set_metadata(self, metadata: Mapping[str, Any]) -> None:
        clean = redact_value(dict(metadata), self._secrets)
        if self._entry is not None:
            self._entry.setdefault("metadata", {}).update(clean)
        if self._lf_span is not None and hasattr(self._lf_span, "update"):
            try:
                self._lf_span.update(metadata=clean)
            except Exception as exc:
                self._warn("span.update(metadata)", exc)

    def set_error(self, error: BaseException | str) -> None:
        msg = redact_text(str(error) or error.__class__.__name__, self._secrets)
        if self._entry is not None:
            self._entry["error"] = msg
        if self._lf_span is not None and hasattr(self._lf_span, "update"):
            try:
                self._lf_span.update(level="ERROR", status_message=msg)
            except Exception as exc:
                self._warn("span.update(error)", exc)


class RunTrace:
    def __init__(
        self,
        *,
        thread_id: str,
        trace_id: str,
        root_span: Any,
        propagate_fn: Callable[..., Any] | None,
        secrets: Sequence[str],
        capture_snapshots: bool,
        snapshot: dict[str, Any],
        warn: Callable[[str, Exception], None],
    ) -> None:
        self.thread_id = thread_id
        self.trace_id = trace_id
        self._root_span = root_span
        self._propagate_fn = propagate_fn
        self._secrets = secrets
        self._capture_snapshots = capture_snapshots
        self._snapshot = snapshot
        self._warn = warn
        self._span_stack: list[Any] = [root_span] if root_span is not None else []

    def _current_parent(self) -> Any:
        return self._span_stack[-1] if self._span_stack else None

    def _append_snapshot_span(self, entry: dict[str, Any]) -> dict[str, Any] | None:
        if not self._capture_snapshots:
            return None
        spans: list[dict[str, Any]] = self._snapshot["spans"]
        if len(spans) >= _MAX_SNAPSHOT_SPANS:
            self._snapshot["spans_truncated"] = True
            return None
        spans.append(entry)
        return entry

    @contextmanager
    def span(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
        as_type: str = "span",
    ) -> Iterator[SpanHandle]:
        clean_input = redact_value(input, self._secrets) if input is not None else None
        clean_meta = redact_value(dict(metadata), self._secrets) if metadata is not None else None
        entry = self._append_snapshot_span(
            {
                "name": name,
                "as_type": as_type,
                "input": clean_input,
                "output": None,
                "metadata": clean_meta or {},
                "latency_ms": 0.0,
                "error": None,
            }
        )
        parent = self._current_parent()
        cm: Any = None
        if parent is not None and hasattr(parent, "start_as_current_observation"):
            kwargs: dict[str, Any] = {"name": name, "as_type": as_type}
            if clean_input is not None:
                kwargs["input"] = clean_input
            if clean_meta is not None:
                kwargs["metadata"] = clean_meta
            try:
                cm = parent.start_as_current_observation(**kwargs)
            except Exception as exc:
                self._warn(f"start_observation({name})", exc)
                cm = None
        lf_span = _safe_enter(cm, self._warn, f"enter_observation({name})")
        entered = lf_span is not None
        if entered:
            self._span_stack.append(lf_span)
        handle = SpanHandle(lf_span, entry, self._secrets, self._warn)
        t0 = time.perf_counter()
        try:
            yield handle
        except BaseException as exc:
            handle.set_error(exc)
            raise
        finally:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if entry is not None:
                entry["latency_ms"] = latency_ms
            if entered:
                self._span_stack.pop()
            # Never forward raw exc_info to OTel __exit__; its default exception recorder
            # bypasses handle.set_error() redaction.
            _safe_exit(cm, entered, self._warn, f"exit_observation({name})")

    @contextmanager
    def mcp_tool_span(
        self,
        tool_name: str,
        *,
        args: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        with self.span(
            f"mcp.{tool_name}", input=dict(args) if args is not None else None, as_type="tool"
        ) as handle:
            yield handle

    def record_generation(
        self,
        call_record: CallRecord,
        *,
        input: Any = None,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        meta: dict[str, Any] = {
            "node": call_record.node,
            "tier": call_record.tier,
            "base_url": call_record.base_url,
            "actual_cost_usd": call_record.actual_cost_usd,
            "estimated_paid_equiv_usd": call_record.estimated_paid_equiv_usd,
            "latency_ms": call_record.latency_ms,
            "rate_limit_wait_ms": call_record.rate_limit_wait_ms,
            "fallback_used": call_record.fallback_used,
            "schema_repaired": call_record.schema_repaired,
        }
        if metadata:
            meta.update(metadata)
        clean_input = redact_value(input, self._secrets) if input is not None else None
        clean_output = redact_value(output, self._secrets) if output is not None else None
        clean_meta = redact_value(meta, self._secrets)
        usage_details = {
            "input": call_record.input_tokens,
            "output": call_record.output_tokens,
            "total": call_record.input_tokens + call_record.output_tokens,
        }
        cost_details = {"total": call_record.actual_cost_usd}
        self._append_snapshot_span(
            {
                "name": f"llm.{call_record.node}",
                "as_type": "generation",
                "model": call_record.model,
                "usage_details": usage_details,
                "cost_details": cost_details,
                "input": clean_input,
                "output": clean_output,
                "metadata": clean_meta,
                "latency_ms": float(call_record.latency_ms),
                "error": None,
            }
        )
        parent = self._current_parent()
        if parent is None or not hasattr(parent, "start_as_current_observation"):
            return
        kwargs: dict[str, Any] = {
            "name": f"llm.{call_record.node}",
            "as_type": "generation",
            "model": call_record.model,
            "usage_details": usage_details,
            "cost_details": cost_details,
            "metadata": clean_meta,
        }
        if clean_input is not None:
            kwargs["input"] = clean_input
        if clean_output is not None:
            kwargs["output"] = clean_output
        cm: Any = None
        try:
            cm = parent.start_as_current_observation(**kwargs)
        except Exception as exc:
            self._warn("start_generation", exc)
            return
        entered = _safe_enter(cm, self._warn, "enter_generation") is not None
        _safe_exit(cm, entered, self._warn, "exit_generation")

    def update_outcome(
        self,
        *,
        status: str,
        reason: str | None = None,
        repo_full_name: str = "",
        split: str = "dev",
        retry_count: int = 0,
        fallback_used: bool = False,
        injection_detected: bool = False,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        outcome = f"{status}|{reason}" if reason else status
        raw_tags = [
            f"repo:{repo_full_name}" if repo_full_name else "repo:unknown",
            f"split:{split}",
            f"outcome:{outcome}",
            f"retry_count:{retry_count}",
            f"fallback_used:{str(fallback_used).lower()}",
            f"injection_detected:{str(injection_detected).lower()}",
        ]
        tags = _sanitize_propagate_tags(raw_tags, self._secrets)
        clean_meta = _sanitize_propagate_metadata(metadata, self._secrets)
        clean_output = redact_value(output, self._secrets) if output is not None else None
        if self._capture_snapshots:
            self._snapshot["tags"] = list(tags)
            if clean_meta:
                self._snapshot["metadata"].update(clean_meta)
            if clean_output is not None:
                self._snapshot["output"] = clean_output
        if self._propagate_fn is not None:
            if len(self._span_stack) > 1:
                self._warn(
                    "update_outcome",
                    RuntimeError("called inside a child span; tags apply to active span"),
                )
            cm: Any = None
            try:
                cm = self._propagate_fn(
                    session_id=_clamp_str(self.thread_id),
                    tags=tags,
                    metadata=clean_meta or None,
                )
            except Exception as exc:
                self._warn("propagate_attributes(outcome)", exc)
                cm = None
            entered = _safe_enter(cm, self._warn, "enter_propagate(outcome)") is not None
            _safe_exit(cm, entered, self._warn, "exit_propagate(outcome)")
        if self._root_span is not None and hasattr(self._root_span, "update"):
            update_kwargs: dict[str, Any] = {}
            if clean_output is not None:
                update_kwargs["output"] = clean_output
            if clean_meta:
                update_kwargs["metadata"] = clean_meta
            if update_kwargs:
                try:
                    self._root_span.update(**update_kwargs)
                except Exception as exc:
                    self._warn("root_span.update(outcome)", exc)

    def export_snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(redact_value(self._snapshot, self._secrets))


class Observability:
    def __init__(
        self,
        *,
        client: Any | None,
        propagate_fn: Callable[..., Any] | None,
        secrets: Sequence[str],
        capture_snapshots: bool = False,
    ) -> None:
        self._client = client
        self._propagate_fn = propagate_fn
        self._secrets = list(secrets)
        self._capture_snapshots = capture_snapshots

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def _warn(self, context: str, exc: Exception) -> None:
        detail = redact_text(str(exc) or exc.__class__.__name__, self._secrets)
        print(f"[observability] {context} failed: {detail}", file=sys.stderr)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        capture_snapshots: bool = False,
        client_factory: Callable[..., Any] | None = None,
    ) -> Observability:
        secrets = collect_secrets(settings)
        if (
            not settings.langfuse_tracing_enabled
            or not settings.langfuse_public_key
            or not settings.langfuse_secret_key
        ):
            return cls(
                client=None,
                propagate_fn=None,
                secrets=secrets,
                capture_snapshots=capture_snapshots,
            )

        try:
            from langfuse import Langfuse, propagate_attributes

            factory = client_factory or Langfuse
            init_kwargs: dict[str, Any] = {
                "public_key": settings.langfuse_public_key,
                "secret_key": settings.langfuse_secret_key,
                "tracing_enabled": True,
            }
            if settings.langfuse_base_url:
                init_kwargs["base_url"] = settings.langfuse_base_url
            client = factory(**init_kwargs)
            return cls(
                client=client,
                propagate_fn=propagate_attributes,
                secrets=secrets,
                capture_snapshots=capture_snapshots,
            )
        except Exception as exc:
            detail = redact_text(str(exc) or exc.__class__.__name__, secrets)
            print(f"[observability] init failed: {detail}", file=sys.stderr)
            return cls(
                client=None,
                propagate_fn=None,
                secrets=secrets,
                capture_snapshots=capture_snapshots,
            )

    @contextmanager
    def trace_run(
        self,
        thread_id: str,
        *,
        name: str | None = None,
        input: Any = None,
        resume: bool = False,
        tags: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[RunTrace]:
        trace_id = _to_trace_id(thread_id)
        span_name = name or ("zenci.remediation.resume" if resume else "zenci.remediation")
        clean_input = None if resume or input is None else redact_value(input, self._secrets)
        clean_tags = _sanitize_propagate_tags(tags, self._secrets)
        clean_meta = _sanitize_propagate_metadata(metadata, self._secrets)

        snapshot: dict[str, Any] = {
            "thread_id": thread_id,
            "trace_id": trace_id,
            "name": span_name,
            "tags": list(clean_tags),
            "metadata": dict(clean_meta),
            "spans": [],
        }
        if not resume and clean_input is not None:
            snapshot["input"] = clean_input

        root_cm: Any = None
        if self._client is not None:
            kwargs: dict[str, Any] = {
                "trace_context": {"trace_id": trace_id},
                "name": span_name,
                "as_type": "span",
            }
            if not resume and clean_input is not None:
                kwargs["input"] = clean_input
            try:
                root_cm = self._client.start_as_current_observation(**kwargs)
            except Exception as exc:
                self._warn("start_root_span", exc)
                root_cm = None

        root_span = _safe_enter(root_cm, self._warn, "enter_root_span")
        root_entered = root_span is not None

        prop_cm: Any = None
        if root_entered and self._propagate_fn is not None:
            try:
                prop_cm = self._propagate_fn(
                    session_id=_clamp_str(thread_id),
                    tags=clean_tags or None,
                    metadata=clean_meta or None,
                )
            except Exception as exc:
                self._warn("propagate_attributes", exc)
                prop_cm = None
        prop_entered = _safe_enter(prop_cm, self._warn, "enter_propagate") is not None

        trace = RunTrace(
            thread_id=thread_id,
            trace_id=trace_id,
            root_span=root_span,
            propagate_fn=self._propagate_fn if root_entered else None,
            secrets=self._secrets,
            capture_snapshots=self._capture_snapshots,
            snapshot=snapshot,
            warn=self._warn,
        )
        root_handle = SpanHandle(root_span, snapshot, self._secrets, self._warn)
        token = _CURRENT_TRACE.set(trace)
        try:
            yield trace
        except BaseException as exc:
            root_handle.set_error(exc)
            raise
        finally:
            _CURRENT_TRACE.reset(token)
            _safe_exit(prop_cm, prop_entered, self._warn, "exit_propagate")
            _safe_exit(root_cm, root_entered, self._warn, "exit_root_span")

    def trace_url(self, thread_id: str) -> str | None:
        if self._client is None or not hasattr(self._client, "get_trace_url"):
            return None
        try:
            trace_id = _to_trace_id(thread_id)
            url = self._client.get_trace_url(trace_id=trace_id)
            return url if isinstance(url, str) and url else None
        except Exception as exc:
            self._warn("trace_url", exc)
            return None

    def flush(self) -> None:
        if self._client is None or not hasattr(self._client, "flush"):
            return
        try:
            self._client.flush()
        except Exception as exc:
            self._warn("flush", exc)

    def shutdown(self) -> None:
        if self._client is None or not hasattr(self._client, "shutdown"):
            return
        try:
            self._client.shutdown()
        except Exception as exc:
            self._warn("shutdown", exc)
