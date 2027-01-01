from __future__ import annotations

import json
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from zenci.config import Settings
from zenci.schemas import CallRecord


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def test_collect_secrets_and_redact_text_and_value() -> None:
    from zenci.observability import collect_secrets, redact_text, redact_value

    settings = _settings(
        database_url="postgresql://zenci:pw%21secret@127.0.0.1:5432/zenci",
        embedding_api_key="emb-key-secret",
        embedding_extra_headers_json='{"X-Short": "ab", "Authorization": "Bearer hdr-tok-1234"}',
        triage_primary_api_key="triage-key-secret",
        patch_primary_api_key="patch-key-secret",
        langfuse_public_key="pk-lf-1234567890abcdef",
        langfuse_secret_key="sk-lf-0987654321fedcba",
    )
    secrets = collect_secrets(settings)
    for expected in (
        "pw%21secret",
        "pw!secret",
        "emb-key-secret",
        "hdr-tok-1234",
        "triage-key-secret",
        "patch-key-secret",
        "pk-lf-1234567890abcdef",
        "sk-lf-0987654321fedcba",
    ):
        assert expected in secrets
    assert "ab" not in secrets
    assert secrets == sorted(secrets, key=len, reverse=True)

    raw = (
        "err pw=pw!secret lf_pk=pk-lf-other12345 lf_sk=sk-lf-other98765 "
        "oai=sk-proj12345678 auth=Bearer random-bearer-xyz"
    )
    scrubbed = redact_text(raw, secrets)
    for forbidden in (
        "pw!secret",
        "pk-lf-other12345",
        "sk-lf-other98765",
        "sk-proj12345678",
        "random-bearer-xyz",
    ):
        assert forbidden not in scrubbed
    assert "pk-lf-[REDACTED]" in scrubbed
    assert "sk-lf-[REDACTED]" in scrubbed
    assert "sk-[REDACTED]" in scrubbed
    assert "Bearer [REDACTED]" in scrubbed

    nested = {
        "api_key": "triage-key-secret",
        "items": ["ok", ("pk-lf-1234567890abcdef", 42, True, None)],
    }
    clean_nested = redact_value(nested, secrets)
    assert clean_nested == {
        "api_key": "[REDACTED]",
        "items": ["ok", ("[REDACTED]", 42, True, None)],
    }
    assert nested["api_key"] == "triage-key-secret"


def test_observability_disabled_is_lazy_noop_without_importing_langfuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zenci.observability import Observability

    monkeypatch.setitem(sys.modules, "langfuse", None)
    for settings in (
        _settings(),
        _settings(langfuse_public_key="pk-lf-12345678"),
        _settings(
            langfuse_public_key="pk-lf-12345678",
            langfuse_secret_key="sk-lf-12345678",
            langfuse_tracing_enabled=False,
        ),
    ):
        obs = Observability.from_settings(settings, capture_snapshots=True)
        assert obs.enabled is False
        tid = str(uuid.uuid4())
        assert obs.trace_url(tid) is None
        with obs.trace_run(tid, input={"secret": "sk-abcd12345678"}) as trace:
            with trace.span("diagnose") as span:
                span.set_output({"ok": True})
            with trace.mcp_tool_span("read_repo_file", args={"path": "src/a.py"}) as mspan:
                mspan.set_output({"bytes": 10})
            snap = trace.export_snapshot()
        assert snap["trace_id"] == tid.replace("-", "")
        assert snap["input"] == {"secret": "sk-[REDACTED]"}
        assert [s["name"] for s in snap["spans"]] == ["diagnose", "mcp.read_repo_file"]
        obs.flush()
        obs.shutdown()


class _FakeObs:
    def __init__(self, events: list[tuple[str, dict[str, Any]]], name: str, as_type: str) -> None:
        self._events = events
        self.name = name
        self.as_type = as_type

    def update(self, **kwargs: Any) -> None:
        self._events.append((f"update:{self.name}", kwargs))

    @contextmanager
    def start_as_current_observation(self, **kwargs: Any) -> Iterator[_FakeObs]:
        self._events.append(("child_start", kwargs))
        child = _FakeObs(self._events, kwargs["name"], kwargs.get("as_type", "span"))
        yield child


class _FakeLangfuseClient:
    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.flushed = 0
        self.shut_down = 0

    @contextmanager
    def start_as_current_observation(self, **kwargs: Any) -> Iterator[_FakeObs]:
        self.events.append(("root_start", kwargs))
        obs = _FakeObs(self.events, kwargs["name"], kwargs.get("as_type", "span"))
        yield obs

    def get_trace_url(self, *, trace_id: str | None = None) -> str | None:
        return f"https://langfuse.example/trace/{trace_id}"

    def flush(self) -> None:
        self.flushed += 1

    def shutdown(self) -> None:
        self.shut_down += 1


def test_observability_enabled_wires_trace_id_resume_clamping_generations_and_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from zenci.observability import Observability

    propagated: list[dict[str, Any]] = []

    @contextmanager
    def _fake_propagate(**kwargs: Any) -> Iterator[None]:
        propagated.append(kwargs)
        yield

    fake_clients: list[_FakeLangfuseClient] = []

    def _make_client(**kwargs: Any) -> _FakeLangfuseClient:
        c = _FakeLangfuseClient(**kwargs)
        fake_clients.append(c)
        return c

    fake_mod = types.SimpleNamespace(Langfuse=_make_client, propagate_attributes=_fake_propagate)
    monkeypatch.setitem(sys.modules, "langfuse", fake_mod)

    settings = _settings(
        langfuse_public_key="pk-lf-realkey1234",
        langfuse_secret_key="sk-lf-realsecret1",
        langfuse_base_url="https://langfuse.example",
        triage_primary_api_key="triage-top-secret",
    )
    obs = Observability.from_settings(settings, capture_snapshots=True)
    assert obs.enabled is True
    assert len(fake_clients) == 1
    client = fake_clients[0]
    assert client.init_kwargs["base_url"] == "https://langfuse.example"

    tid = str(uuid.uuid4())
    expected_trace_id = tid.replace("-", "")
    assert obs.trace_url(tid) == f"https://langfuse.example/trace/{expected_trace_id}"

    long_val = "x" * 260
    with obs.trace_run(
        tid,
        input={"key": "triage-top-secret"},
        tags=[f"repo:{long_val}"],
        metadata={"note": f"{long_val}"},
    ) as trace:
        record = CallRecord(
            node="diagnose",
            tier="triage",
            model="m-triage",
            base_url="https://llm.example/v1",
            input_tokens=100,
            output_tokens=25,
            actual_cost_usd=0.0,
            estimated_paid_equiv_usd=0.004,
            latency_ms=320,
            rate_limit_wait_ms=100,
            fallback_used=True,
            schema_repaired=True,
        )
        with trace.span("diagnose"):
            trace.record_generation(record, output={"ok": True})
        trace.update_outcome(
            status="completed",
            reason="DRY_RUN_PR_WRITTEN",
            repo_full_name="acme/demo",
            split="dev",
            retry_count=1,
            fallback_used=True,
            injection_detected=False,
        )
        snap = trace.export_snapshot()

    root_start = next(payload for name, payload in client.events if name == "root_start")
    assert root_start["name"] == "zenci.remediation"
    assert root_start["trace_context"] == {"trace_id": expected_trace_id}
    assert root_start["input"] == {"key": "[REDACTED]"}

    assert propagated[0]["session_id"] == tid
    assert all(len(t) <= 198 for t in propagated[0]["tags"])
    assert all(len(json.dumps(v)) <= 200 for v in propagated[0]["metadata"].values())
    outcome_tags = propagated[-1]["tags"]
    for expected_tag in (
        "repo:acme/demo",
        "split:dev",
        "outcome:completed|DRY_RUN_PR_WRITTEN",
        "retry_count:1",
        "fallback_used:true",
        "injection_detected:false",
    ):
        assert expected_tag in outcome_tags

    gen_start = next(
        payload
        for name, payload in client.events
        if name == "child_start" and payload.get("as_type") == "generation"
    )
    assert gen_start["model"] == "m-triage"
    assert gen_start["usage_details"] == {"input": 100, "output": 25, "total": 125}
    assert gen_start["cost_details"] == {"total": 0.0}
    assert gen_start["metadata"]["estimated_paid_equiv_usd"] == 0.004
    assert gen_start["metadata"]["rate_limit_wait_ms"] == 100
    assert gen_start["metadata"]["fallback_used"] is True
    assert gen_start["metadata"]["schema_repaired"] is True
    assert "triage-top-secret" not in json.dumps(snap)

    # Resume uses distinct span name and never passes/overwrites root input.
    client.events.clear()
    with obs.trace_run(tid, resume=True, input={"should_be_ignored": "yes"}):
        pass
    resume_start = next(payload for name, payload in client.events if name == "root_start")
    assert resume_start["name"] == "zenci.remediation.resume"
    assert resume_start["trace_context"] == {"trace_id": expected_trace_id}
    assert "input" not in resume_start

    obs.flush()
    obs.shutdown()
    assert client.flushed == 1
    assert client.shut_down == 1


def test_observability_swallows_exporter_errors_and_redacts_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import types

    from zenci.observability import Observability

    secret = "sk-lf-boomsecret12345"

    def _boom_init(**_kwargs: Any) -> Any:
        raise RuntimeError(f"init failed with {secret}")

    monkeypatch.setitem(
        sys.modules,
        "langfuse",
        types.SimpleNamespace(Langfuse=_boom_init, propagate_attributes=None),
    )
    obs_bad = Observability.from_settings(
        _settings(langfuse_public_key="pk-lf-12345678", langfuse_secret_key=secret)
    )
    assert obs_bad.enabled is False
    err = capsys.readouterr().err
    assert secret not in err
    assert "[REDACTED]" in err

    class _ExplodingClient:
        @contextmanager
        def start_as_current_observation(self, **_kwargs: Any) -> Iterator[Any]:
            raise RuntimeError(f"export boom {secret}")
            yield  # pragma: no cover

        def get_trace_url(self, *, trace_id: str | None = None) -> str | None:
            raise RuntimeError(f"url boom {secret}")

        def flush(self) -> None:
            raise RuntimeError(f"flush boom {secret}")

        def shutdown(self) -> None:
            raise RuntimeError(f"shutdown boom {secret}")

    @contextmanager
    def _noop_prop(**_kwargs: Any) -> Iterator[None]:
        yield

    monkeypatch.setitem(
        sys.modules,
        "langfuse",
        types.SimpleNamespace(
            Langfuse=lambda **_k: _ExplodingClient(), propagate_attributes=_noop_prop
        ),
    )
    obs = Observability.from_settings(
        _settings(langfuse_public_key="pk-lf-12345678", langfuse_secret_key=secret)
    )
    assert obs.enabled is True
    tid = str(uuid.uuid4())
    assert obs.trace_url(tid) is None
    with pytest.raises(ValueError, match="user boom"):
        with obs.trace_run(tid):
            raise ValueError("user boom")
    obs.flush()
    obs.shutdown()
    err2 = capsys.readouterr().err
    assert secret not in err2
    assert "[REDACTED]" in err2


def test_observability_rejects_invalid_trace_id() -> None:
    from zenci.observability import Observability

    obs = Observability.from_settings(_settings())
    with pytest.raises(ValueError, match="trace_id"):
        with obs.trace_run("not-a-uuid"):
            pass


def test_observability_suppresses_raw_exc_info_and_redacts_root_and_child_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from zenci.observability import Observability

    exit_args: list[tuple[str, tuple[Any, Any, Any]]] = []
    updates: list[tuple[str, dict[str, Any]]] = []

    class _SpyCM:
        def __init__(self, name: str) -> None:
            self._name = name

        def __enter__(self) -> _SpyCM:
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            exit_args.append((self._name, (exc_type, exc, tb)))
            return False

        def update(self, **kwargs: Any) -> None:
            updates.append((self._name, kwargs))

        def start_as_current_observation(self, **kwargs: Any) -> _SpyCM:
            return _SpyCM(kwargs["name"])

    class _SpyClient:
        def start_as_current_observation(self, **kwargs: Any) -> _SpyCM:
            return _SpyCM(kwargs["name"])

    @contextmanager
    def _noop_prop(**_kwargs: Any) -> Iterator[None]:
        yield

    secret = "sk-lf-leakexception123"
    monkeypatch.setitem(
        sys.modules,
        "langfuse",
        types.SimpleNamespace(Langfuse=lambda **_k: _SpyClient(), propagate_attributes=_noop_prop),
    )
    obs = Observability.from_settings(
        _settings(langfuse_public_key="pk-lf-12345678", langfuse_secret_key=secret),
        capture_snapshots=True,
    )
    tid = str(uuid.uuid4())
    with pytest.raises(RuntimeError, match="boom"):
        with obs.trace_run(tid) as trace:
            with trace.span("diagnose"):
                raise RuntimeError(f"boom {secret}")

    assert exit_args
    assert all(args == (None, None, None) for _, args in exit_args)
    by_name = dict(updates)
    for span_name in ("diagnose", "zenci.remediation"):
        assert by_name[span_name]["level"] == "ERROR"
        assert secret not in by_name[span_name]["status_message"]
        assert "[REDACTED]" in by_name[span_name]["status_message"]


def test_observability_clamps_escaped_metadata_and_truncates_snapshot_spans() -> None:
    from zenci.observability import _MAX_SNAPSHOT_SPANS, Observability

    obs = Observability.from_settings(_settings(), capture_snapshots=True)
    tid = str(uuid.uuid4())
    with obs.trace_run(tid, metadata={"quoted": '"' * 120}) as trace:
        for i in range(_MAX_SNAPSHOT_SPANS + 5):
            with trace.span(f"s{i}"):
                pass
        snap = trace.export_snapshot()
    assert len(json.dumps(snap["metadata"]["quoted"])) <= 200
    assert len(snap["spans"]) == _MAX_SNAPSHOT_SPANS
    assert snap["spans_truncated"] is True


def test_current_trace_resets_after_exception_and_suspend_trace() -> None:
    from zenci.observability import Observability, current_trace, suspend_trace

    obs = Observability.from_settings(_settings())
    assert current_trace() is None
    tid = str(uuid.uuid4())
    with pytest.raises(RuntimeError, match="boom"):
        with obs.trace_run(tid) as trace:
            assert current_trace() is trace
            with suspend_trace():
                assert current_trace() is None
            assert current_trace() is trace
            raise RuntimeError("boom")
    assert current_trace() is None


def test_collect_secrets_and_redact_text_m5_credentials() -> None:
    import base64

    from zenci.observability import collect_secrets, redact_text

    gh_tok = "ghp_ExampleSecretTokenValue1234567890"
    basic_b64 = base64.b64encode(f"x-access-token:{gh_tok}".encode()).decode("ascii")
    settings = _settings(
        zenci_api_key="zenci-api-secret-value-1234",
        github_webhook_secret="gh-webhook-secret-value-5678",
        github_token=gh_tok,
    )
    secrets = collect_secrets(settings)
    for expected in (
        "zenci-api-secret-value-1234",
        "gh-webhook-secret-value-5678",
        gh_tok,
        basic_b64,
    ):
        assert expected in secrets

    pat = "github_pat_11ABCDEFG_0123456789abcdef"
    raw = (
        f"api=zenci-api-secret-value-1234 wh=gh-webhook-secret-value-5678 "
        f"tok={gh_tok} b64={basic_b64} "
        f"hdr='Authorization: Basic dXNlcjpwYXNz' pat={pat}"
    )
    scrubbed = redact_text(raw, secrets)
    for forbidden in (
        "zenci-api-secret-value-1234",
        "gh-webhook-secret-value-5678",
        gh_tok,
        basic_b64,
        "dXNlcjpwYXNz",
        pat,
    ):
        assert forbidden not in scrubbed
    assert "Basic [REDACTED]" in scrubbed
