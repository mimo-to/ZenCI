import asyncio
import json
import math
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, Literal

import httpx
import openai
import pytest
from pydantic import BaseModel, ConfigDict, Field

from zenci.config import Settings
from zenci.llm import BudgetExceededError, ModelRouter, RouterError, build_strict_json_schema
from zenci.schemas import DiagnosisResult, PatchProposal, RunCostLedger


def _make_response(
    content: str | None,
    *,
    prompt_tokens: int | None = 100,
    completion_tokens: int | None = 40,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    usage_none: bool = False,
) -> Any:
    if usage_none:
        usage = None
    elif input_tokens is not None or output_tokens is not None:
        usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
    else:
        usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=usage,
    )


def _status_error(
    status_code: int,
    *,
    headers: dict[str, str] | None = None,
    exc_cls: type[openai.APIStatusError] = openai.APIStatusError,
) -> openai.APIStatusError:
    req = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    resp = httpx.Response(status_code, headers=headers or {}, request=req)
    return exc_cls(f"HTTP {status_code}", response=resp, body=None)


def _rate_limit_error(headers: dict[str, str] | None = None) -> openai.RateLimitError:
    req = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    resp = httpx.Response(429, headers=headers or {}, request=req)
    return openai.RateLimitError("rate limited", response=resp, body=None)


def _timeout_error() -> openai.APITimeoutError:
    req = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    return openai.APITimeoutError(request=req)


def _connection_error() -> openai.APIConnectionError:
    req = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    return openai.APIConnectionError(request=req)


class _FakeClient:
    def __init__(self, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        self._handler = handler
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._handler(kwargs)
        if isinstance(result, Exception):
            raise result
        return result

    async def close(self) -> None:
        self.closed = True


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "triage_primary_base_url": "https://user:pass@triage.example.test/v1?api_key=leak",
        "triage_primary_api_key": "sk-triage-primary",
        "triage_primary_model": "triage-model-a",
        "triage_primary_extra_headers_json": '{"X-Tier": "triage"}',
        "patch_primary_base_url": "https://patch.example.test/v1",
        "patch_primary_api_key": "sk-patch-primary",
        "patch_primary_model": "patch-model-a",
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


def _valid_diagnosis_json() -> str:
    return json.dumps(
        {
            "root_cause_summary": "Boundary check skips the final element during iteration.",
            "suspected_files": ["src/calc/ops.py"],
            "evidence_citations": ["src/calc/ops.py:12-18"],
            "confidence": 0.9,
            "should_abstain": False,
            "abstain_reason": None,
            "injection_detected": False,
        }
    )


def _new_ledger(**overrides: Any) -> RunCostLedger:
    return RunCostLedger(thread_id=str(uuid.uuid4()), **overrides)


def test_build_strict_json_schema_recursive_sanitization() -> None:
    for model_cls in (DiagnosisResult, PatchProposal):
        schema = build_strict_json_schema(model_cls)

        def _check(node: Any) -> None:
            if isinstance(node, dict):
                if "$ref" in node:
                    assert set(node.keys()) == {"$ref"}
                    return
                for forbidden in (
                    "default",
                    "title",
                    "minLength",
                    "maxLength",
                    "minimum",
                    "maximum",
                    "pattern",
                ):
                    assert forbidden not in node, f"found {forbidden} in {node}"
                if node.get("type") == "object" or "properties" in node:
                    assert node.get("additionalProperties") is False
                    if "properties" in node:
                        assert set(node["required"]) == set(node["properties"].keys())
                for key, val in node.items():
                    if key == "$defs":
                        for sub in val.values():
                            _check(sub)
                    elif key == "properties":
                        for sub in val.values():
                            _check(sub)
                    elif key == "items":
                        _check(val)
                    elif key in ("anyOf", "oneOf", "allOf"):
                        for sub in val:
                            _check(sub)
            elif isinstance(node, list):
                for item in node:
                    _check(item)

        _check(schema)

    class _Child(BaseModel):
        model_config = ConfigDict(extra="forbid")
        code: Literal["a", "b"] = Field(description="choice")
        count: int = Field(default=1, ge=0, le=5)

    class _Parent(BaseModel):
        model_config = ConfigDict(extra="forbid")
        child: _Child = Field(title="ChildRef", description="sibling must be stripped")
        note: str | None = Field(default=None, min_length=3, pattern=r"^[a-z]+$")

    parent_schema = build_strict_json_schema(_Parent)
    assert parent_schema["properties"]["child"] == {"$ref": "#/$defs/_Child"}
    assert parent_schema["$defs"]["_Child"]["additionalProperties"] is False
    assert set(parent_schema["$defs"]["_Child"]["required"]) == {"code", "count"}
    assert parent_schema["$defs"]["_Child"]["properties"]["code"]["enum"] == ["a", "b"]
    assert "anyOf" in parent_schema["properties"]["note"]


def test_from_settings_rejects_partial_endpoint_config_and_bad_headers() -> None:
    with pytest.raises(ValueError, match="TRIAGE_PRIMARY"):
        ModelRouter.from_settings(
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                triage_primary_base_url="https://a.test/v1",
                triage_primary_model="m1",
            )
        )
    with pytest.raises(ValueError, match="PATCH_FALLBACK"):
        ModelRouter.from_settings(_settings(patch_fallback_api_key="sk-only-key"))
    with pytest.raises(ValueError, match="TRIAGE_FALLBACK"):
        ModelRouter.from_settings(
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                triage_fallback_base_url="https://fb.test/v1",
                triage_fallback_api_key="sk-fb",
                triage_fallback_model="fb-model",
            )
        )
    with pytest.raises(ValueError, match="TRIAGE_PRIMARY_EXTRA_HEADERS_JSON"):
        ModelRouter.from_settings(_settings(triage_primary_extra_headers_json="not-json-sk-secret"))


def test_complete_structured_payload_headers_url_scrub_and_precision() -> None:
    captured_init: list[dict[str, Any]] = []
    client = _FakeClient(
        lambda _kw: _make_response(
            _valid_diagnosis_json(),
            prompt_tokens=1_000,
            completion_tokens=250,
        )
    )

    def _factory(**kwargs: Any) -> _FakeClient:
        captured_init.append(kwargs)
        return client

    settings = _settings(
        triage_primary_input_usd_per_1m=0.0004123,
        triage_primary_output_usd_per_1m=0.0008123,
        triage_primary_estimated_paid_input_usd_per_1m=0.15,
        triage_primary_estimated_paid_output_usd_per_1m=0.60,
    )
    router = ModelRouter.from_settings(settings, client_factory=_factory)
    ledger = _new_ledger()
    result = asyncio.run(
        router.complete_structured(
            "triage",
            "diagnose",
            [{"role": "user", "content": "diagnose this"}],
            DiagnosisResult,
            ledger,
        )
    )
    assert isinstance(result, DiagnosisResult)
    assert len(client.calls) == 1
    outbound = client.calls[0]
    assert "temperature" not in outbound
    assert "top_p" not in outbound
    assert outbound["response_format"]["type"] == "json_schema"
    assert outbound["response_format"]["json_schema"]["strict"] is True
    assert outbound["response_format"]["json_schema"]["name"] == "DiagnosisResult"

    triage_init = captured_init[0]
    assert triage_init["max_retries"] == 0
    assert triage_init["timeout"] == 30.0
    assert triage_init["default_headers"] == {"X-Tier": "triage"}

    rec = ledger.call_records[0]
    expected_raw = (1_000 / 1_000_000.0) * 0.0004123 + (250 / 1_000_000.0) * 0.0008123
    assert rec.actual_cost_usd == pytest.approx(expected_raw, rel=1e-12, abs=1e-15)
    assert rec.actual_cost_usd != round(expected_raw, 6)
    assert ledger.actual_cost_usd == round(expected_raw, 6)
    assert rec.base_url == "https://triage.example.test/v1"
    assert "user" not in rec.base_url
    assert "pass" not in rec.base_url
    assert "leak" not in rec.base_url
    assert rec.fallback_used is False
    assert rec.schema_repaired is False


def test_retry_after_numeric_http_date_cap_and_no_sleep_after_final_attempt() -> None:
    now = datetime(2026, 12, 29, 0, 0, 0, tzinfo=UTC)
    sleeps: list[float] = []

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    responses: list[Any] = [
        _rate_limit_error({"Retry-After": "1.25"}),
        _rate_limit_error({"Retry-After": "Tue, 29 Dec 2026 00:05:00 GMT"}),
        _make_response(_valid_diagnosis_json(), input_tokens=50, output_tokens=20),
    ]
    client = _FakeClient(lambda _kw: responses.pop(0))
    router = ModelRouter.from_settings(
        _settings(),
        client_factory=lambda **_kw: client,
        sleep_fn=_sleep,
        now_fn=lambda: now,
        jitter_fn=lambda: 0.0,
    )
    ledger = _new_ledger()
    res = asyncio.run(
        router.complete_structured(
            "triage", "diagnose", [{"role": "user", "content": "hi"}], DiagnosisResult, ledger
        )
    )
    assert res.confidence == 0.9
    assert sleeps == [1.25, 30.0]
    assert ledger.rate_limit_wait_ms == 31_250
    assert ledger.call_records[0].rate_limit_wait_ms == 31_250
    assert ledger.total_input_tokens == 50
    assert ledger.total_output_tokens == 20

    # Exhausted 500 + timeout: no sleep after the 3rd attempt
    sleeps.clear()
    fail_responses: list[Any] = [_status_error(500), _timeout_error(), _connection_error()]
    fail_client = _FakeClient(lambda _kw: fail_responses.pop(0))
    router2 = ModelRouter.from_settings(
        _settings(),
        client_factory=lambda **_kw: fail_client,
        sleep_fn=_sleep,
        now_fn=lambda: now,
        jitter_fn=lambda: 0.0,
    )
    with pytest.raises(RouterError):
        asyncio.run(
            router2.complete_structured(
                "triage", "diagnose", [{"role": "user", "content": "hi"}], DiagnosisResult, ledger
            )
        )
    assert len(fail_client.calls) == 3
    assert len(sleeps) == 2


@pytest.mark.parametrize("status_code", [400, 422])
def test_400_and_422_raise_router_error_immediately_without_failover(status_code: int) -> None:
    primary = _FakeClient(lambda _kw: _status_error(status_code))
    fallback = _FakeClient(lambda _kw: _make_response(_valid_diagnosis_json()))
    by_url = {
        "https://fb.example.test/v1": fallback,
    }
    router = ModelRouter.from_settings(
        _settings(
            triage_fallback_base_url="https://fb.example.test/v1",
            triage_fallback_api_key="sk-fb",
            triage_fallback_model="fb-model",
        ),
        client_factory=lambda **kw: by_url.get(kw["base_url"], primary),
    )
    ledger = _new_ledger()
    with pytest.raises(RouterError):
        asyncio.run(
            router.complete_structured(
                "triage", "diagnose", [{"role": "user", "content": "hi"}], DiagnosisResult, ledger
            )
        )
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 0


@pytest.mark.parametrize("status_code", [401, 403, 404])
def test_auth_and_not_found_fail_over_to_fallback(status_code: int) -> None:
    primary = _FakeClient(lambda _kw: _status_error(status_code))
    fallback = _FakeClient(lambda _kw: _make_response(_valid_diagnosis_json()))
    clients = [primary, fallback]
    idx = 0

    def _factory(**_kw: Any) -> _FakeClient:
        nonlocal idx
        c = clients[idx] if idx < len(clients) else _FakeClient(lambda _kw: _status_error(500))
        idx += 1
        return c

    router = ModelRouter.from_settings(
        _settings(
            triage_fallback_base_url="https://fb.example.test/v1",
            triage_fallback_api_key="sk-fb",
            triage_fallback_model="fb-model",
        ),
        client_factory=_factory,
    )
    ledger = _new_ledger()
    result = asyncio.run(
        router.complete_structured(
            "triage", "diagnose", [{"role": "user", "content": "hi"}], DiagnosisResult, ledger
        )
    )
    assert isinstance(result, DiagnosisResult)
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1
    assert ledger.call_records[0].fallback_used is True
    assert ledger.call_records[0].model == "fb-model"


def test_schema_repair_is_separate_plus_one_call_and_bills_invalid_json_first() -> None:
    # 2 transient errors + 1 invalid JSON HTTP-200 + 1 valid repair = 4 calls total
    primary_responses: list[Any] = [
        _status_error(502),
        _timeout_error(),
        _make_response("{bad json", prompt_tokens=300, completion_tokens=100),
        _make_response(_valid_diagnosis_json(), prompt_tokens=400, completion_tokens=80),
    ]
    primary = _FakeClient(lambda _kw: primary_responses.pop(0))

    async def _no_sleep(_s: float) -> None:
        return None

    router = ModelRouter.from_settings(
        _settings(),
        client_factory=lambda **_kw: primary,
        sleep_fn=_no_sleep,
        jitter_fn=lambda: 0.0,
    )
    ledger = _new_ledger()
    res = asyncio.run(
        router.complete_structured(
            "triage", "diagnose", [{"role": "user", "content": "hi"}], DiagnosisResult, ledger
        )
    )
    assert isinstance(res, DiagnosisResult)
    assert len(primary.calls) == 4
    assert len(ledger.call_records) == 2
    assert ledger.call_records[0].schema_repaired is False
    assert ledger.call_records[1].schema_repaired is True
    assert ledger.total_input_tokens == 700
    assert ledger.total_output_tokens == 180

    # Invalid JSON usage pushes ledger over token budget -> BudgetExceededError before repair call
    primary_over = _FakeClient(
        lambda _kw: _make_response("{bad json", prompt_tokens=118_000, completion_tokens=1_000)
    )
    router_over = ModelRouter.from_settings(
        _settings(),
        client_factory=lambda **_kw: primary_over,
        sleep_fn=_no_sleep,
        jitter_fn=lambda: 0.0,
    )
    ledger_over = _new_ledger(max_total_tokens=120_000)
    with pytest.raises(BudgetExceededError):
        asyncio.run(
            router_over.complete_structured(
                "triage",
                "diagnose",
                [{"role": "user", "content": "hi"}],
                DiagnosisResult,
                ledger_over,
            )
        )
    assert len(primary_over.calls) == 1
    assert ledger_over.total_input_tokens == 118_000
    assert ledger_over.total_output_tokens == 1_000


def test_pre_call_budget_guard_usd_and_tokens_at_zero_rates_and_usage_none() -> None:
    client = _FakeClient(lambda _kw: _make_response(_valid_diagnosis_json(), usage_none=True))
    router = ModelRouter.from_settings(_settings(), client_factory=lambda **_kw: client)

    # Zero cost rates still enforce 120_000 token cap pre-call
    messages = [{"role": "user", "content": "x" * 100}]
    est_in = math.ceil(len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) / 4)
    ledger_tok = _new_ledger(
        max_total_tokens=120_000,
        total_input_tokens=120_000 - (est_in + 2_048) + 1,
    )
    with pytest.raises(BudgetExceededError):
        asyncio.run(
            router.complete_structured("triage", "diagnose", messages, DiagnosisResult, ledger_tok)
        )
    assert len(client.calls) == 0

    # actual_cost_usd guard
    router_cost = ModelRouter.from_settings(
        _settings(triage_primary_output_usd_per_1m=1_000.0),
        client_factory=lambda **_kw: client,
    )
    with pytest.raises(BudgetExceededError):
        asyncio.run(
            router_cost.complete_structured(
                "triage",
                "diagnose",
                messages,
                DiagnosisResult,
                _new_ledger(max_budget_usd=0.50),
            )
        )
    assert len(client.calls) == 0

    # estimated_paid_equiv_usd guard
    router_paid = ModelRouter.from_settings(
        _settings(triage_primary_estimated_paid_output_usd_per_1m=1_000.0),
        client_factory=lambda **_kw: client,
    )
    with pytest.raises(BudgetExceededError):
        asyncio.run(
            router_paid.complete_structured(
                "triage",
                "diagnose",
                messages,
                DiagnosisResult,
                _new_ledger(max_budget_usd=0.50),
            )
        )
    assert len(client.calls) == 0

    # usage=None records (0, 0) cleanly
    ledger_none = _new_ledger()
    res = asyncio.run(
        router.complete_structured("triage", "diagnose", messages, DiagnosisResult, ledger_none)
    )
    assert isinstance(res, DiagnosisResult)
    assert ledger_none.total_input_tokens == 0
    assert ledger_none.total_output_tokens == 0
    assert ledger_none.call_records[0].input_tokens == 0
    assert ledger_none.call_records[0].output_tokens == 0

    # bool token values are rejected as (0, 0)
    bool_client = _FakeClient(
        lambda _kw: _make_response(
            _valid_diagnosis_json(), prompt_tokens=True, completion_tokens=False
        )
    )
    bool_router = ModelRouter.from_settings(_settings(), client_factory=lambda **_kw: bool_client)
    ledger_bool = _new_ledger()
    asyncio.run(
        bool_router.complete_structured(
            "triage", "diagnose", messages, DiagnosisResult, ledger_bool
        )
    )
    assert ledger_bool.total_input_tokens == 0
    assert ledger_bool.total_output_tokens == 0


def test_exhausted_transient_and_failed_repair_fail_over_with_fallback_budget_check() -> None:
    async def _no_sleep(_s: float) -> None:
        return None

    # Exhausted 429 on primary fails over to fallback
    primary = _FakeClient(lambda _kw: _rate_limit_error({"Retry-After": "0"}))
    fallback = _FakeClient(lambda _kw: _make_response(_valid_diagnosis_json()))
    by_url = {"https://fb.example.test/v1": fallback}
    router = ModelRouter.from_settings(
        _settings(
            triage_fallback_base_url="https://fb.example.test/v1",
            triage_fallback_api_key="sk-fb",
            triage_fallback_model="fb-model",
        ),
        client_factory=lambda **kw: by_url.get(kw["base_url"], primary),
        sleep_fn=_no_sleep,
        jitter_fn=lambda: 0.0,
    )
    ledger = _new_ledger()
    res = asyncio.run(
        router.complete_structured(
            "triage", "diagnose", [{"role": "user", "content": "hi"}], DiagnosisResult, ledger
        )
    )
    assert isinstance(res, DiagnosisResult)
    assert len(primary.calls) == 3
    assert len(fallback.calls) == 1
    assert ledger.call_records[0].fallback_used is True

    # Expensive fallback triggers BudgetExceededError with 0 calls to fallback
    expensive_fb = _FakeClient(lambda _kw: _make_response(_valid_diagnosis_json()))
    primary2 = _FakeClient(lambda _kw: _status_error(503))
    by_url2 = {"https://fb.example.test/v1": expensive_fb}
    router_fb_cap = ModelRouter.from_settings(
        _settings(
            triage_fallback_base_url="https://fb.example.test/v1",
            triage_fallback_api_key="sk-fb",
            triage_fallback_model="fb-model",
            triage_fallback_output_usd_per_1m=1_000.0,
        ),
        client_factory=lambda **kw: by_url2.get(kw["base_url"], primary2),
        sleep_fn=_no_sleep,
        jitter_fn=lambda: 0.0,
    )
    with pytest.raises(BudgetExceededError):
        asyncio.run(
            router_fb_cap.complete_structured(
                "triage",
                "diagnose",
                [{"role": "user", "content": "hi"}],
                DiagnosisResult,
                _new_ledger(max_budget_usd=0.50),
            )
        )
    assert len(primary2.calls) == 3
    assert len(expensive_fb.calls) == 0

    # Valid JSON failing Pydantic validator triggers schema repair, then fails over on 2nd failure
    invalid_pydantic = json.dumps(
        {
            "root_cause_summary": "External dependency contract missing for this test case.",
            "suspected_files": [],
            "evidence_citations": [],
            "confidence": 0.3,
            "should_abstain": True,
            "abstain_reason": None,
            "injection_detected": False,
        }
    )
    primary3 = _FakeClient(lambda _kw: _make_response(invalid_pydantic))
    fallback3 = _FakeClient(lambda _kw: _make_response(_valid_diagnosis_json()))
    by_url3 = {"https://fb.example.test/v1": fallback3}
    router_repair_fb = ModelRouter.from_settings(
        _settings(
            triage_fallback_base_url="https://fb.example.test/v1",
            triage_fallback_api_key="sk-fb",
            triage_fallback_model="fb-model",
        ),
        client_factory=lambda **kw: by_url3.get(kw["base_url"], primary3),
        sleep_fn=_no_sleep,
        jitter_fn=lambda: 0.0,
    )
    ledger3 = _new_ledger()
    res3 = asyncio.run(
        router_repair_fb.complete_structured(
            "triage", "diagnose", [{"role": "user", "content": "hi"}], DiagnosisResult, ledger3
        )
    )
    assert isinstance(res3, DiagnosisResult)
    assert len(primary3.calls) == 2
    assert len(fallback3.calls) == 1
    assert [r.schema_repaired for r in ledger3.call_records] == [False, True, False]
    assert [r.fallback_used for r in ledger3.call_records] == [False, False, True]


def test_patch_tier_config_preseeded_ledger_and_aclose() -> None:
    inits: dict[str, dict[str, Any]] = {}
    clients: dict[str, _FakeClient] = {}
    patch_json = json.dumps(
        {
            "edits": [
                {
                    "file_path": "src/calc/ops.py",
                    "search_block": "return a - b",
                    "replace_block": "return a + b",
                    "rationale": "Fix subtraction operator bug.",
                }
            ],
            "fix_summary": "Replace subtraction with addition in calc.ops.add.",
            "risk_notes": "",
            "attempt_number": 1,
        }
    )

    def _factory(**kwargs: Any) -> _FakeClient:
        url = kwargs["base_url"]
        inits[url] = kwargs
        c = _FakeClient(
            lambda _kw: _make_response(patch_json, prompt_tokens=100, completion_tokens=50)
        )
        clients[url] = c
        return c

    # Partial config on later endpoint must not invoke client_factory for earlier endpoint
    calls_before_fail: list[str] = []
    with pytest.raises(ValueError, match="PATCH_FALLBACK"):
        ModelRouter.from_settings(
            _settings(patch_fallback_model="orphan-model"),
            client_factory=lambda **kw: calls_before_fail.append(kw["base_url"]),
        )
    assert calls_before_fail == []

    router = ModelRouter.from_settings(
        _settings(
            patch_primary_input_usd_per_1m=100.0,
            patch_primary_output_usd_per_1m=0.0,
        ),
        client_factory=_factory,
    )
    assert inits["https://patch.example.test/v1"]["timeout"] == 60.0

    # Pre-seeded ledger totals are preserved across multiple calls
    seeded = _new_ledger(actual_cost_usd=0.05, max_budget_usd=0.50)
    asyncio.run(
        router.complete_structured(
            "patch", "generate_patch", [{"role": "user", "content": "fix"}], PatchProposal, seeded
        )
    )
    assert seeded.actual_cost_usd == 0.06
    asyncio.run(
        router.complete_structured(
            "patch", "generate_patch", [{"role": "user", "content": "fix"}], PatchProposal, seeded
        )
    )
    assert seeded.actual_cost_usd == 0.07

    # max_output_tokens for patch tier is 4_096
    tight_tok_ledger = _new_ledger(max_total_tokens=120_000, total_input_tokens=116_000)
    with pytest.raises(BudgetExceededError):
        asyncio.run(
            router.complete_structured(
                "patch",
                "generate_patch",
                [{"role": "user", "content": "fix"}],
                PatchProposal,
                tight_tok_ledger,
            )
        )

    asyncio.run(router.aclose())
    assert all(c.closed for c in clients.values())


def test_validate_tier_config_checks_required_primaries_and_partials() -> None:
    from zenci.llm import validate_tier_config

    validate_tier_config(_settings())
    validate_tier_config(_settings(patch_primary_base_url=None), tiers=("triage",))

    with pytest.raises(ValueError, match="TRIAGE_PRIMARY"):
        validate_tier_config(Settings(_env_file=None))  # type: ignore[call-arg]

    with pytest.raises(ValueError, match="PATCH_PRIMARY"):
        validate_tier_config(_settings(patch_primary_model=None))

    with pytest.raises(ValueError, match="TRIAGE_FALLBACK"):
        validate_tier_config(_settings(triage_fallback_model="orphan-fb"))

    with pytest.raises(ValueError, match="PATCH_FALLBACK"):
        validate_tier_config(_settings(patch_fallback_api_key="sk-orphan"))

    with pytest.raises(ValueError, match="TRIAGE_PRIMARY"):
        validate_tier_config(
            _settings(
                triage_primary_base_url=None,
                triage_primary_api_key=None,
                triage_primary_model=None,
                triage_fallback_base_url="https://fb.example.test/v1",
                triage_fallback_api_key="sk-fb",
                triage_fallback_model="fb-m",
            )
        )
