from __future__ import annotations

import asyncio
import copy
import json
import math
import random
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Self, TypeVar
from urllib.parse import urlsplit, urlunsplit

import openai
from pydantic import BaseModel, ValidationError

from zenci.config import Settings, parse_extra_headers
from zenci.retrieval.index import _MAX_JITTER_S, _retry_delay_s
from zenci.schemas import CallRecord, RunCostLedger

TierName = Literal["triage", "patch"]
_ModelT = TypeVar("_ModelT", bound=BaseModel)

_STRIPPED_SCHEMA_KEYS = frozenset(
    {
        "default",
        "title",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "pattern",
        "minItems",
        "maxItems",
        "multipleOf",
    }
)


class BudgetExceededError(RuntimeError):
    pass


class RouterError(RuntimeError):
    pass


@dataclass(frozen=True)
class _TierEndpoint:
    prefix: str
    model: str
    sanitized_base_url: str
    client: Any
    owns_client: bool
    input_usd_per_1m: float
    output_usd_per_1m: float
    estimated_paid_input_usd_per_1m: float
    estimated_paid_output_usd_per_1m: float


@dataclass(frozen=True)
class _TierConfig:
    primary: _TierEndpoint | None
    fallback: _TierEndpoint | None
    max_attempts: int
    max_output_tokens: int


def _sanitize_base_url(raw: str) -> str:
    parts = urlsplit(raw)
    if not parts.scheme or not parts.hostname:
        return ""
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


def _transform_schema_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_transform_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return {"$ref": node["$ref"]}

    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in _STRIPPED_SCHEMA_KEYS:
            continue
        if key in ("$defs", "properties") and isinstance(value, dict):
            out[key] = {k: _transform_schema_node(v) for k, v in value.items()}
        elif key == "items":
            out[key] = _transform_schema_node(value)
        elif key in ("anyOf", "oneOf", "allOf") and isinstance(value, list):
            out[key] = [_transform_schema_node(item) for item in value]
        else:
            out[key] = value

    if out.get("type") == "object" or "properties" in out:
        out["additionalProperties"] = False
        if isinstance(out.get("properties"), dict):
            out["required"] = list(out["properties"].keys())
    return out


def build_strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    raw = copy.deepcopy(model.model_json_schema())
    return _transform_schema_node(raw)


def _valid_token_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _extract_usage_tokens(usage: Any) -> tuple[int, int]:
    if usage is None:
        return (0, 0)
    in_tok = _valid_token_int(getattr(usage, "prompt_tokens", None))
    if in_tok is None:
        in_tok = _valid_token_int(getattr(usage, "input_tokens", None))
    out_tok = _valid_token_int(getattr(usage, "completion_tokens", None))
    if out_tok is None:
        out_tok = _valid_token_int(getattr(usage, "output_tokens", None))
    return (in_tok or 0, out_tok or 0)


def _compute_costs(
    ep: _TierEndpoint,
    input_tokens: int,
    output_tokens: int,
) -> tuple[float, float]:
    actual = (input_tokens / 1_000_000.0) * ep.input_usd_per_1m + (
        output_tokens / 1_000_000.0
    ) * ep.output_usd_per_1m
    paid = (input_tokens / 1_000_000.0) * ep.estimated_paid_input_usd_per_1m + (
        output_tokens / 1_000_000.0
    ) * ep.estimated_paid_output_usd_per_1m
    return actual, paid


def _current_totals(ledger: RunCostLedger) -> tuple[float, float]:
    # Sum raw CallRecord floats when ledger totals match them to avoid micro-call rounding drift
    # without overwriting pre-seeded ledger totals that lack backing records.
    if ledger.call_records:
        raw_actual = sum(r.actual_cost_usd for r in ledger.call_records)
        raw_paid = sum(r.estimated_paid_equiv_usd for r in ledger.call_records)
        cur_actual = (
            raw_actual if round(raw_actual, 6) == ledger.actual_cost_usd else ledger.actual_cost_usd
        )
        cur_paid = (
            raw_paid
            if round(raw_paid, 6) == ledger.estimated_paid_equiv_usd
            else ledger.estimated_paid_equiv_usd
        )
        return cur_actual, cur_paid
    return ledger.actual_cost_usd, ledger.estimated_paid_equiv_usd


def _record_usage(
    *,
    ep: _TierEndpoint,
    ledger: RunCostLedger,
    node: str,
    tier: TierName,
    input_tokens: int,
    output_tokens: int,
    latency_ms: int,
    rate_limit_wait_ms: int,
    fallback_used: bool,
    schema_repaired: bool,
) -> None:
    actual_cost, paid_cost = _compute_costs(ep, input_tokens, output_tokens)
    record = CallRecord(
        node=node,
        tier=tier,
        model=ep.model,
        base_url=ep.sanitized_base_url,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        actual_cost_usd=actual_cost,
        estimated_paid_equiv_usd=paid_cost,
        latency_ms=latency_ms,
        rate_limit_wait_ms=rate_limit_wait_ms,
        fallback_used=fallback_used,
        schema_repaired=schema_repaired,
    )
    prior_actual, prior_paid = _current_totals(ledger)
    ledger.call_records.append(record)
    ledger.actual_cost_usd = round(prior_actual + actual_cost, 6)
    ledger.estimated_paid_equiv_usd = round(prior_paid + paid_cost, 6)
    ledger.total_input_tokens += input_tokens
    ledger.total_output_tokens += output_tokens


def _extract_content(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError("LLM response contained no choices")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM response message content must be a non-empty string")
    return content


@dataclass(frozen=True)
class _EndpointSpec:
    prefix: str
    base_url: str
    api_key: str
    model: str
    headers: dict[str, str]
    timeout_s: float
    input_usd_per_1m: float
    output_usd_per_1m: float
    estimated_paid_input_usd_per_1m: float
    estimated_paid_output_usd_per_1m: float


def _parse_endpoint_spec(
    settings: Settings,
    prefix: str,
    *,
    timeout_s: float,
) -> _EndpointSpec | None:
    attr = prefix.lower()
    base_url = getattr(settings, f"{attr}_base_url")
    api_key = getattr(settings, f"{attr}_api_key")
    model = getattr(settings, f"{attr}_model")
    fields = (base_url, api_key, model)
    set_count = sum(1 for item in fields if item is not None)
    if set_count == 0:
        return None
    if set_count != 3:
        raise ValueError(f"{prefix} is partially configured; base_url, api_key, and model required")
    headers = parse_extra_headers(
        getattr(settings, f"{attr}_extra_headers_json"),
        env_name=f"{prefix}_EXTRA_HEADERS_JSON",
    )
    return _EndpointSpec(
        prefix=prefix,
        base_url=base_url,
        api_key=api_key,
        model=model,
        headers=headers,
        timeout_s=timeout_s,
        input_usd_per_1m=getattr(settings, f"{attr}_input_usd_per_1m"),
        output_usd_per_1m=getattr(settings, f"{attr}_output_usd_per_1m"),
        estimated_paid_input_usd_per_1m=getattr(
            settings, f"{attr}_estimated_paid_input_usd_per_1m"
        ),
        estimated_paid_output_usd_per_1m=getattr(
            settings, f"{attr}_estimated_paid_output_usd_per_1m"
        ),
    )


def _parse_tier_specs(
    settings: Settings,
    tier: TierName,
    *,
    require_primary: bool = False,
) -> tuple[_EndpointSpec | None, _EndpointSpec | None]:
    prefix = tier.upper()
    timeout_s = settings.triage_timeout_s if tier == "triage" else settings.patch_timeout_s
    primary_spec = _parse_endpoint_spec(settings, f"{prefix}_PRIMARY", timeout_s=timeout_s)
    fallback_spec = _parse_endpoint_spec(settings, f"{prefix}_FALLBACK", timeout_s=timeout_s)
    if fallback_spec is not None and primary_spec is None:
        raise ValueError(f"{prefix}_FALLBACK cannot be configured without {prefix}_PRIMARY")
    if require_primary and primary_spec is None:
        raise ValueError(f"{prefix}_PRIMARY is required (base_url, api_key, and model)")
    return primary_spec, fallback_spec


def validate_tier_config(
    settings: Settings,
    tiers: Sequence[TierName] = ("triage", "patch"),
) -> None:
    for tier in tiers:
        _parse_tier_specs(settings, tier, require_primary=True)


def _instantiate_endpoint(
    spec: _EndpointSpec | None,
    *,
    client_factory: Callable[..., Any],
) -> _TierEndpoint | None:
    if spec is None:
        return None
    client = client_factory(
        base_url=spec.base_url,
        api_key=spec.api_key,
        default_headers=spec.headers or None,
        timeout=spec.timeout_s,
        max_retries=0,
    )
    return _TierEndpoint(
        prefix=spec.prefix,
        model=spec.model,
        sanitized_base_url=_sanitize_base_url(spec.base_url),
        client=client,
        owns_client=True,
        input_usd_per_1m=spec.input_usd_per_1m,
        output_usd_per_1m=spec.output_usd_per_1m,
        estimated_paid_input_usd_per_1m=spec.estimated_paid_input_usd_per_1m,
        estimated_paid_output_usd_per_1m=spec.estimated_paid_output_usd_per_1m,
    )


class ModelRouter:
    def __init__(
        self,
        tiers: Mapping[TierName, _TierConfig],
        *,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
        jitter_fn: Callable[[], float] = lambda: random.uniform(0.0, _MAX_JITTER_S),
    ) -> None:
        self._tiers = dict(tiers)
        self._sleep_fn = sleep_fn
        self._now_fn = now_fn
        self._jitter_fn = jitter_fn

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        client_factory: Callable[..., Any] = openai.AsyncOpenAI,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
        jitter_fn: Callable[[], float] = lambda: random.uniform(0.0, _MAX_JITTER_S),
    ) -> Self:
        triage_primary_spec, triage_fallback_spec = _parse_tier_specs(settings, "triage")
        patch_primary_spec, patch_fallback_spec = _parse_tier_specs(settings, "patch")

        triage_primary = _instantiate_endpoint(triage_primary_spec, client_factory=client_factory)
        triage_fallback = _instantiate_endpoint(triage_fallback_spec, client_factory=client_factory)
        patch_primary = _instantiate_endpoint(patch_primary_spec, client_factory=client_factory)
        patch_fallback = _instantiate_endpoint(patch_fallback_spec, client_factory=client_factory)

        return cls(
            {
                "triage": _TierConfig(
                    primary=triage_primary,
                    fallback=triage_fallback,
                    max_attempts=settings.triage_max_attempts,
                    max_output_tokens=settings.triage_max_output_tokens,
                ),
                "patch": _TierConfig(
                    primary=patch_primary,
                    fallback=patch_fallback,
                    max_attempts=settings.patch_max_attempts,
                    max_output_tokens=settings.patch_max_output_tokens,
                ),
            },
            sleep_fn=sleep_fn,
            now_fn=now_fn,
            jitter_fn=jitter_fn,
        )

    async def aclose(self) -> None:
        first_err: Exception | None = None
        for cfg in self._tiers.values():
            for ep in (cfg.primary, cfg.fallback):
                if ep is not None and ep.owns_client and hasattr(ep.client, "close"):
                    try:
                        await ep.client.close()
                    except Exception as exc:
                        if first_err is None:
                            first_err = exc
        if first_err is not None:
            raise first_err

    def _check_budget(
        self,
        ep: _TierEndpoint,
        messages: Sequence[Mapping[str, Any]],
        max_output_tokens: int,
        ledger: RunCostLedger,
    ) -> None:
        serialized = json.dumps(list(messages), ensure_ascii=False).encode("utf-8")
        est_input = math.ceil(len(serialized) / 4)
        est_actual, est_paid = _compute_costs(ep, est_input, max_output_tokens)
        cur_actual, cur_paid = _current_totals(ledger)
        cur_tokens = ledger.total_input_tokens + ledger.total_output_tokens

        if cur_actual + est_actual > ledger.max_budget_usd:
            raise BudgetExceededError(
                f"actual cost cap exceeded ({cur_actual + est_actual:.6f} > "
                f"{ledger.max_budget_usd:.6f})"
            )
        if cur_paid + est_paid > ledger.max_budget_usd:
            raise BudgetExceededError(
                f"estimated paid cost cap exceeded ({cur_paid + est_paid:.6f} > "
                f"{ledger.max_budget_usd:.6f})"
            )
        if cur_tokens + est_input + max_output_tokens > ledger.max_total_tokens:
            raise BudgetExceededError(
                f"token cap exceeded ({cur_tokens + est_input + max_output_tokens} > "
                f"{ledger.max_total_tokens})"
            )

    async def _call_endpoint(
        self,
        *,
        ep: _TierEndpoint,
        tier: TierName,
        node: str,
        messages: Sequence[Mapping[str, Any]],
        response_model: type[_ModelT],
        strict_schema: dict[str, Any],
        max_attempts: int,
        max_output_tokens: int,
        fallback_used: bool,
        ledger: RunCostLedger,
    ) -> tuple[_ModelT | None, str | None]:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__,
                "schema": strict_schema,
                "strict": True,
            },
        }
        msg_list = [dict(m) for m in messages]
        ep_wait_ms = 0
        response: Any | None = None
        latency_ms = 0

        for attempt in range(1, max_attempts + 1):
            self._check_budget(ep, msg_list, max_output_tokens, ledger)
            t0 = time.perf_counter()
            try:
                response = await ep.client.chat.completions.create(
                    model=ep.model,
                    messages=msg_list,
                    response_format=response_format,
                )
                latency_ms = max(0, round((time.perf_counter() - t0) * 1000))
                break
            except openai.RateLimitError as exc:
                if attempt >= max_attempts:
                    return None, f"{ep.prefix}: HTTP 429 after {attempt} attempt(s)"
                wait_s = _retry_delay_s(
                    getattr(exc, "response", None),
                    attempt,
                    now_fn=self._now_fn,
                    jitter_fn=self._jitter_fn,
                )
                wait_ms = round(wait_s * 1000)
                await self._sleep_fn(wait_s)
                ep_wait_ms += wait_ms
                ledger.rate_limit_wait_ms += wait_ms
            except openai.APIStatusError as exc:
                if exc.status_code in (400, 422):
                    raise RouterError(f"{ep.prefix}: non-retryable HTTP {exc.status_code}") from exc
                if exc.status_code in (401, 403, 404):
                    return None, f"{ep.prefix}: HTTP {exc.status_code}"
                if exc.status_code >= 500:
                    if attempt >= max_attempts:
                        return None, f"{ep.prefix}: HTTP {exc.status_code} after {attempt} attempts"
                    wait_s = _retry_delay_s(
                        getattr(exc, "response", None),
                        attempt,
                        now_fn=self._now_fn,
                        jitter_fn=self._jitter_fn,
                    )
                    await self._sleep_fn(wait_s)
                    continue
                raise RouterError(f"{ep.prefix}: non-retryable HTTP {exc.status_code}") from exc
            except (openai.APITimeoutError, openai.APIConnectionError) as exc:
                if attempt >= max_attempts:
                    return None, f"{ep.prefix}: {type(exc).__name__} after {attempt} attempt(s)"
                wait_s = _retry_delay_s(
                    None,
                    attempt,
                    now_fn=self._now_fn,
                    jitter_fn=self._jitter_fn,
                )
                await self._sleep_fn(wait_s)

        assert response is not None
        in_tok, out_tok = _extract_usage_tokens(getattr(response, "usage", None))
        _record_usage(
            ep=ep,
            ledger=ledger,
            node=node,
            tier=tier,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            rate_limit_wait_ms=ep_wait_ms,
            fallback_used=fallback_used,
            schema_repaired=False,
        )

        raw_content: str | None = None
        try:
            raw_content = _extract_content(response)
            return response_model.model_validate_json(raw_content), None
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            first_error = str(exc)

        repair_messages = list(msg_list)
        if raw_content is not None:
            repair_messages.append({"role": "assistant", "content": raw_content})
        repair_messages.append(
            {
                "role": "user",
                "content": (
                    f"Your previous output failed JSON schema validation: {first_error}. "
                    f"Return strictly valid JSON matching {response_model.__name__}."
                ),
            }
        )
        self._check_budget(ep, repair_messages, max_output_tokens, ledger)
        t0 = time.perf_counter()
        try:
            repair_resp = await ep.client.chat.completions.create(
                model=ep.model,
                messages=repair_messages,
                response_format=response_format,
            )
            repair_latency_ms = max(0, round((time.perf_counter() - t0) * 1000))
        except openai.APIStatusError as exc:
            if exc.status_code in (400, 422):
                raise RouterError(
                    f"{ep.prefix}: non-retryable HTTP {exc.status_code} on schema repair"
                ) from exc
            if exc.status_code in (401, 403, 404, 429) or exc.status_code >= 500:
                return None, f"{ep.prefix}: HTTP {exc.status_code} on schema repair"
            raise RouterError(
                f"{ep.prefix}: non-retryable HTTP {exc.status_code} on schema repair"
            ) from exc
        except (openai.APITimeoutError, openai.APIConnectionError) as exc:
            return None, f"{ep.prefix}: {type(exc).__name__} on schema repair"

        r_in, r_out = _extract_usage_tokens(getattr(repair_resp, "usage", None))
        _record_usage(
            ep=ep,
            ledger=ledger,
            node=node,
            tier=tier,
            input_tokens=r_in,
            output_tokens=r_out,
            latency_ms=repair_latency_ms,
            rate_limit_wait_ms=0,
            fallback_used=fallback_used,
            schema_repaired=True,
        )
        try:
            repaired_content = _extract_content(repair_resp)
            return response_model.model_validate_json(repaired_content), None
        except ValidationError as exc:
            count = exc.error_count()
            return (
                None,
                f"{ep.prefix}: schema validation failed after repair ({count} error(s))",
            )
        except (json.JSONDecodeError, ValueError) as exc:
            return None, f"{ep.prefix}: schema validation failed after repair: {type(exc).__name__}"

    async def complete_structured(
        self,
        tier: TierName,
        node: str,
        messages: Sequence[Mapping[str, Any]],
        response_model: type[_ModelT],
        ledger: RunCostLedger,
    ) -> _ModelT:
        cfg = self._tiers.get(tier)
        if cfg is None or cfg.primary is None:
            raise ValueError(f"tier {tier!r} is not configured")
        strict_schema = build_strict_json_schema(response_model)
        endpoints: list[tuple[_TierEndpoint, bool]] = [(cfg.primary, False)]
        if cfg.fallback is not None:
            endpoints.append((cfg.fallback, True))

        errors: list[str] = []
        for ep, fallback_used in endpoints:
            result, err = await self._call_endpoint(
                ep=ep,
                tier=tier,
                node=node,
                messages=messages,
                response_model=response_model,
                strict_schema=strict_schema,
                max_attempts=cfg.max_attempts,
                max_output_tokens=cfg.max_output_tokens,
                fallback_used=fallback_used,
                ledger=ledger,
            )
            if result is not None:
                return result
            if err is not None:
                errors.append(err)

        raise RouterError(f"tier {tier!r} failed: {'; '.join(errors)}")
