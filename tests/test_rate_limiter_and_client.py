"""Tests for AsyncRateLimiter, MockLLMClient determinism, and OpenAICompatibleClient retries."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from openai import RateLimitError

from adaptiverouter.clients import AsyncRateLimiter, MockLLMClient, OpenAICompatibleClient
from adaptiverouter.config import ProviderConfig, load_app_config
from adaptiverouter.judges.prompts import build_layer1_messages
from adaptiverouter.registry import ModelRegistry
from adaptiverouter.types import LLMRequest


async def test_rate_limiter_enforces_concurrency_and_rpm_window() -> None:
    limiter = AsyncRateLimiter(rpm_limit=3, max_concurrency=2, window_seconds=0.12)
    active = 0
    peak_active = 0

    async def worker() -> None:
        nonlocal active, peak_active
        async with limiter.acquire():
            active += 1
            peak_active = max(peak_active, active)
            await asyncio.sleep(0.02)
            active -= 1

    t0 = time.monotonic()
    await asyncio.gather(*(worker() for _ in range(5)))
    elapsed = time.monotonic() - t0

    assert peak_active <= 2
    assert limiter.total_acquired == 5
    # 5 calls at 3 per 0.12s window requires at least one window wait.
    assert elapsed >= 0.10


async def test_mock_client_is_deterministic_and_emits_valid_json() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = ModelRegistry(cfg.models)
    c1 = MockLLMClient(reg, seed=99)
    c2 = MockLLMClient(reg, seed=99)

    req = LLMRequest(
        model_id="qwen4-35b-a3b",
        messages=build_layer1_messages("Solve the quadratic equation x^2 - 5x + 6 = 0"),
        response_format_json=True,
    )
    r1 = await c1.complete(req)
    r2 = await c2.complete(req)

    assert r1.text == r2.text
    assert r1.cost_usd == r2.cost_usd
    assert r1.latency_ms == r2.latency_ms

    payload = json.loads(r1.text)
    assert "answer" in payload
    assert 0.0 <= float(payload["self_score"]) <= 1.0


async def test_openai_compat_client_retries_on_429() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = ModelRegistry(cfg.models)
    provider = ProviderConfig(
        rpm_limit=100,
        max_concurrency=4,
        max_retries=2,
        timeout_s=10.0,
    )
    client = OpenAICompatibleClient(reg, provider, api_key="test-key")

    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="42"), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
    )
    http_req = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions")
    http_429 = httpx.Response(429, headers={"Retry-After": "0.01"}, request=http_req)
    err_429 = RateLimitError("rate limited", response=http_429, body=None)

    create_mock = AsyncMock(side_effect=[err_429, fake_resp])
    client._client.chat.completions.create = create_mock  # type: ignore[method-assign]

    res = await client.complete(
        LLMRequest(
            model_id="inkling-2-mini",
            messages=build_layer1_messages("What is 6*7?", enable_self_assessment=False),
        )
    )
    await client.aclose()

    assert create_mock.call_count == 2
    assert res.text == "42"
    assert res.prompt_tokens == 20
    assert res.completion_tokens == 5
    assert res.cost_usd > 0.0


async def test_reasoning_max_tokens_floor_and_no_blind_retry_on_empty_200() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = ModelRegistry(cfg.models)
    provider = ProviderConfig(
        rpm_limit=100,
        max_concurrency=4,
        max_retries=3,
        timeout_s=50.0,
    )
    client = OpenAICompatibleClient(reg, provider, api_key="test-key")

    empty_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="", reasoning_content=""),
                finish_reason="length",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=30, completion_tokens=50),
    )
    create_mock = AsyncMock(return_value=empty_resp)
    client._client.chat.completions.create = create_mock  # type: ignore[method-assign]

    res = await client.complete(
        LLMRequest(
            model_id="nemotron-3.5-lightning-30b",  # is_reasoning=True, max_tokens=4096
            messages=build_layer1_messages("Solve 2+2", enable_self_assessment=False),
            max_tokens=128,  # Too small; should be raised to reasoning floor/spec max_tokens.
        )
    )
    await client.aclose()

    # Must NOT blindly retry HTTP 200 empty content.
    assert create_mock.call_count == 1
    sent_kwargs = create_mock.call_args.kwargs
    assert sent_kwargs["max_tokens"] >= 4096
    assert sent_kwargs["timeout"] == 50.0
    assert res.text == ""
    assert res.metadata["empty_content"] is True


async def test_per_request_timeout_enforced_with_bounded_retries() -> None:
    import pytest

    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = ModelRegistry(cfg.models)
    provider = ProviderConfig(
        rpm_limit=100,
        max_concurrency=4,
        max_retries=4,
        timeout_s=0.05,
    )
    client = OpenAICompatibleClient(
        reg,
        provider,
        api_key="test-key",
        max_timeout_retries=0,
    )

    async def slow_call(**_kwargs):
        await asyncio.sleep(5.0)

    client._client.chat.completions.create = slow_call  # type: ignore[method-assign]

    with pytest.raises(TimeoutError, match="exceeded per-request timeout"):
        await client.complete(
            LLMRequest(
                model_id="inkling-2-mini",
                messages=build_layer1_messages("Hi", enable_self_assessment=False),
            )
        )
    await client.aclose()
