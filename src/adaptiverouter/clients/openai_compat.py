"""OpenAI-compatible async client tailored for NVIDIA NIM and other providers."""

from __future__ import annotations

import asyncio
import os
import random
import time
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from adaptiverouter.clients.rate_limiter import AsyncRateLimiter
from adaptiverouter.config import ProviderConfig
from adaptiverouter.registry import ModelRegistry
from adaptiverouter.types import LLMRequest, LLMResponse

MIN_REASONING_MAX_TOKENS = 2048


def _extract_retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    val = headers.get("retry-after") or headers.get("Retry-After")
    if not val:
        return None
    try:
        return max(0.0, float(val))
    except ValueError:
        return None


class OpenAICompatibleClient:
    """Async client for any OpenAI-compatible chat completions API (e.g., NVIDIA NIM).

    Features:
    - Sliding-window RPM rate limiting + concurrency semaphore.
    - Explicit per-request timeout guard (default 50s, enforced at httpx + asyncio levels).
    - Reasoning-model max_tokens floor so reasoning_content does not starve final content.
    - Zero blind retries on HTTP 200 empty content; bounded retries on transient 429/5xx/timeouts.
    - Automatic reference cost estimation and optional live telemetry updates.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        provider_config: ProviderConfig,
        *,
        api_key: str | None = None,
        rate_limiter: AsyncRateLimiter | None = None,
        update_priors_telemetry: bool = True,
        min_reasoning_max_tokens: int = MIN_REASONING_MAX_TOKENS,
        max_timeout_retries: int = 0,
    ) -> None:
        self._registry = registry
        self._config = provider_config
        self._min_reasoning_max_tokens = min_reasoning_max_tokens
        self._max_timeout_retries = max(0, max_timeout_retries)

        resolved_key = api_key or os.getenv(provider_config.api_key_env, "")
        if not resolved_key:
            raise ValueError(
                f"Missing API key. Set {provider_config.api_key_env} in your .env file "
                "or pass api_key explicitly (or run with --mode mock)."
            )

        timeout_s = float(provider_config.timeout_s)
        self._http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                timeout_s,
                connect=min(15.0, timeout_s),
                read=timeout_s,
                write=min(30.0, timeout_s),
                pool=min(15.0, timeout_s),
            ),
        )
        self._client = AsyncOpenAI(
            api_key=resolved_key,
            base_url=provider_config.base_url,
            http_client=self._http_client,
            max_retries=0,  # Managed explicitly alongside our RPM rate limiter.
        )
        self._limiter = rate_limiter or AsyncRateLimiter(
            rpm_limit=provider_config.rpm_limit,
            max_concurrency=provider_config.max_concurrency,
        )
        self._update_telemetry = update_priors_telemetry

    def _effective_max_tokens(self, request: LLMRequest) -> int:
        spec = self._registry.get(request.model_id)
        requested = request.max_tokens or spec.max_tokens
        if spec.is_reasoning:
            return max(requested, spec.max_tokens, self._min_reasoning_max_tokens)
        return requested

    async def complete(self, request: LLMRequest) -> LLMResponse:
        spec = self._registry.get(request.model_id)
        max_tokens = self._effective_max_tokens(request)
        messages = [{"role": m.role, "content": m.content} for m in request.messages]

        kwargs: dict[str, Any] = {
            "model": spec.api_model,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": max_tokens,
            "timeout": self._config.timeout_s,
        }
        if request.response_format_json:
            kwargs["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        total_queue_wait_ms = 0.0
        timeout_attempts = 0
        hard_timeout = self._config.timeout_s + 2.0

        for attempt in range(self._config.max_retries + 1):
            try:
                t_wait = time.perf_counter()
                async with self._limiter.acquire():
                    total_queue_wait_ms += (time.perf_counter() - t_wait) * 1000.0
                    t0 = time.perf_counter()
                    completion = await asyncio.wait_for(
                        self._client.chat.completions.create(**kwargs),
                        timeout=hard_timeout,
                    )
                    latency_ms = (time.perf_counter() - t0) * 1000.0

                # HTTP 200 received: never blindly retry empty content (avoids wasting quota).
                choice = completion.choices[0]
                text = (choice.message.content or "").strip()
                used_reasoning_fallback = False
                if not text:
                    reasoning_text = str(
                        getattr(choice.message, "reasoning_content", "") or ""
                    ).strip()
                    if reasoning_text:
                        text = reasoning_text
                        used_reasoning_fallback = True

                usage = completion.usage
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                cost_usd = spec.estimate_cost_usd(prompt_tokens, completion_tokens)

                if self._update_telemetry:
                    self._registry.priors.observe(
                        spec.id,
                        latency_ms=latency_ms,
                        success=bool(text),
                    )

                return LLMResponse(
                    model_id=spec.id,
                    api_model=spec.api_model,
                    text=text,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=latency_ms,
                    queue_wait_ms=total_queue_wait_ms,
                    cost_usd=cost_usd,
                    finish_reason=choice.finish_reason or "stop",
                    metadata={
                        "used_reasoning_fallback": used_reasoning_fallback,
                        "empty_content": not bool(text),
                        "effective_max_tokens": max_tokens,
                    },
                )

            except APIStatusError as exc:
                # Some NIM models reject response_format={"type": "json_object"}.
                if (
                    exc.status_code == 400
                    and "response_format" in kwargs
                    and attempt == 0
                ):
                    kwargs.pop("response_format", None)
                    continue

                retryable = exc.status_code in {408, 409, 429} or exc.status_code >= 500
                if not retryable or attempt >= self._config.max_retries:
                    raise
                last_err = exc
                delay = _extract_retry_after(exc)
                if delay is None:
                    delay = min(30.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.75))
                await asyncio.sleep(delay)

            except (APITimeoutError, TimeoutError) as exc:
                if self._update_telemetry:
                    self._registry.priors.observe(
                        spec.id,
                        latency_ms=self._config.timeout_s * 1000.0,
                        success=False,
                    )
                timeout_attempts += 1
                if (
                    timeout_attempts > self._max_timeout_retries
                    or attempt >= self._config.max_retries
                ):
                    raise TimeoutError(
                        f"Request to {spec.api_model} exceeded per-request timeout "
                        f"({self._config.timeout_s:.0f}s)"
                    ) from exc
                last_err = exc
                await asyncio.sleep(min(5.0, 1.5 * timeout_attempts))

            except (RateLimitError, APIConnectionError) as exc:
                if attempt >= self._config.max_retries:
                    raise
                last_err = exc
                delay = _extract_retry_after(exc)
                if delay is None:
                    delay = min(30.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.75))
                await asyncio.sleep(delay)

        assert last_err is not None
        raise last_err

    async def list_remote_models(self) -> list[str]:
        """Fetch live model slugs from the provider's /v1/models endpoint."""
        async with self._limiter.acquire():
            page = await asyncio.wait_for(
                self._client.models.list(),
                timeout=self._config.timeout_s,
            )
        return sorted({m.id for m in page.data})

    async def aclose(self) -> None:
        await self._client.close()
        await self._http_client.aclose()
