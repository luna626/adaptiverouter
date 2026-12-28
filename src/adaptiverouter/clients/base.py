"""Provider-agnostic async LLM client protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from adaptiverouter.types import LLMRequest, LLMResponse


@runtime_checkable
class LLMClient(Protocol):
    """Minimal provider-agnostic interface for chat completion backends."""

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Execute a single chat completion request."""
        ...

    async def aclose(self) -> None:
        """Release any underlying HTTP/connection resources."""
        ...
