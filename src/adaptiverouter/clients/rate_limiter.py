"""Async RPM sliding-window rate limiter and concurrency semaphore.

Designed for strict free-tier API caps (such as NVIDIA NIM's ~40 RPM limit)
while maximizing safe parallelism across concurrent proposer layers.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager


class AsyncRateLimiter:
    """Bounds both concurrent in-flight calls and requests per minute (RPM)."""

    def __init__(
        self,
        *,
        rpm_limit: int = 36,
        max_concurrency: int = 4,
        window_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if rpm_limit < 1:
            raise ValueError("rpm_limit must be >= 1")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")

        self.rpm_limit = rpm_limit
        self.max_concurrency = max_concurrency
        self.window_seconds = window_seconds
        self._clock = clock or time.monotonic
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._lock = asyncio.Lock()
        self._timestamps: deque[float] = deque()
        self.total_acquired = 0
        self.total_wait_seconds = 0.0

    async def _wait_for_rpm_slot(self) -> None:
        while True:
            async with self._lock:
                now = self._clock()
                cutoff = now - self.window_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()

                if len(self._timestamps) < self.rpm_limit:
                    self._timestamps.append(now)
                    self.total_acquired += 1
                    return

                wait_time = (self._timestamps[0] + self.window_seconds) - now

            if wait_time > 0:
                self.total_wait_seconds += wait_time
                await asyncio.sleep(wait_time)

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[None]:
        """Acquire both a concurrency slot and an RPM window slot."""
        async with self._semaphore:
            await self._wait_for_rpm_slot()
            yield
