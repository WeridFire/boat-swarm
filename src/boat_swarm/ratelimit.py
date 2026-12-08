"""Async token-bucket start pacing and jittered exponential backoff."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable


class StartRateLimiter:
    """Zero-dependency async token-bucket pacer for sandbox starts.

    Uses :func:`time.monotonic` and an :class:`asyncio.Lock` so concurrent tasks
    never burst past ``max_starts_per_minute``.
    """

    def __init__(
        self,
        max_starts_per_minute: float,
        *,
        burst: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_starts_per_minute <= 0:
            raise ValueError("max_starts_per_minute must be > 0.")
        if burst < 1:
            raise ValueError("burst must be >= 1.")

        self._rate_per_second = max_starts_per_minute / 60.0
        self._capacity = float(burst)
        self._tokens = float(burst)
        self._clock = clock
        self._last_refill = clock()
        self._cooldown_until = 0.0
        self._lock = asyncio.Lock()

    @property
    def max_starts_per_minute(self) -> float:
        return self._rate_per_second * 60.0

    @property
    def burst(self) -> int:
        return int(self._capacity)

    def penalize(self, delay_s: float) -> None:
        """Push back the next allowed start by at least *delay_s* seconds.

        Called when the upstream API returns a 429 with ``Retry-After`` so other
        queued tasks do not immediately hammer the endpoint during cooldown.
        """
        if delay_s <= 0:
            return
        target = self._clock() + delay_s
        if target > self._cooldown_until:
            self._cooldown_until = target

    async def acquire(self) -> None:
        """Wait until one start token is available and consume it."""
        async with self._lock:
            while True:
                now = self._clock()
                elapsed = max(0.0, now - self._last_refill)
                self._tokens = min(
                    self._capacity,
                    self._tokens + elapsed * self._rate_per_second,
                )
                self._last_refill = now

                cooldown_wait = max(0.0, self._cooldown_until - now)
                token_wait = (
                    0.0 if self._tokens >= 1.0 else (1.0 - self._tokens) / self._rate_per_second
                )
                wait_s = max(cooldown_wait, token_wait)
                if wait_s <= 0.0:
                    self._tokens -= 1.0
                    return
                await asyncio.sleep(wait_s)


def compute_backoff_delay(
    attempt: int,
    *,
    base_delay_s: float,
    max_delay_s: float,
    retry_after_s: float | None = None,
    jitter_ratio: float = 0.25,
    rng: random.Random | None = None,
) -> float:
    """Compute exponential backoff with jitter, honoring ``Retry-After``."""
    generator = rng if rng is not None else random
    multiplier = float(1 << min(max(0, attempt - 1), 30))
    exp_delay = min(max_delay_s, base_delay_s * multiplier)

    if retry_after_s is not None:
        floor_delay = max(0.0, retry_after_s)
        jitter = (
            float(generator.uniform(0.0, min(floor_delay * jitter_ratio, 0.5)))
            if floor_delay > 0
            else 0.0
        )
        return max(floor_delay, exp_delay) + jitter

    if exp_delay <= 0.0:
        return 0.0
    low = max(0.0, exp_delay * (1.0 - jitter_ratio))
    high = min(max_delay_s, exp_delay * (1.0 + jitter_ratio))
    return float(generator.uniform(low, max(low, high)))
