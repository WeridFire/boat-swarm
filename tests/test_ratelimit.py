from __future__ import annotations

import asyncio
import datetime as dt
import email.utils
import json
import random
import time

import pytest
import urllib3
import urllib3.exceptions
from boat_sdk.exceptions import (
    ApiException,
    BadRequestException,
    NotFoundException,
    ServiceException,
    UnauthorizedException,
)

from boat_swarm.errors import (
    extract_retry_after,
    format_error_summary,
    is_rate_limit_error,
    is_retryable_error,
)
from boat_swarm.ratelimit import StartRateLimiter, compute_backoff_delay


async def test_start_rate_limiter_paces_starts() -> None:
    # 600 starts/min = 10 starts/sec => 0.1s per token
    limiter = StartRateLimiter(max_starts_per_minute=600.0, burst=1)
    timestamps: list[float] = []

    async def worker() -> None:
        await limiter.acquire()
        timestamps.append(time.monotonic())

    await asyncio.gather(*(worker() for _ in range(4)))
    timestamps.sort()

    total_span = timestamps[-1] - timestamps[0]
    # 4 acquisitions with burst=1 require 3 intervals of 0.1s (~0.3s total).
    assert total_span >= 0.25


async def test_start_rate_limiter_penalize_delays_next_acquire() -> None:
    limiter = StartRateLimiter(max_starts_per_minute=6000.0, burst=5)
    await limiter.acquire()
    limiter.penalize(0.12)

    t0 = time.monotonic()
    await limiter.acquire()
    elapsed = time.monotonic() - t0
    assert elapsed >= 0.09


def test_compute_backoff_delay_honors_retry_after() -> None:
    rng = random.Random(0)
    delay = compute_backoff_delay(
        attempt=1,
        base_delay_s=0.1,
        max_delay_s=10.0,
        retry_after_s=1.5,
        rng=rng,
    )
    assert delay >= 1.5
    assert delay <= 2.0


def test_compute_backoff_delay_exponential_and_capped() -> None:
    rng = random.Random(1)
    d1 = compute_backoff_delay(1, base_delay_s=1.0, max_delay_s=5.0, jitter_ratio=0.0, rng=rng)
    d2 = compute_backoff_delay(2, base_delay_s=1.0, max_delay_s=5.0, jitter_ratio=0.0, rng=rng)
    d4 = compute_backoff_delay(4, base_delay_s=1.0, max_delay_s=5.0, jitter_ratio=0.0, rng=rng)
    assert d1 == pytest.approx(1.0)
    assert d2 == pytest.approx(2.0)
    assert d4 == pytest.approx(5.0)


def test_error_classification_and_retry_after_extraction() -> None:
    exc_429 = ApiException(status=429, reason="Too Many Requests")
    exc_429.headers = {"retry-after": "2.5"}
    assert is_rate_limit_error(exc_429)
    assert is_retryable_error(exc_429)
    assert extract_retry_after(exc_429) == pytest.approx(2.5)

    future = dt.datetime.now(dt.UTC) + dt.timedelta(seconds=30)
    exc_date = ApiException(status=429, reason="Too Many Requests")
    exc_date.headers = {"Retry-After": email.utils.format_datetime(future)}
    parsed = extract_retry_after(exc_date)
    assert parsed is not None
    assert 20.0 <= parsed <= 35.0

    exc_body = ApiException(
        status=429,
        reason="Too Many Requests",
        body=json.dumps({"code": "rate_limited", "retryAfterSeconds": 4}),
    )
    assert extract_retry_after(exc_body) == pytest.approx(4.0)
    assert "429" in format_error_summary(exc_body)
    assert "rate_limited" in format_error_summary(exc_body)

    assert is_retryable_error(ServiceException(status=503, reason="Service Unavailable"))
    pool = urllib3.HTTPConnectionPool("boat.dev")
    assert is_retryable_error(urllib3.exceptions.ReadTimeoutError(pool, "/", "timeout"))
    assert not is_retryable_error(BadRequestException(status=400, reason="Bad Request"))
    assert not is_retryable_error(UnauthorizedException(status=401, reason="Unauthorized"))
    assert not is_retryable_error(NotFoundException(status=404, reason="Not Found"))
    assert not is_retryable_error(asyncio.CancelledError())
    assert not is_retryable_error(ValueError("bad input"))
    assert is_retryable_error(ValueError("retry me"), extra_types=(ValueError,))
