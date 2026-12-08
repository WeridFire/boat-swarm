"""``boat-swarm``: asyncio fan-out and parallel sandbox orchestration on ``boat-sdk``."""

from __future__ import annotations

from boat_swarm.adapter import AsyncBoatAdapter, BoatAdapter, SandboxHandle
from boat_swarm.errors import (
    BoatSwarmError,
    SandboxStartupError,
    extract_retry_after,
    is_rate_limit_error,
    is_retryable_error,
)
from boat_swarm.mock import MockBoatAdapter
from boat_swarm.ratelimit import StartRateLimiter, compute_backoff_delay
from boat_swarm.reporter import SwarmReporter
from boat_swarm.swarm import BoatSwarm
from boat_swarm.types import (
    CommandResult,
    EventKind,
    PromptResult,
    SandboxInfo,
    SwarmConfig,
    SwarmEvent,
    SwarmRunResult,
    TaskResult,
    TaskStatus,
    WorkerContext,
)

__all__ = [
    "AsyncBoatAdapter",
    "BoatAdapter",
    "BoatSwarm",
    "BoatSwarmError",
    "CommandResult",
    "EventKind",
    "MockBoatAdapter",
    "PromptResult",
    "SandboxHandle",
    "SandboxInfo",
    "SandboxStartupError",
    "StartRateLimiter",
    "SwarmConfig",
    "SwarmEvent",
    "SwarmReporter",
    "SwarmRunResult",
    "TaskResult",
    "TaskStatus",
    "WorkerContext",
    "compute_backoff_delay",
    "extract_retry_after",
    "is_rate_limit_error",
    "is_retryable_error",
]
