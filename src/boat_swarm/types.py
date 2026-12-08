"""Core configuration, event, and result data models for ``boat-swarm``."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from boat_swarm.adapter import SandboxHandle

TInput = TypeVar("TInput")
TOutput = TypeVar("TOutput")


class TaskStatus(StrEnum):
    """Final outcome of a single swarm task."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EventKind(StrEnum):
    """Structured lifecycle events emitted during a swarm run."""

    RUN_STARTED = "run_started"
    TASK_QUEUED = "task_queued"
    TASK_STARTING = "task_starting"
    TASK_RUNNING = "task_running"
    TASK_RETRYING = "task_retrying"
    TASK_SUCCEEDED = "task_succeeded"
    TASK_FAILED = "task_failed"
    TASK_CANCELLED = "task_cancelled"
    SANDBOX_CLEANED = "sandbox_cleaned"
    SANDBOX_KEPT_ALIVE = "sandbox_kept_alive"
    ABORT_REQUESTED = "abort_requested"
    RUN_FINISHED = "run_finished"


@dataclass(frozen=True, slots=True)
class SandboxInfo:
    """Normalized metadata for a boat.dev sandbox."""

    id: str
    state: str
    name: str | None = None
    url: str | None = None
    sandbox_type: str | None = None


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Normalized result of executing a shell command inside a sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    command_id: str | None = None

    @property
    def ok(self) -> bool:
        return not self.timed_out and self.exit_code == 0


@dataclass(frozen=True, slots=True)
class PromptResult:
    """Normalized result of running an agent prompt inside a sandbox."""

    prompt_id: str
    status: str
    conversation_id: str | None = None
    output: str | None = None


@dataclass(frozen=True, slots=True)
class SwarmEvent:
    """Structured event delivered to ``SwarmConfig.on_event``."""

    kind: EventKind
    timestamp: float
    task_index: int | None = None
    sandbox_id: str | None = None
    attempt: int | None = None
    max_attempts: int | None = None
    duration_s: float | None = None
    retry_delay_s: float | None = None
    total_tasks: int | None = None
    active_concurrency: int | None = None
    message: str | None = None
    error: str | None = None


@dataclass(slots=True)
class SwarmConfig:
    """Configuration for a :class:`BoatSwarm` execution."""

    from_snapshot: str | None = None
    fork_from: str | None = None
    max_concurrency: int = 10
    max_starts_per_minute: float = 10.0
    start_burst: int = 1
    max_retries: int = 3
    retry_base_delay_s: float = 1.0
    retry_max_delay_s: float = 60.0
    task_timeout_s: float | None = None
    ready_timeout_s: float = 300.0
    ready_poll_interval_s: float = 1.5
    shutdown_timeout_s: float = 30.0
    keep_alive_on_failure: bool = False
    delete_on_cleanup: bool = False
    cleanup_on_exit: bool = True
    sandbox_type: str | None = None
    ttl_seconds: int | None = 1800
    sandbox_labels: dict[str, str] | None = None
    sandbox_env: dict[str, str] | None = None
    environment: str | None = None
    no_env: bool = False
    snapshots: bool = True
    retry_exceptions: tuple[type[BaseException], ...] = ()
    on_event: Callable[[SwarmEvent], None] | None = None

    def __post_init__(self) -> None:
        if self.from_snapshot and self.fork_from:
            raise ValueError("Set either 'from_snapshot' or 'fork_from', not both.")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1.")
        if self.max_starts_per_minute <= 0:
            raise ValueError("max_starts_per_minute must be > 0.")
        if self.start_burst < 1:
            raise ValueError("start_burst must be >= 1.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if self.retry_base_delay_s < 0:
            raise ValueError("retry_base_delay_s must be >= 0.")
        if self.retry_max_delay_s < self.retry_base_delay_s:
            raise ValueError("retry_max_delay_s must be >= retry_base_delay_s.")
        if self.task_timeout_s is not None and self.task_timeout_s <= 0:
            raise ValueError("task_timeout_s must be > 0 when set.")
        if self.ready_timeout_s <= 0:
            raise ValueError("ready_timeout_s must be > 0.")
        if self.shutdown_timeout_s <= 0:
            raise ValueError("shutdown_timeout_s must be > 0.")


@dataclass(slots=True)
class WorkerContext(Generic[TInput]):
    """Execution context passed to each worker coroutine."""

    sandbox: SandboxHandle
    task_index: int
    item: TInput
    attempt: int
    cancel_event: asyncio.Event = field(repr=False)

    @property
    def is_cancelled(self) -> bool:
        """True once a swarm-level abort or cancellation has been requested."""
        return self.cancel_event.is_set()

    def check_cancelled(self) -> None:
        """Raise :class:`asyncio.CancelledError` if the swarm is shutting down."""
        if self.cancel_event.is_set():
            raise asyncio.CancelledError("Swarm run was aborted")


@dataclass(slots=True)
class TaskResult(Generic[TOutput]):
    """Outcome record for an individual task item."""

    task_index: int
    status: TaskStatus
    output: TOutput | None = None
    error: BaseException | None = None
    attempts: int = 0
    duration_s: float = 0.0
    sandbox_id: str | None = None
    kept_alive: bool = False

    @property
    def ok(self) -> bool:
        return self.status is TaskStatus.SUCCEEDED


@dataclass(slots=True)
class SwarmRunResult(Generic[TOutput]):
    """Aggregated result of :meth:`BoatSwarm.map`."""

    results: list[TaskResult[TOutput]]
    succeeded: int
    failed: int
    cancelled: int
    retried: int
    total_duration_s: float
    aborted: bool = False

    @property
    def total(self) -> int:
        return len(self.results)

    def outputs(self) -> list[TOutput]:
        """Return outputs for all succeeded tasks in input order."""
        return [
            r.output
            for r in self.results
            if r.status is TaskStatus.SUCCEEDED and r.output is not None
        ]
