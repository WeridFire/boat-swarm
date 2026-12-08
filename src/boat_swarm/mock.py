"""In-memory mock :class:`BoatAdapter` for local demos and deterministic tests."""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from boat_sdk.exceptions import ApiException, ServiceException

from boat_swarm.types import CommandResult, PromptResult, SandboxInfo


def _make_api_exception(
    status: int,
    reason: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict[str, object] | None = None,
) -> ApiException:
    cls: type[ApiException] = ServiceException if 500 <= status <= 599 else ApiException
    exc = cls(
        status=status,
        reason=reason,
        body=json.dumps(body) if body is not None else None,
    )
    exc.headers = headers
    return exc


@dataclass
class MockBoatAdapter:
    """In-memory mock implementing :class:`BoatAdapter` for tests and local demos.

    Simulates realistic sandbox provisioning latency, configurable HTTP ``429``
    rate-limit bursts (with ``Retry-After`` headers), transient ``503`` errors,
    and deterministic or random task failures while recording full lifecycle
    telemetry for assertions.
    """

    create_latency_s: tuple[float, float] = (0.04, 0.10)
    ready_latency_s: tuple[float, float] = (0.04, 0.10)
    exec_latency_s: tuple[float, float] = (0.08, 0.20)
    prompt_latency_s: tuple[float, float] = (0.10, 0.25)
    stop_latency_s: tuple[float, float] = (0.01, 0.03)
    rate_limit_every: int | None = None
    rate_limit_first_n: int = 0
    retry_after_s: float = 0.08
    transient_error_every: int | None = None
    fail_task_indices: set[int] = field(default_factory=set)
    random_failure_rate: float = 0.0
    exec_handler: Callable[[str, str], CommandResult] | None = None
    seed: int | None = 42

    # Telemetry populated during execution
    active_sandboxes: set[str] = field(default_factory=set, init=False)
    created_sandboxes: list[str] = field(default_factory=list, init=False)
    stopped_sandboxes: set[str] = field(default_factory=set, init=False)
    deleted_sandboxes: set[str] = field(default_factory=set, init=False)
    start_timestamps: list[float] = field(default_factory=list, init=False)
    create_attempt_timestamps: list[float] = field(default_factory=list, init=False)
    peak_active_sandboxes: int = field(default=0, init=False)
    create_attempts: int = field(default=0, init=False)
    rate_limit_hits: int = field(default=0, init=False)
    transient_error_hits: int = field(default=0, init=False)
    closed: bool = field(default=False, init=False)

    _rng: random.Random = field(init=False, repr=False)
    _counter: int = field(default=0, init=False, repr=False)
    _sandbox_meta: dict[str, dict[str, str]] = field(default_factory=dict, init=False, repr=False)
    _files: dict[tuple[str, str], str] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    async def _sleep_range(self, bounds: tuple[float, float]) -> None:
        low, high = bounds
        delay = low if high <= low else self._rng.uniform(low, high)
        if delay > 0:
            await asyncio.sleep(delay)

    async def create_sandbox(
        self,
        *,
        from_snapshot: str | None = None,
        fork_from: str | None = None,
        name: str | None = None,
        sandbox_type: str | None = None,
        ttl_seconds: int | None = None,
        labels: dict[str, str] | None = None,
        env: dict[str, str] | None = None,
        environment: str | None = None,
        no_env: bool = False,
        snapshots: bool = True,
        idempotency_key: str | None = None,
    ) -> SandboxInfo:
        del (
            from_snapshot,
            fork_from,
            ttl_seconds,
            env,
            environment,
            no_env,
            snapshots,
            idempotency_key,
        )
        now = time.monotonic()
        self.create_attempts += 1
        attempt_num = self.create_attempts
        self.create_attempt_timestamps.append(now)

        await self._sleep_range(self.create_latency_s)

        should_rate_limit = attempt_num <= self.rate_limit_first_n or (
            self.rate_limit_every is not None
            and self.rate_limit_every > 0
            and attempt_num % self.rate_limit_every == 0
        )
        if should_rate_limit:
            self.rate_limit_hits += 1
            raise _make_api_exception(
                429,
                "Too Many Requests",
                headers={"Retry-After": f"{self.retry_after_s:.3f}"},
                body={
                    "code": "start_rate_limited",
                    "message": "Too many sandbox starts in this window",
                    "retryAfterSeconds": self.retry_after_s,
                },
            )

        if (
            self.transient_error_every is not None
            and self.transient_error_every > 0
            and attempt_num % self.transient_error_every == 0
        ):
            self.transient_error_hits += 1
            raise _make_api_exception(
                503,
                "Service Unavailable",
                body={
                    "code": "no_ready_machine",
                    "message": "No warm machine ready right now",
                },
            )

        self._counter += 1
        sandbox_id = f"sbx-mock-{self._counter:04d}"
        self.created_sandboxes.append(sandbox_id)
        self.active_sandboxes.add(sandbox_id)
        self.start_timestamps.append(time.monotonic())
        if len(self.active_sandboxes) > self.peak_active_sandboxes:
            self.peak_active_sandboxes = len(self.active_sandboxes)
        self._sandbox_meta[sandbox_id] = dict(labels) if labels else {}

        return SandboxInfo(
            id=sandbox_id,
            state="provisioning",
            name=name or sandbox_id,
            url=f"https://{sandbox_id}.mock.boat.dev",
            sandbox_type=sandbox_type or "default",
        )

    async def wait_until_ready(
        self,
        sandbox_id: str,
        *,
        timeout_s: float = 300.0,
        poll_interval_s: float = 1.5,
    ) -> SandboxInfo:
        del timeout_s, poll_interval_s
        await self._sleep_range(self.ready_latency_s)
        return SandboxInfo(
            id=sandbox_id,
            state="ready",
            url=f"https://{sandbox_id}.mock.boat.dev",
            sandbox_type="default",
        )

    async def exec_command(
        self,
        sandbox_id: str,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_seconds: int = 60,
    ) -> CommandResult:
        del cwd, env, timeout_seconds
        await self._sleep_range(self.exec_latency_s)

        task_idx_str = self._sandbox_meta.get(sandbox_id, {}).get("boat_swarm_task")
        if task_idx_str is not None and int(task_idx_str) in self.fail_task_indices:
            raise RuntimeError(f"Simulated task failure for task {task_idx_str} on {sandbox_id}")

        if self.random_failure_rate > 0 and self._rng.random() < self.random_failure_rate:
            raise RuntimeError(f"Simulated random command error on {sandbox_id}")

        if self.exec_handler is not None:
            return self.exec_handler(sandbox_id, command)

        return CommandResult(
            exit_code=0,
            stdout=f"[{sandbox_id}] ok: {command}\n",
            stderr="",
            timed_out=False,
            command_id=f"cmd-{self._counter}",
        )

    async def prompt(
        self,
        sandbox_id: str,
        prompt: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        wait: bool = True,
        poll_interval_s: float = 2.0,
        timeout_s: float = 600.0,
    ) -> PromptResult:
        del provider, model, reasoning_effort, poll_interval_s, timeout_s
        await self._sleep_range(self.prompt_latency_s)
        return PromptResult(
            prompt_id=f"prm-{sandbox_id}",
            status="finished" if wait else "queued",
            conversation_id=f"conv-{sandbox_id}",
            output=f"[{sandbox_id}] completed prompt: {prompt[:80]}",
        )

    async def read_file(self, sandbox_id: str, path: str) -> str:
        key = (sandbox_id, path)
        if key not in self._files:
            raise FileNotFoundError(f"{sandbox_id}:{path}")
        return self._files[key]

    async def write_file(self, sandbox_id: str, path: str, content: str) -> None:
        self._files[(sandbox_id, path)] = content

    async def save_snapshot(self, sandbox_id: str, name: str) -> str:
        del sandbox_id
        return name

    async def stop_sandbox(self, sandbox_id: str, *, force: bool = False) -> None:
        del force
        await self._sleep_range(self.stop_latency_s)
        self.active_sandboxes.discard(sandbox_id)
        self.stopped_sandboxes.add(sandbox_id)

    async def delete_sandbox(self, sandbox_id: str) -> None:
        await self._sleep_range(self.stop_latency_s)
        self.active_sandboxes.discard(sandbox_id)
        self.deleted_sandboxes.add(sandbox_id)

    async def aclose(self) -> None:
        self.closed = True
