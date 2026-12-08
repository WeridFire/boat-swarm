"""Core parallel sandbox orchestrator (:class:`BoatSwarm`).

Execution flow for each item in :meth:`BoatSwarm.map`:

1. Acquire ``asyncio.Semaphore(max_concurrency)``.
2. Pace sandbox starts through :class:`StartRateLimiter`.
3. Provision (create or fork) and wait for readiness inside ``task_timeout_s``.
4. Run the user's async ``worker(ctx)`` coroutine.
5. Tear down the sandbox in ``finally`` (respecting ``keep_alive_on_failure``).
6. Release the concurrency slot before sleeping on transient-error backoff.

On ``SIGINT`` / ``SIGTERM``, :meth:`BoatSwarm.abort`, or external cancellation,
all active sandboxes are torn down in parallel within ``shutdown_timeout_s``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import sys
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass
from types import FrameType, TracebackType
from typing import Any, Generic

from boat_swarm.adapter import AsyncBoatAdapter, BoatAdapter, SandboxHandle
from boat_swarm.errors import (
    extract_retry_after,
    format_error_summary,
    is_rate_limit_error,
    is_retryable_error,
)
from boat_swarm.ratelimit import StartRateLimiter, compute_backoff_delay
from boat_swarm.types import (
    EventKind,
    SandboxInfo,
    SwarmConfig,
    SwarmEvent,
    SwarmRunResult,
    TaskResult,
    TaskStatus,
    TInput,
    TOutput,
    WorkerContext,
)

logger = logging.getLogger("boat_swarm")


@dataclass(slots=True)
class _RunState:
    """Mutable per-run coordination primitives shared across item tasks."""

    run_id: str
    total: int
    max_attempts: int
    semaphore: asyncio.Semaphore
    limiter: StartRateLimiter
    abort_event: asyncio.Event
    retries_performed: int = 0


@dataclass(slots=True)
class _AttemptOutcome(Generic[TOutput]):
    """Normalized outcome of a single sandbox execution attempt."""

    succeeded: bool = False
    output: TOutput | None = None
    error: BaseException | None = None
    retry_delay_s: float | None = None
    sandbox_id: str | None = None
    kept_alive: bool = False


async def _sleep_or_abort(delay_s: float, abort_event: asyncio.Event) -> bool:
    """Sleep for *delay_s*, returning ``True`` immediately if *abort_event* fires."""
    if delay_s <= 0:
        return abort_event.is_set()
    if abort_event.is_set():
        return True
    try:
        async with asyncio.timeout(delay_s):
            await abort_event.wait()
        return True
    except TimeoutError:
        return abort_event.is_set()


@contextlib.contextmanager
def _install_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    on_signal: Callable[[int], None],
    *,
    enabled: bool,
) -> Iterator[None]:
    """Register idempotent ``SIGINT`` / ``SIGTERM`` handlers with Windows fallback."""
    if not enabled:
        yield
        return

    signals_to_watch: list[int] = [int(signal.SIGINT)]
    if hasattr(signal, "SIGTERM"):
        signals_to_watch.append(int(signal.SIGTERM))

    unix_installed: list[int] = []
    fallback_previous: dict[int, Any] = {}

    if sys.platform != "win32":
        for sig in signals_to_watch:
            try:
                loop.add_signal_handler(sig, on_signal, sig)
                unix_installed.append(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                pass

    if not unix_installed and threading.current_thread() is threading.main_thread():
        for sig in signals_to_watch:
            try:
                previous = signal.getsignal(sig)

                def _handler(signum: int, _frame: FrameType | None) -> None:
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(on_signal, signum)

                signal.signal(sig, _handler)
                fallback_previous[sig] = previous
            except (OSError, RuntimeError, ValueError):
                pass

    try:
        yield
    finally:
        for sig in unix_installed:
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                loop.remove_signal_handler(sig)
        for sig, previous in fallback_previous.items():
            with contextlib.suppress(OSError, RuntimeError, ValueError):
                signal.signal(sig, previous)


class BoatSwarm(Generic[TInput, TOutput]):
    """Async fan-out orchestrator for parallel ``boat.dev`` sandboxes.

    Use as an ``async with`` context manager so active sandboxes and the
    adapter's dedicated thread pool are always cleaned up on exit::

        async with BoatSwarm(adapter, config) as swarm:
            result = await swarm.map(items, worker)
    """

    def __init__(
        self,
        adapter: BoatAdapter | None = None,
        config: SwarmConfig | None = None,
        *,
        close_adapter: bool = True,
    ) -> None:
        self._config = config or SwarmConfig()
        self._adapter = adapter
        self._close_adapter = close_adapter
        self._active_sandboxes: set[str] = set()
        self._cleaning_sandboxes: set[str] = set()
        self._in_flight_tasks: set[asyncio.Task[TaskResult[TOutput]]] = set()
        self._abort_event: asyncio.Event | None = None
        self._active_workers = 0
        self._closed = False

    @property
    def config(self) -> SwarmConfig:
        """Active swarm configuration."""
        return self._config

    @property
    def active_sandboxes(self) -> frozenset[str]:
        """Snapshot of sandbox IDs currently tracked as active."""
        return frozenset(self._active_sandboxes)

    def _ensure_adapter(self) -> BoatAdapter:
        if self._adapter is None:
            executor_workers = max(32, self._config.max_concurrency * 2)
            self._adapter = AsyncBoatAdapter.from_env(max_workers=executor_workers)
            self._close_adapter = True
        return self._adapter

    async def __aenter__(self) -> BoatSwarm[TInput, TOutput]:
        self._ensure_adapter()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Tear down any remaining active sandboxes and close the adapter."""
        if self._closed:
            return
        self._closed = True
        try:
            await self._teardown_remaining()
        finally:
            if self._adapter is not None and self._close_adapter:
                await self._adapter.aclose()

    def abort(self, reason: str = "abort requested") -> None:
        """Gracefully abort the active :meth:`map` run and cancel in-flight tasks.

        Idempotent and safe to call from signal handlers or multiple callers.
        """
        event = self._abort_event
        if event is None or event.is_set():
            return
        event.set()
        self._emit(
            SwarmEvent(
                kind=EventKind.ABORT_REQUESTED,
                timestamp=time.monotonic(),
                active_concurrency=self._active_workers,
                message=reason,
            )
        )
        for task in list(self._in_flight_tasks):
            if not task.done():
                task.cancel()

    def _on_signal(self, signum: int) -> None:
        try:
            sig_name = signal.Signals(signum).name
        except ValueError:
            sig_name = f"signal {signum}"
        self.abort(reason=f"received {sig_name}")

    def _emit(self, event: SwarmEvent) -> None:
        callback = self._config.on_event
        if callback is None:
            return
        try:
            callback(event)
        except Exception:
            logger.warning("SwarmConfig.on_event callback raised an error", exc_info=True)

    # ------------------------------------------------------------------
    # Sandbox provisioning & teardown helpers
    # ------------------------------------------------------------------

    async def _create_tracked_sandbox(
        self,
        adapter: BoatAdapter,
        *,
        run_id: str,
        task_index: int,
        attempt: int,
    ) -> SandboxInfo:
        """Create or fork a sandbox and register its ID immediately for teardown."""
        labels = dict(self._config.sandbox_labels) if self._config.sandbox_labels else {}
        labels.setdefault("boat_swarm_run", run_id)
        labels.setdefault("boat_swarm_task", str(task_index))
        idempotency_key = f"{run_id}-t{task_index}-a{attempt}"

        create_task: asyncio.Task[SandboxInfo] = asyncio.create_task(
            adapter.create_sandbox(
                from_snapshot=self._config.from_snapshot,
                fork_from=self._config.fork_from,
                name=f"swarm-{run_id[:8]}-{task_index}",
                sandbox_type=self._config.sandbox_type,
                ttl_seconds=self._config.ttl_seconds,
                labels=labels,
                env=self._config.sandbox_env,
                environment=self._config.environment,
                no_env=self._config.no_env,
                snapshots=self._config.snapshots,
                idempotency_key=idempotency_key,
            )
        )
        try:
            info = await create_task
        except asyncio.CancelledError:
            # If the underlying create call completed in a worker thread right as we
            # were cancelled, still track its sandbox ID so teardown destroys it.
            if create_task.done() and not create_task.cancelled():
                if create_task.exception() is None:
                    self._active_sandboxes.add(create_task.result().id)
            else:
                create_task.cancel()

                def _track_late_create(done: asyncio.Task[SandboxInfo]) -> None:
                    if not done.cancelled() and done.exception() is None:
                        self._active_sandboxes.add(done.result().id)

                create_task.add_done_callback(_track_late_create)
            raise

        self._active_sandboxes.add(info.id)
        return info

    async def _cleanup_sandbox(self, sandbox_id: str, *, force: bool = False) -> None:
        """Idempotent best-effort stop or delete for a single tracked sandbox."""
        if sandbox_id not in self._active_sandboxes or sandbox_id in self._cleaning_sandboxes:
            return
        self._cleaning_sandboxes.add(sandbox_id)
        adapter = self._adapter
        try:
            if adapter is not None:
                if self._config.delete_on_cleanup:
                    await adapter.delete_sandbox(sandbox_id)
                else:
                    await adapter.stop_sandbox(sandbox_id, force=force)
        except Exception as exc:
            logger.warning(
                "Best-effort cleanup failed for sandbox %s: %s",
                sandbox_id,
                format_error_summary(exc),
            )
        finally:
            self._active_sandboxes.discard(sandbox_id)
            self._cleaning_sandboxes.discard(sandbox_id)
            self._emit(
                SwarmEvent(
                    kind=EventKind.SANDBOX_CLEANED,
                    timestamp=time.monotonic(),
                    sandbox_id=sandbox_id,
                    active_concurrency=self._active_workers,
                )
            )

    async def _teardown_remaining(self) -> None:
        """Run bounded parallel teardown on every remaining active sandbox."""
        remaining = list(self._active_sandboxes - self._cleaning_sandboxes)
        if not remaining:
            return
        try:
            async with asyncio.timeout(self._config.shutdown_timeout_s):
                await asyncio.gather(
                    *(self._cleanup_sandbox(sid, force=True) for sid in remaining),
                    return_exceptions=True,
                )
        except TimeoutError:
            logger.warning(
                "Shutdown teardown timed out after %.1fs with %d sandboxes still tracked",
                self._config.shutdown_timeout_s,
                len(self._active_sandboxes),
            )

    # ------------------------------------------------------------------
    # Per-task execution & retry engine
    # ------------------------------------------------------------------

    async def _execute_attempt(
        self,
        adapter: BoatAdapter,
        state: _RunState,
        *,
        task_index: int,
        item: TInput,
        attempt: int,
        worker: Callable[[WorkerContext[TInput]], Awaitable[TOutput]],
    ) -> _AttemptOutcome[TOutput]:
        """Run a single concurrency-guarded attempt with guaranteed cleanup."""
        sandbox_id: str | None = None
        kept_alive = False

        async with state.semaphore:
            if state.abort_event.is_set():
                raise asyncio.CancelledError("Swarm run aborted")

            self._active_workers += 1
            try:
                self._emit(
                    SwarmEvent(
                        kind=EventKind.TASK_STARTING,
                        timestamp=time.monotonic(),
                        task_index=task_index,
                        attempt=attempt,
                        max_attempts=state.max_attempts,
                        active_concurrency=self._active_workers,
                    )
                )

                await state.limiter.acquire()
                if state.abort_event.is_set():
                    raise asyncio.CancelledError("Swarm run aborted")

                timeout_cm = (
                    asyncio.timeout(self._config.task_timeout_s)
                    if self._config.task_timeout_s is not None
                    else contextlib.nullcontext()
                )
                try:
                    async with timeout_cm:
                        created = await self._create_tracked_sandbox(
                            adapter,
                            run_id=state.run_id,
                            task_index=task_index,
                            attempt=attempt,
                        )
                        sandbox_id = created.id

                        ready = await adapter.wait_until_ready(
                            sandbox_id,
                            timeout_s=self._config.ready_timeout_s,
                            poll_interval_s=self._config.ready_poll_interval_s,
                        )
                        self._emit(
                            SwarmEvent(
                                kind=EventKind.TASK_RUNNING,
                                timestamp=time.monotonic(),
                                task_index=task_index,
                                sandbox_id=sandbox_id,
                                attempt=attempt,
                                max_attempts=state.max_attempts,
                                active_concurrency=self._active_workers,
                            )
                        )
                        ctx = WorkerContext(
                            sandbox=SandboxHandle(adapter, ready),
                            task_index=task_index,
                            item=item,
                            attempt=attempt,
                            cancel_event=state.abort_event,
                        )
                        output = await worker(ctx)
                except TimeoutError as exc:
                    return self._finalize_failure_outcome(
                        exc,
                        sandbox_id=sandbox_id,
                        task_index=task_index,
                        attempt=attempt,
                        state=state,
                        allow_retry=False,
                    )
                except Exception as exc:
                    return self._finalize_failure_outcome(
                        exc,
                        sandbox_id=sandbox_id,
                        task_index=task_index,
                        attempt=attempt,
                        state=state,
                        allow_retry=True,
                    )
                else:
                    return _AttemptOutcome(
                        succeeded=True,
                        output=output,
                        sandbox_id=sandbox_id,
                    )
            except asyncio.CancelledError:
                if sandbox_id is not None:
                    await asyncio.shield(self._cleanup_sandbox(sandbox_id, force=True))
                    sandbox_id = None
                raise
            finally:
                # If keep_alive_on_failure opted to preserve this sandbox, its ID
                # was already removed from _active_sandboxes, so cleanup is a no-op.
                if sandbox_id is not None and not kept_alive:
                    await asyncio.shield(self._cleanup_sandbox(sandbox_id))
                self._active_workers -= 1

    def _finalize_failure_outcome(
        self,
        exc: BaseException,
        *,
        sandbox_id: str | None,
        task_index: int,
        attempt: int,
        state: _RunState,
        allow_retry: bool,
    ) -> _AttemptOutcome[TOutput]:
        """Classify an attempt error into either a retry delay or a terminal failure."""
        can_retry = (
            allow_retry
            and not state.abort_event.is_set()
            and attempt < state.max_attempts
            and is_retryable_error(exc, self._config.retry_exceptions)
        )
        if can_retry:
            retry_after = extract_retry_after(exc)
            if is_rate_limit_error(exc) and retry_after is not None:
                state.limiter.penalize(min(retry_after, self._config.retry_max_delay_s))
            delay_s = compute_backoff_delay(
                attempt,
                base_delay_s=self._config.retry_base_delay_s,
                max_delay_s=self._config.retry_max_delay_s,
                retry_after_s=retry_after,
            )
            return _AttemptOutcome(
                error=exc,
                retry_delay_s=delay_s,
                sandbox_id=sandbox_id,
            )

        kept_alive = False
        if (
            sandbox_id is not None
            and self._config.keep_alive_on_failure
            and not state.abort_event.is_set()
        ):
            self._active_sandboxes.discard(sandbox_id)
            kept_alive = True
            self._emit(
                SwarmEvent(
                    kind=EventKind.SANDBOX_KEPT_ALIVE,
                    timestamp=time.monotonic(),
                    task_index=task_index,
                    sandbox_id=sandbox_id,
                    attempt=attempt,
                    max_attempts=state.max_attempts,
                    active_concurrency=self._active_workers,
                )
            )

        return _AttemptOutcome(
            error=exc,
            sandbox_id=sandbox_id,
            kept_alive=kept_alive,
        )

    async def _run_task(
        self,
        adapter: BoatAdapter,
        state: _RunState,
        *,
        task_index: int,
        item: TInput,
        worker: Callable[[WorkerContext[TInput]], Awaitable[TOutput]],
    ) -> TaskResult[TOutput]:
        """Execute one item with isolated retries, releasing slots during backoff."""
        item_started = time.monotonic()
        last_error: BaseException | None = None
        last_sandbox_id: str | None = None
        attempts_used = 0

        self._emit(
            SwarmEvent(
                kind=EventKind.TASK_QUEUED,
                timestamp=item_started,
                task_index=task_index,
                total_tasks=state.total,
                active_concurrency=self._active_workers,
            )
        )

        for attempt in range(1, state.max_attempts + 1):
            if state.abort_event.is_set():
                return self._cancelled_result(
                    task_index=task_index,
                    attempts=attempts_used,
                    started_at=item_started,
                    sandbox_id=last_sandbox_id,
                    max_attempts=state.max_attempts,
                )

            try:
                attempts_used = attempt
                outcome = await self._execute_attempt(
                    adapter,
                    state,
                    task_index=task_index,
                    item=item,
                    attempt=attempt,
                    worker=worker,
                )
            except asyncio.CancelledError:
                if state.abort_event.is_set():
                    return self._cancelled_result(
                        task_index=task_index,
                        attempts=attempts_used,
                        started_at=item_started,
                        sandbox_id=last_sandbox_id,
                        max_attempts=state.max_attempts,
                    )
                raise

            if outcome.sandbox_id is not None:
                last_sandbox_id = outcome.sandbox_id

            if outcome.succeeded:
                duration = time.monotonic() - item_started
                self._emit(
                    SwarmEvent(
                        kind=EventKind.TASK_SUCCEEDED,
                        timestamp=time.monotonic(),
                        task_index=task_index,
                        sandbox_id=last_sandbox_id,
                        attempt=attempts_used,
                        max_attempts=state.max_attempts,
                        duration_s=duration,
                        active_concurrency=self._active_workers,
                    )
                )
                return TaskResult(
                    task_index=task_index,
                    status=TaskStatus.SUCCEEDED,
                    output=outcome.output,
                    attempts=attempts_used,
                    duration_s=duration,
                    sandbox_id=last_sandbox_id,
                )

            last_error = outcome.error
            if outcome.retry_delay_s is not None and outcome.error is not None:
                state.retries_performed += 1
                self._emit(
                    SwarmEvent(
                        kind=EventKind.TASK_RETRYING,
                        timestamp=time.monotonic(),
                        task_index=task_index,
                        sandbox_id=last_sandbox_id,
                        attempt=attempt + 1,
                        max_attempts=state.max_attempts,
                        retry_delay_s=outcome.retry_delay_s,
                        active_concurrency=self._active_workers,
                        error=format_error_summary(outcome.error),
                    )
                )
                if await _sleep_or_abort(outcome.retry_delay_s, state.abort_event):
                    return self._cancelled_result(
                        task_index=task_index,
                        attempts=attempts_used,
                        started_at=item_started,
                        sandbox_id=last_sandbox_id,
                        max_attempts=state.max_attempts,
                    )
                continue

            return self._failed_result(
                task_index=task_index,
                error=outcome.error or RuntimeError("Task failed without an exception"),
                attempts=attempts_used,
                started_at=item_started,
                sandbox_id=last_sandbox_id,
                max_attempts=state.max_attempts,
                kept_alive=outcome.kept_alive,
            )

        return self._failed_result(
            task_index=task_index,
            error=last_error or RuntimeError("Task exhausted retries"),
            attempts=attempts_used,
            started_at=item_started,
            sandbox_id=last_sandbox_id,
            max_attempts=state.max_attempts,
            kept_alive=False,
        )

    def _cancelled_result(
        self,
        *,
        task_index: int,
        attempts: int,
        started_at: float,
        sandbox_id: str | None,
        max_attempts: int,
    ) -> TaskResult[TOutput]:
        duration = time.monotonic() - started_at
        self._emit(
            SwarmEvent(
                kind=EventKind.TASK_CANCELLED,
                timestamp=time.monotonic(),
                task_index=task_index,
                sandbox_id=sandbox_id,
                attempt=attempts,
                max_attempts=max_attempts,
                duration_s=duration,
                active_concurrency=self._active_workers,
            )
        )
        return TaskResult(
            task_index=task_index,
            status=TaskStatus.CANCELLED,
            attempts=attempts,
            duration_s=duration,
            sandbox_id=sandbox_id,
        )

    def _failed_result(
        self,
        *,
        task_index: int,
        error: BaseException,
        attempts: int,
        started_at: float,
        sandbox_id: str | None,
        max_attempts: int,
        kept_alive: bool,
    ) -> TaskResult[TOutput]:
        duration = time.monotonic() - started_at
        self._emit(
            SwarmEvent(
                kind=EventKind.TASK_FAILED,
                timestamp=time.monotonic(),
                task_index=task_index,
                sandbox_id=sandbox_id,
                attempt=attempts,
                max_attempts=max_attempts,
                duration_s=duration,
                active_concurrency=self._active_workers,
                error=format_error_summary(error),
            )
        )
        return TaskResult(
            task_index=task_index,
            status=TaskStatus.FAILED,
            error=error,
            attempts=attempts,
            duration_s=duration,
            sandbox_id=sandbox_id,
            kept_alive=kept_alive,
        )

    # ------------------------------------------------------------------
    # Public fan-out entry point
    # ------------------------------------------------------------------

    async def map(
        self,
        items: Sequence[TInput],
        worker: Callable[[WorkerContext[TInput]], Awaitable[TOutput]],
    ) -> SwarmRunResult[TOutput]:
        """Fan out *worker* across every item in *items* in isolated sandboxes.

        Returns an ordered :class:`SwarmRunResult` containing per-item outcomes
        and aggregate run metrics even when individual tasks fail or time out.
        """
        adapter = self._ensure_adapter()
        total = len(items)
        started_at = time.monotonic()

        self._emit(
            SwarmEvent(
                kind=EventKind.RUN_STARTED,
                timestamp=started_at,
                total_tasks=total,
                active_concurrency=0,
            )
        )

        if total == 0:
            return self._finish_run([], started_at=started_at, retries=0, aborted=False)

        loop = asyncio.get_running_loop()
        state = _RunState(
            run_id=uuid.uuid4().hex[:12],
            total=total,
            max_attempts=1 + self._config.max_retries,
            semaphore=asyncio.Semaphore(self._config.max_concurrency),
            limiter=StartRateLimiter(
                self._config.max_starts_per_minute,
                burst=self._config.start_burst,
            ),
            abort_event=asyncio.Event(),
        )
        self._abort_event = state.abort_event
        self._in_flight_tasks.clear()

        with _install_signal_handlers(
            loop,
            self._on_signal,
            enabled=self._config.cleanup_on_exit,
        ):
            tasks: list[asyncio.Task[TaskResult[TOutput]]] = [
                asyncio.create_task(
                    self._run_task(
                        adapter,
                        state,
                        task_index=idx,
                        item=item,
                        worker=worker,
                    )
                )
                for idx, item in enumerate(items)
            ]
            self._in_flight_tasks.update(tasks)
            try:
                raw_results = await asyncio.gather(*tasks, return_exceptions=True)
            except asyncio.CancelledError:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await asyncio.shield(self._teardown_remaining())
                raise
            finally:
                self._in_flight_tasks.clear()
                if self._config.cleanup_on_exit or state.abort_event.is_set():
                    await asyncio.shield(self._teardown_remaining())
                self._abort_event = None

        ordered = self._collect_ordered_results(raw_results, started_at=started_at)
        return self._finish_run(
            ordered,
            started_at=started_at,
            retries=state.retries_performed,
            aborted=state.abort_event.is_set(),
        )

    @staticmethod
    def _collect_ordered_results(
        raw_results: Sequence[TaskResult[TOutput] | BaseException],
        *,
        started_at: float,
    ) -> list[TaskResult[TOutput]]:
        ordered: list[TaskResult[TOutput]] = []
        elapsed = time.monotonic() - started_at
        for idx, res in enumerate(raw_results):
            if isinstance(res, TaskResult):
                ordered.append(res)
            elif isinstance(res, asyncio.CancelledError):
                ordered.append(
                    TaskResult(
                        task_index=idx,
                        status=TaskStatus.CANCELLED,
                        duration_s=elapsed,
                    )
                )
            else:
                ordered.append(
                    TaskResult(
                        task_index=idx,
                        status=TaskStatus.FAILED,
                        error=res,
                        duration_s=elapsed,
                    )
                )
        ordered.sort(key=lambda r: r.task_index)
        return ordered

    def _finish_run(
        self,
        ordered: list[TaskResult[TOutput]],
        *,
        started_at: float,
        retries: int,
        aborted: bool,
    ) -> SwarmRunResult[TOutput]:
        succeeded = sum(1 for r in ordered if r.status is TaskStatus.SUCCEEDED)
        failed = sum(1 for r in ordered if r.status is TaskStatus.FAILED)
        cancelled = sum(1 for r in ordered if r.status is TaskStatus.CANCELLED)
        total_duration_s = time.monotonic() - started_at

        self._emit(
            SwarmEvent(
                kind=EventKind.RUN_FINISHED,
                timestamp=time.monotonic(),
                total_tasks=len(ordered),
                active_concurrency=0,
                duration_s=total_duration_s,
            )
        )
        return SwarmRunResult(
            results=ordered,
            succeeded=succeeded,
            failed=failed,
            cancelled=cancelled,
            retried=retries,
            total_duration_s=total_duration_s,
            aborted=aborted,
        )
