from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from boat_sdk.models.command200_response import Command200Response
from boat_sdk.models.command_response import CommandResponse

from boat_swarm import (
    AsyncBoatAdapter,
    BoatSwarm,
    EventKind,
    MockBoatAdapter,
    SwarmConfig,
    SwarmEvent,
    TaskStatus,
    WorkerContext,
)


async def test_max_concurrency_strictly_respected() -> None:
    adapter = MockBoatAdapter(
        create_latency_s=(0.01, 0.02),
        ready_latency_s=(0.01, 0.02),
        exec_latency_s=(0.03, 0.05),
        stop_latency_s=(0.01, 0.01),
    )
    config = SwarmConfig(
        max_concurrency=4,
        max_starts_per_minute=6000.0,
        start_burst=4,
    )

    in_flight = 0
    peak_in_flight = 0

    async def worker(ctx: WorkerContext[int]) -> int:
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            res = await ctx.sandbox.exec(f"echo {ctx.item}")
            assert res.ok
            return ctx.item * 2
        finally:
            in_flight -= 1

    async with BoatSwarm[int, int](adapter, config) as swarm:
        run = await swarm.map(list(range(24)), worker)

    assert run.succeeded == 24
    assert run.failed == 0
    assert run.cancelled == 0
    assert [r.output for r in run.results] == [i * 2 for i in range(24)]
    assert peak_in_flight <= 4
    assert adapter.peak_active_sandboxes <= 4
    assert adapter.active_sandboxes == set()
    assert len(adapter.stopped_sandboxes) == 24
    assert adapter.closed is True


async def test_start_rate_limit_paces_sandbox_starts() -> None:
    adapter = MockBoatAdapter(
        create_latency_s=(0.0, 0.0),
        ready_latency_s=(0.0, 0.0),
        exec_latency_s=(0.01, 0.01),
        stop_latency_s=(0.0, 0.0),
    )
    # 600 starts/min = 10 starts/sec => 0.1s between consecutive starts
    config = SwarmConfig(
        max_concurrency=5,
        max_starts_per_minute=600.0,
        start_burst=1,
    )

    async def worker(ctx: WorkerContext[int]) -> int:
        await ctx.sandbox.exec("echo ok")
        return ctx.item

    async with BoatSwarm[int, int](adapter, config) as swarm:
        run = await swarm.map(list(range(5)), worker)

    assert run.succeeded == 5
    starts = sorted(adapter.create_attempt_timestamps)
    assert len(starts) == 5
    # 5 starts with burst=1 => 4 intervals of 0.1s => >= ~0.35s span
    assert starts[-1] - starts[0] >= 0.34


async def test_429_triggers_backoff_and_recovers() -> None:
    events: list[SwarmEvent] = []
    adapter = MockBoatAdapter(
        create_latency_s=(0.0, 0.0),
        ready_latency_s=(0.0, 0.0),
        exec_latency_s=(0.01, 0.01),
        stop_latency_s=(0.0, 0.0),
        rate_limit_first_n=3,
        retry_after_s=0.05,
    )
    config = SwarmConfig(
        max_concurrency=3,
        max_starts_per_minute=6000.0,
        start_burst=3,
        max_retries=4,
        retry_base_delay_s=0.01,
        on_event=events.append,
    )

    async def worker(ctx: WorkerContext[int]) -> str:
        res = await ctx.sandbox.exec(f"task-{ctx.item}")
        return res.stdout

    t0 = time.monotonic()
    async with BoatSwarm[int, str](adapter, config) as swarm:
        run = await swarm.map(list(range(6)), worker)
    elapsed = time.monotonic() - t0

    assert adapter.rate_limit_hits == 3
    assert run.succeeded == 6
    assert run.failed == 0
    assert run.retried >= 3
    assert elapsed >= 0.05
    retry_events = [e for e in events if e.kind is EventKind.TASK_RETRYING]
    assert len(retry_events) >= 3
    assert all((e.retry_delay_s or 0.0) >= 0.05 for e in retry_events)
    assert adapter.active_sandboxes == set()


async def test_partial_failures_stay_isolated() -> None:
    adapter = MockBoatAdapter(
        create_latency_s=(0.005, 0.01),
        ready_latency_s=(0.005, 0.01),
        exec_latency_s=(0.01, 0.02),
        stop_latency_s=(0.005, 0.01),
        fail_task_indices={2, 7, 15},
    )
    config = SwarmConfig(
        max_concurrency=6,
        max_starts_per_minute=6000.0,
        start_burst=6,
        max_retries=2,
        retry_base_delay_s=0.01,
    )

    async def worker(ctx: WorkerContext[int]) -> int:
        await ctx.sandbox.exec(f"work {ctx.item}")
        return ctx.item

    async with BoatSwarm[int, int](adapter, config) as swarm:
        run = await swarm.map(list(range(20)), worker)

    assert run.total == 20
    assert run.succeeded == 17
    assert run.failed == 3
    assert run.cancelled == 0
    assert [r.task_index for r in run.results] == list(range(20))
    for idx in (2, 7, 15):
        assert run.results[idx].status is TaskStatus.FAILED
        assert isinstance(run.results[idx].error, RuntimeError)
        assert run.results[idx].kept_alive is False
    for idx in set(range(20)) - {2, 7, 15}:
        assert run.results[idx].status is TaskStatus.SUCCEEDED
        assert run.results[idx].output == idx
    assert adapter.active_sandboxes == set()


async def test_keep_alive_on_failure_and_delete_on_cleanup() -> None:
    adapter = MockBoatAdapter(
        create_latency_s=(0.0, 0.0),
        ready_latency_s=(0.0, 0.0),
        exec_latency_s=(0.01, 0.01),
        stop_latency_s=(0.0, 0.0),
        fail_task_indices={1},
    )
    config = SwarmConfig(
        max_concurrency=3,
        max_starts_per_minute=6000.0,
        start_burst=3,
        keep_alive_on_failure=True,
        delete_on_cleanup=True,
    )

    async def worker(ctx: WorkerContext[int]) -> int:
        await ctx.sandbox.exec("check")
        return ctx.item

    async with BoatSwarm[int, int](adapter, config) as swarm:
        run = await swarm.map([0, 1, 2], worker)

    assert run.succeeded == 2
    assert run.failed == 1
    failed = run.results[1]
    assert failed.kept_alive is True
    assert failed.sandbox_id is not None
    # Failed sandbox remains active; the 2 healthy sandboxes were deleted.
    assert adapter.active_sandboxes == {failed.sandbox_id}
    assert len(adapter.deleted_sandboxes) == 2


async def test_task_timeout_cleans_up_sandbox() -> None:
    adapter = MockBoatAdapter(
        create_latency_s=(0.0, 0.0),
        ready_latency_s=(0.0, 0.0),
        exec_latency_s=(0.0, 0.0),
        stop_latency_s=(0.01, 0.01),
    )
    config = SwarmConfig(
        max_concurrency=3,
        max_starts_per_minute=6000.0,
        start_burst=3,
        task_timeout_s=0.06,
    )

    async def worker(ctx: WorkerContext[int]) -> int:
        if ctx.item == 1:
            await asyncio.sleep(5.0)
        return ctx.item

    async with BoatSwarm[int, int](adapter, config) as swarm:
        run = await swarm.map([0, 1, 2], worker)

    assert run.succeeded == 2
    assert run.failed == 1
    assert isinstance(run.results[1].error, TimeoutError)
    assert adapter.active_sandboxes == set()
    assert len(adapter.stopped_sandboxes) == 3


async def test_abort_cancels_in_flight_and_tears_down_all_sandboxes() -> None:
    adapter = MockBoatAdapter(
        create_latency_s=(0.01, 0.01),
        ready_latency_s=(0.01, 0.01),
        exec_latency_s=(0.0, 0.0),
        stop_latency_s=(0.02, 0.03),
    )
    config = SwarmConfig(
        max_concurrency=3,
        max_starts_per_minute=6000.0,
        start_burst=3,
        shutdown_timeout_s=5.0,
    )

    started_three = asyncio.Event()
    running_count = 0

    async def worker(ctx: WorkerContext[int]) -> int:
        nonlocal running_count
        running_count += 1
        if running_count >= 3:
            started_three.set()
        await asyncio.sleep(10.0)
        return ctx.item

    async with BoatSwarm[int, int](adapter, config) as swarm:
        map_task = asyncio.create_task(swarm.map(list(range(10)), worker))
        await asyncio.wait_for(started_three.wait(), timeout=2.0)
        assert len(adapter.active_sandboxes) == 3

        # Idempotent abort (matches SIGINT/SIGTERM handler path)
        swarm.abort("simulated SIGINT")
        swarm.abort("duplicate SIGINT")
        run = await asyncio.wait_for(map_task, timeout=2.0)

    assert run.aborted is True
    assert run.succeeded == 0
    assert run.cancelled == 10
    assert adapter.active_sandboxes == set()
    assert len(adapter.created_sandboxes) == 3
    assert len(adapter.stopped_sandboxes) == 3


async def test_external_cancellation_cleans_up_active_sandboxes() -> None:
    adapter = MockBoatAdapter(
        create_latency_s=(0.01, 0.01),
        ready_latency_s=(0.01, 0.01),
        exec_latency_s=(0.0, 0.0),
        stop_latency_s=(0.02, 0.02),
    )
    config = SwarmConfig(
        max_concurrency=2,
        max_starts_per_minute=6000.0,
        start_burst=2,
    )

    started = asyncio.Event()

    async def worker(ctx: WorkerContext[int]) -> int:
        started.set()
        await asyncio.sleep(10.0)
        return ctx.item

    async with BoatSwarm[int, int](adapter, config) as swarm:
        map_task = asyncio.create_task(swarm.map([0, 1, 2, 3], worker))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        await asyncio.sleep(0.03)
        map_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await map_task

    assert adapter.active_sandboxes == set()
    assert len(adapter.stopped_sandboxes) == len(adapter.created_sandboxes)


async def test_async_boat_adapter_offloads_sync_sdk_to_executor() -> None:
    main_thread_id = threading.get_ident()
    observed_threads: list[tuple[int, str]] = []
    calls: list[tuple[str, Any]] = []

    class FakeBoatApi:
        def create(self, **kwargs: Any) -> Any:
            observed_threads.append((threading.get_ident(), threading.current_thread().name))
            calls.append(("create", kwargs))
            return SimpleNamespace(
                sandbox=SimpleNamespace(
                    id="bx_fake_1",
                    state="provisioning",
                    name="demo",
                    url="https://bx_fake_1.boat.dev",
                    type="default",
                )
            )

        def fork(self, sandbox_id: str, **kwargs: Any) -> Any:
            observed_threads.append((threading.get_ident(), threading.current_thread().name))
            calls.append(("fork", (sandbox_id, kwargs)))
            return SimpleNamespace(
                id="bx_fake_fork",
                status="provisioning",
                sandbox=SimpleNamespace(
                    id="bx_fake_fork",
                    state="provisioning",
                    name="forked",
                    url=None,
                    type="default",
                ),
            )

        def get(self, sandbox_id: str) -> Any:
            observed_threads.append((threading.get_ident(), threading.current_thread().name))
            calls.append(("get", sandbox_id))
            return SimpleNamespace(
                sandbox=SimpleNamespace(
                    id=sandbox_id,
                    state="ready",
                    name="demo",
                    url="https://bx_fake_1.boat.dev",
                    type="default",
                )
            )

        def command(self, sandbox_id: str, command_request: Any) -> Command200Response:
            observed_threads.append((threading.get_ident(), threading.current_thread().name))
            calls.append(("command", (sandbox_id, command_request.command)))
            return Command200Response(
                actual_instance=CommandResponse(
                    ok=True,
                    type="command.finished",
                    success=True,
                    commandId="cmd_1",
                    exitCode=0,
                    stdout="hello\n",
                    stderr="",
                    timedOut=False,
                )
            )

        def stop(self, sandbox_id: str, stop_request: Any = None) -> Any:
            observed_threads.append((threading.get_ident(), threading.current_thread().name))
            calls.append(("stop", (sandbox_id, stop_request)))
            return SimpleNamespace(ok=True)

        def delete_sandbox(self, *, sandbox_id: str, x_ascii_confirm_delete: str) -> Any:
            observed_threads.append((threading.get_ident(), threading.current_thread().name))
            calls.append(("delete", (sandbox_id, x_ascii_confirm_delete)))
            return SimpleNamespace(ok=True)

    fake_api: Any = FakeBoatApi()
    async with AsyncBoatAdapter(boat_api=fake_api, max_workers=8) as adapter:
        created = await adapter.create_sandbox(from_snapshot="base-snap", ttl_seconds=600)
        assert created.id == "bx_fake_1"
        ready = await adapter.wait_until_ready(created.id)
        assert ready.state == "ready"
        cmd = await adapter.exec_command(created.id, "echo hello")
        assert cmd.ok
        assert cmd.stdout == "hello\n"
        forked = await adapter.create_sandbox(fork_from=created.id)
        assert forked.id == "bx_fake_fork"
        await adapter.stop_sandbox(created.id, force=True)
        await adapter.delete_sandbox(forked.id)

    assert len(observed_threads) == 6
    assert all(tid != main_thread_id for tid, _ in observed_threads)
    assert all(name.startswith("boat-swarm") for _, name in observed_threads)
    create_req = calls[0][1]["create_sandbox_request"]
    assert create_req.var_from == "base-snap"
    assert create_req.type is None
    assert calls[-1] == ("delete", ("bx_fake_fork", "bx_fake_fork"))
