from __future__ import annotations

import io

from rich.console import Console

from boat_swarm import (
    BoatSwarm,
    MockBoatAdapter,
    SwarmConfig,
    SwarmReporter,
)
from boat_swarm.types import WorkerContext


async def test_plain_reporter_auto_fallback_for_non_tty() -> None:
    stream = io.StringIO()
    reporter = SwarmReporter(total=4, max_concurrency=2, stream=stream)
    assert reporter.is_rich is False

    adapter = MockBoatAdapter(
        create_latency_s=(0.0, 0.0),
        ready_latency_s=(0.0, 0.0),
        exec_latency_s=(0.01, 0.01),
        stop_latency_s=(0.0, 0.0),
        rate_limit_first_n=1,
        retry_after_s=0.01,
        fail_task_indices={2},
    )
    config = SwarmConfig(
        max_concurrency=2,
        max_starts_per_minute=6000.0,
        start_burst=2,
        retry_base_delay_s=0.01,
        on_event=reporter.on_event,
    )

    async def worker(ctx: WorkerContext[int]) -> str:
        res = await ctx.sandbox.exec("echo hi")
        return res.stdout

    with reporter:
        async with BoatSwarm[int, str](adapter, config) as swarm:
            run = await swarm.map([0, 1, 2, 3], worker)

    assert run.succeeded == 3
    assert run.failed == 1

    output = stream.getvalue()
    assert "event=run_started tasks=4" in output
    assert "event=task_retrying" in output
    assert "event=task_succeeded" in output
    assert "event=task_failed task=2" in output
    assert "event=run_finished done=3 failed=1" in output


async def test_rich_reporter_renders_panel() -> None:
    stream = io.StringIO()
    reporter = SwarmReporter(
        total=3,
        max_concurrency=2,
        plain=False,
        stream=stream,
        title="boat-swarm [mock]",
    )
    assert reporter.is_rich is True

    adapter = MockBoatAdapter(
        create_latency_s=(0.0, 0.0),
        ready_latency_s=(0.0, 0.0),
        exec_latency_s=(0.01, 0.01),
        stop_latency_s=(0.0, 0.0),
        fail_task_indices={1},
    )
    config = SwarmConfig(
        max_concurrency=2,
        max_starts_per_minute=6000.0,
        start_burst=2,
        on_event=reporter.on_event,
    )

    async def worker(ctx: WorkerContext[int]) -> int:
        await ctx.sandbox.exec("echo ok")
        return ctx.item

    async with BoatSwarm[int, int](adapter, config) as swarm:
        await swarm.map([0, 1, 2], worker)

    panel = reporter.render()
    console = Console(file=io.StringIO(), width=100, force_terminal=False)
    console.print(panel)
    rendered = console.file.getvalue()  # type: ignore[attr-defined]
    assert "boat-swarm [mock]" in rendered
    assert "3/3" in rendered
    assert "FAILED" in rendered
