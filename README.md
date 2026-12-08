# boat-swarm

Minimal `asyncio` fan-out and parallel sandbox orchestration built on top of [`boat-sdk`](https://docs.boat.dev/sdks/overview) (`boat.dev`).

## Why

Spawning dozens of concurrent sandboxes directly on top of the synchronous `boat-sdk` hits four operational pitfalls:

- **Thread/pool starvation** — Python's default executor caps threads and blocking `wait_until_ready()` polling ties up worker threads.
- **Start rate-limit bursts (`429`)** — simultaneous `POST /sandboxes` calls trip start quotas without pacing or `Retry-After` handling.
- **Failure cascades** — one failed sandbox aborts a naive `asyncio.gather` batch.
- **Orphaned VMs on `Ctrl+C`** — interrupting a run leaves active sandboxes burning credits until TTL expiry.

`boat-swarm` wraps `BoatApi` with a dedicated `ThreadPoolExecutor`, non-blocking event-loop polling, an async token-bucket start pacer, isolated retries with `Retry-After` jitter, a live `Rich` (+ plain fallback) reporter, and signal-safe parallel teardown.

## Quickstart

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
```

Run the interactive demo with zero setup (`--mock` is the default without an API key):

```bash
uv run python examples/demo.py --mock
```

Run against real `boat.dev` sandboxes:

```bash
export BOAT_API_KEY="boat_..."
uv run python examples/demo.py --live --tasks 5 --concurrency 2
```

Pass `--plain` for structured non-TTY / CI output, or `--from-snapshot <name>` / `--fork-from <sandbox_id>` to boot from a warm state.

## Library Usage

```python
import asyncio
from boat_swarm import (
    AsyncBoatAdapter,
    BoatSwarm,
    SwarmConfig,
    SwarmReporter,
    WorkerContext,
)


async def worker(ctx: WorkerContext[str]) -> str:
    ctx.check_cancelled()
    res = await ctx.sandbox.exec(f"pytest tests/test_{ctx.item}.py", timeout_seconds=60)
    if not res.ok:
        raise RuntimeError(res.stderr or f"exit={res.exit_code}")
    return res.stdout


async def main() -> None:
    items = ["auth", "billing", "scheduler", "webhooks", "snapshots"]
    reporter = SwarmReporter(total=len(items), max_concurrency=3)

    config = SwarmConfig(
        from_snapshot="warm-repo",  # or fork_from="bx_..."
        max_concurrency=3,
        max_starts_per_minute=10.0,
        max_retries=3,
        task_timeout_s=180.0,
        cleanup_on_exit=True,
        on_event=reporter.on_event,
    )

    with reporter:
        async with BoatSwarm[str, str](AsyncBoatAdapter.from_env(max_workers=32), config) as swarm:
            result = await swarm.map(items, worker)

    print(f"{result.succeeded}/{result.total} succeeded, {result.failed} failed, {result.retried} retries")


asyncio.run(main())
```

## Key Configuration (`SwarmConfig`)

| Option | Default | Purpose |
| --- | --- | --- |
| `from_snapshot` / `fork_from` | `None` | Boot from a saved snapshot (`from`) or fork an existing sandbox. |
| `max_concurrency` | `10` | Max concurrent sandboxes (`asyncio.Semaphore`). |
| `max_starts_per_minute` | `10.0` | Async token-bucket pacer for sandbox starts. |
| `max_retries` | `3` | Per-task retries on `429`, `5xx`, and transient network errors. |
| `task_timeout_s` | `None` | Per-task `asyncio.timeout` with guaranteed sandbox cleanup. |
| `keep_alive_on_failure` | `False` | Keep failed sandboxes alive for debugging. |
| `delete_on_cleanup` | `False` | Delete sandboxes permanently instead of stopping them. |
| `cleanup_on_exit` | `True` | Register `SIGINT`/`SIGTERM` handlers for parallel teardown. |
| `on_event` | `None` | Lifecycle hook (e.g. `SwarmReporter.on_event`). |

## Development

```bash
ruff check .
mypy src tests examples
pytest
```
