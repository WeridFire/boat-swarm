from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from boat_swarm import (
    AsyncBoatAdapter,
    BoatAdapter,
    BoatSwarm,
    MockBoatAdapter,
    SwarmConfig,
    SwarmReporter,
    TaskStatus,
    WorkerContext,
)


@dataclass(frozen=True, slots=True)
class AuditTask:
    """Example unit of work fanned out across parallel sandboxes."""

    module: str
    command: str


def _build_tasks(count: int) -> list[AuditTask]:
    modules = [
        "auth",
        "billing",
        "scheduler",
        "webhooks",
        "snapshots",
        "storage",
        "networking",
        "telemetry",
        "cli",
        "sdk-python",
        "sdk-ts",
        "sandbox-init",
        "proxy",
        "rate-limiter",
        "audit-log",
        "secrets",
        "orgs",
        "ci-runner",
        "desktop",
        "metrics",
    ]
    tasks: list[AuditTask] = []
    for idx in range(count):
        name = modules[idx % len(modules)]
        suffix = f"-{idx // len(modules) + 1}" if idx >= len(modules) else ""
        mod = f"{name}{suffix}"
        tasks.append(
            AuditTask(
                module=mod,
                command=f"echo 'auditing {mod}' && uname -s && python3 --version",
            )
        )
    return tasks


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="boat-swarm-demo",
        description="Parallel boat.dev sandbox fan-out demo with live progress dashboard.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--mock",
        action="store_true",
        help="Run against MockBoatAdapter (default when BOAT_API_KEY is not set).",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Run against real boat.dev sandboxes using BOAT_API_KEY.",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Disable Rich live dashboard and emit structured plain-text lines.",
    )
    parser.add_argument(
        "--tasks",
        type=int,
        default=20,
        help="Number of parallel tasks to fan out (default: 20).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Maximum sandboxes running concurrently (default: 5).",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=None,
        help="Max sandbox starts per minute (default: 180 in mock, 10 in live).",
    )
    parser.add_argument(
        "--from-snapshot",
        type=str,
        default=None,
        help="Optional boat.dev saved snapshot name or share code to boot from.",
    )
    parser.add_argument(
        "--fork-from",
        type=str,
        default=None,
        help="Optional existing boat.dev sandbox ID to fork from.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-task timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--keep-alive-on-failure",
        action="store_true",
        help="Leave failed sandboxes running for post-mortem inspection.",
    )
    return parser.parse_args(argv)


async def run_demo(args: argparse.Namespace) -> int:
    has_api_key = bool(os.getenv("BOAT_API_KEY"))
    use_live = args.live or (not args.mock and has_api_key)

    if use_live and not has_api_key:
        print(
            "Error: --live requires BOAT_API_KEY to be set in the environment.",
            file=sys.stderr,
        )
        return 2

    tasks = _build_tasks(max(1, args.tasks))
    rate = args.rate if args.rate is not None else (10.0 if use_live else 240.0)

    adapter: BoatAdapter
    if use_live:
        adapter = AsyncBoatAdapter.from_env(max_workers=max(32, args.concurrency * 2))
        mode_label = "live (boat.dev)"
    else:
        fail_indices = {min(13, len(tasks) - 1)} if len(tasks) >= 5 else set()
        adapter = MockBoatAdapter(
            create_latency_s=(0.08, 0.16),
            ready_latency_s=(0.08, 0.16),
            exec_latency_s=(0.25, 0.55),
            stop_latency_s=(0.03, 0.06),
            rate_limit_every=7,
            retry_after_s=0.35,
            fail_task_indices=fail_indices,
            seed=42,
        )
        mode_label = "mock"

    async def worker(ctx: WorkerContext[AuditTask]) -> str:
        ctx.check_cancelled()
        result = await ctx.sandbox.exec(ctx.item.command, timeout_seconds=30)
        if not result.ok:
            raise RuntimeError(f"Command failed (exit={result.exit_code}): {result.stderr.strip()}")
        return f"{ctx.item.module}: {result.stdout.strip()}"

    reporter = SwarmReporter(
        total=len(tasks),
        max_concurrency=args.concurrency,
        plain=True if args.plain else None,
        title=f"boat-swarm demo [{mode_label}]",
    )

    config = SwarmConfig(
        from_snapshot=args.from_snapshot,
        fork_from=args.fork_from,
        max_concurrency=args.concurrency,
        max_starts_per_minute=rate,
        start_burst=min(2, args.concurrency) if not use_live else 1,
        max_retries=3,
        retry_base_delay_s=0.25 if not use_live else 1.5,
        task_timeout_s=args.timeout,
        keep_alive_on_failure=args.keep_alive_on_failure,
        cleanup_on_exit=True,
        on_event=reporter.on_event,
    )

    with reporter:
        async with BoatSwarm[AuditTask, str](adapter, config) as swarm:
            run = await swarm.map(tasks, worker)

    print(
        f"\nSummary ({mode_label}): "
        f"succeeded={run.succeeded}/{run.total} "
        f"failed={run.failed} cancelled={run.cancelled} "
        f"retried={run.retried} duration={run.total_duration_s:.2f}s"
    )
    if isinstance(adapter, MockBoatAdapter):
        print(
            f"Mock telemetry: created={len(adapter.created_sandboxes)} "
            f"stopped={len(adapter.stopped_sandboxes)} "
            f"active={len(adapter.active_sandboxes)} "
            f"peak_active={adapter.peak_active_sandboxes} "
            f"429_hits={adapter.rate_limit_hits}"
        )

    failures = [r for r in run.results if r.status is TaskStatus.FAILED]
    if failures:
        print("Failed tasks:")
        for r in failures:
            kept = " [kept alive]" if r.kept_alive else ""
            print(f"  - task #{r.task_index} ({tasks[r.task_index].module}){kept}: {r.error}")

    return 130 if run.aborted else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(run_demo(args))


if __name__ == "__main__":
    raise SystemExit(main())
