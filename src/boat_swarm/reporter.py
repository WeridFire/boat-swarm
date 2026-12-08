"""Live terminal progress reporter with automatic Rich / plain-text fallback."""

from __future__ import annotations

import sys
import time
from collections import deque
from types import TracebackType
from typing import TextIO

from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from boat_swarm.types import EventKind, SwarmEvent


def _format_elapsed(seconds: float) -> str:
    total = max(0.0, seconds)
    mins, secs = divmod(total, 60.0)
    if mins >= 1:
        return f"{int(mins):02d}:{secs:04.1f}"
    return f"{secs:04.1f}s"


class SwarmReporter:
    """Live progress reporter for :class:`BoatSwarm` runs.

    Renders a live ``Rich`` dashboard when attached to an interactive TTY and
    automatically falls back to structured single-line plain-text logs when
    stdout is redirected or ``plain=True``.
    """

    def __init__(
        self,
        *,
        total: int | None = None,
        max_concurrency: int | None = None,
        plain: bool | None = None,
        stream: TextIO | None = None,
        title: str = "boat-swarm",
        max_log_lines: int = 6,
        refresh_per_second: float = 8.0,
    ) -> None:
        self._stream: TextIO = stream if stream is not None else sys.stdout
        is_tty = bool(getattr(self._stream, "isatty", lambda: False)())
        self._use_rich = (not plain) if plain is not None else is_tty
        self._title = title
        self._total = total or 0
        self._max_concurrency = max_concurrency
        self._refresh_per_second = refresh_per_second

        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._active_concurrency = 0
        self._retries = 0
        self._aborted = False
        self._task_states: dict[int, str] = {}
        self._logs: deque[str] = deque(maxlen=max(1, max_log_lines))

        self._console: Console | None = (
            Console(file=self._stream, force_terminal=True) if self._use_rich else None
        )
        self._live: Live | None = None

    @property
    def is_rich(self) -> bool:
        return self._use_rich

    def __enter__(self) -> SwarmReporter:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.stop()

    def start(self) -> None:
        if self._started_at is None:
            self._started_at = time.monotonic()
        if self._use_rich and self._console is not None and self._live is None:
            self._live = Live(
                self.render(),
                console=self._console,
                refresh_per_second=self._refresh_per_second,
                transient=False,
            )
            self._live.start()

    def stop(self) -> None:
        if self._live is not None:
            self._live.update(self.render(), refresh=True)
            self._live.stop()
            self._live = None

    def counts(self) -> dict[str, int]:
        counts = {
            "queued": 0,
            "starting": 0,
            "running": 0,
            "retrying": 0,
            "done": 0,
            "failed": 0,
            "cancelled": 0,
        }
        for state in self._task_states.values():
            if state in counts:
                counts[state] += 1
        return counts

    def _elapsed_s(self, now: float | None = None) -> float:
        if self._started_at is None:
            return 0.0
        end = self._finished_at if self._finished_at is not None else (now or time.monotonic())
        return max(0.0, end - self._started_at)

    def _append_log(self, line: str) -> None:
        self._logs.append(line)

    def _write_plain(self, line: str) -> None:
        self._stream.write(f"{line}\n")
        self._stream.flush()

    def on_event(self, event: SwarmEvent) -> None:
        """Event callback compatible with ``SwarmConfig.on_event``."""
        if self._started_at is None:
            self._started_at = event.timestamp
        if event.total_tasks is not None and event.total_tasks > 0:
            self._total = event.total_tasks
        if event.active_concurrency is not None:
            self._active_concurrency = max(0, event.active_concurrency)

        elapsed_tag = _format_elapsed(self._elapsed_s(event.timestamp))
        plain_line: str | None = None

        if event.kind is EventKind.RUN_STARTED:
            self._started_at = event.timestamp
            self._finished_at = None
            conc_str = (
                f" max_concurrency={self._max_concurrency}"
                if self._max_concurrency is not None
                else ""
            )
            plain_line = f"[{elapsed_tag}] event=run_started tasks={self._total}{conc_str}"
        elif event.kind is EventKind.TASK_QUEUED and event.task_index is not None:
            self._task_states[event.task_index] = "queued"
        elif event.kind is EventKind.TASK_STARTING and event.task_index is not None:
            self._task_states[event.task_index] = "starting"
        elif event.kind is EventKind.TASK_RUNNING and event.task_index is not None:
            self._task_states[event.task_index] = "running"
        elif event.kind is EventKind.TASK_RETRYING and event.task_index is not None:
            self._task_states[event.task_index] = "retrying"
            self._retries += 1
            delay = f"{event.retry_delay_s:.2f}s" if event.retry_delay_s is not None else "?"
            reason = event.error or "transient error"
            log_msg = (
                f"[{elapsed_tag}] task #{event.task_index:02d} retrying "
                f"(attempt {event.attempt}/{event.max_attempts}, wait {delay}): {reason}"
            )
            self._append_log(log_msg)
            plain_line = (
                f"[{elapsed_tag}] event=task_retrying task={event.task_index} "
                f"attempt={event.attempt}/{event.max_attempts} wait={delay} error={reason!r}"
            )
        elif event.kind is EventKind.TASK_SUCCEEDED and event.task_index is not None:
            self._task_states[event.task_index] = "done"
            dur = f"{event.duration_s:.2f}s" if event.duration_s is not None else "?"
            counts = self.counts()
            completed = counts["done"] + counts["failed"] + counts["cancelled"]
            plain_line = (
                f"[{elapsed_tag}] event=task_succeeded task={event.task_index} "
                f"sandbox={event.sandbox_id or '-'} duration={dur} "
                f"progress={completed}/{self._total}"
            )
        elif event.kind is EventKind.TASK_FAILED and event.task_index is not None:
            self._task_states[event.task_index] = "failed"
            reason = event.error or "error"
            log_msg = (
                f"[{elapsed_tag}] task #{event.task_index:02d} FAILED "
                f"(attempts={event.attempt}): {reason}"
            )
            self._append_log(log_msg)
            plain_line = (
                f"[{elapsed_tag}] event=task_failed task={event.task_index} "
                f"sandbox={event.sandbox_id or '-'} attempts={event.attempt} error={reason!r}"
            )
        elif event.kind is EventKind.TASK_CANCELLED and event.task_index is not None:
            self._task_states[event.task_index] = "cancelled"
            plain_line = (
                f"[{elapsed_tag}] event=task_cancelled task={event.task_index} "
                f"sandbox={event.sandbox_id or '-'}"
            )
        elif event.kind is EventKind.SANDBOX_KEPT_ALIVE and event.sandbox_id is not None:
            log_msg = (
                f"[{elapsed_tag}] kept failed sandbox alive for inspection: {event.sandbox_id}"
            )
            self._append_log(log_msg)
            plain_line = (
                f"[{elapsed_tag}] event=sandbox_kept_alive task={event.task_index} "
                f"sandbox={event.sandbox_id}"
            )
        elif event.kind is EventKind.ABORT_REQUESTED:
            self._aborted = True
            msg = event.message or "abort requested"
            log_msg = f"[{elapsed_tag}] ABORT: {msg} — tearing down active sandboxes..."
            self._append_log(log_msg)
            plain_line = f"[{elapsed_tag}] event=abort_requested reason={msg!r}"
        elif event.kind is EventKind.RUN_FINISHED:
            self._finished_at = event.timestamp
            self._active_concurrency = 0
            counts = self.counts()
            plain_line = (
                f"[{elapsed_tag}] event=run_finished done={counts['done']} "
                f"failed={counts['failed']} cancelled={counts['cancelled']} "
                f"retried={self._retries} aborted={self._aborted}"
            )

        if self._use_rich:
            if self._live is not None:
                self._live.update(self.render())
        elif plain_line is not None:
            self._write_plain(plain_line)

    def render(self) -> Panel:
        """Build the current Rich dashboard renderable."""
        counts = self.counts()
        total = max(self._total, len(self._task_states))
        completed = counts["done"] + counts["failed"] + counts["cancelled"]
        elapsed = _format_elapsed(self._elapsed_s())

        metrics = Table.grid(expand=True, padding=(0, 2))
        metrics.add_column(justify="left")
        metrics.add_column(justify="left")
        metrics.add_column(justify="left")
        metrics.add_column(justify="left")
        metrics.add_column(justify="left")
        metrics.add_column(justify="left")

        metrics.add_row(
            Text.assemble(("Queued ", "dim"), (str(counts["queued"]), "bold white")),
            Text.assemble(("Starting ", "dim"), (str(counts["starting"]), "bold cyan")),
            Text.assemble(("Running ", "dim"), (str(counts["running"]), "bold blue")),
            Text.assemble(("Retrying ", "dim"), (str(counts["retrying"]), "bold yellow")),
            Text.assemble(("Done ", "dim"), (str(counts["done"]), "bold green")),
            Text.assemble(("Failed ", "dim"), (str(counts["failed"]), "bold red")),
        )

        conc_text = (
            f"{self._active_concurrency}/{self._max_concurrency}"
            if self._max_concurrency is not None
            else str(self._active_concurrency)
        )
        pct = (completed / total * 100.0) if total > 0 else 0.0
        status_line = Text.assemble(
            ("Progress: ", "dim"),
            (f"{completed}/{total} ({pct:5.1f}%)", "bold"),
            ("   Active: ", "dim"),
            (conc_text, "bold cyan"),
            ("   Retries: ", "dim"),
            (str(self._retries), "bold yellow" if self._retries else "dim"),
            ("   Elapsed: ", "dim"),
            (elapsed, "bold"),
        )
        if counts["cancelled"] > 0 or self._aborted:
            status_line.append(f"   Cancelled: {counts['cancelled']}", style="bold magenta")

        bar = ProgressBar(
            total=max(1, total),
            completed=completed,
            complete_style="green" if counts["failed"] == 0 else "yellow",
            finished_style="bold green" if counts["failed"] == 0 else "bold yellow",
        )

        layout = Table.grid(expand=True)
        layout.add_column(ratio=1)
        layout.add_row(bar)
        layout.add_row(status_line)
        layout.add_row(metrics)
        if self._logs:
            log_text = Text()
            for idx, line in enumerate(self._logs):
                if idx > 0:
                    log_text.append("\n")
                style = "red" if "FAILED" in line or "ABORT" in line else "yellow"
                log_text.append(line, style=style)
            layout.add_row(Text(""))
            layout.add_row(log_text)

        border_style = "magenta" if self._aborted else ("green" if self._finished_at else "cyan")
        return Panel(
            layout,
            title=f"[bold]{escape(self._title)}[/bold]",
            border_style=border_style,
            padding=(0, 1),
        )
