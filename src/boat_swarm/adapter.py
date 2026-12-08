"""Async adapter protocol and thread-pool-backed wrapper over ``boat-sdk``.

``AsyncBoatAdapter`` isolates synchronous ``BoatApi`` / ``urllib3`` calls inside
a dedicated :class:`concurrent.futures.ThreadPoolExecutor` sized for high swarm
concurrency, while keeping polling sleeps (readiness and prompt completion)
non-blocking on the ``asyncio`` event loop.
"""

from __future__ import annotations

import asyncio
import functools
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from types import TracebackType
from typing import Any, Protocol, TypeVar, runtime_checkable

from boat_sdk import ApiClient, Configuration, _shared
from boat_sdk.api.boat_api import BoatApi
from boat_sdk.exceptions import ApiException
from boat_sdk.models.command_request import CommandRequest
from boat_sdk.models.command_response import CommandResponse
from boat_sdk.models.create_sandbox_request import CreateSandboxRequest
from boat_sdk.models.file_write_request import FileWriteRequest
from boat_sdk.models.fork_request import ForkRequest
from boat_sdk.models.prompt_request import PromptRequest
from boat_sdk.models.saved_snapshot_save_request import SavedSnapshotSaveRequest
from boat_sdk.models.stop_request import StopRequest

from boat_swarm.errors import SandboxStartupError
from boat_swarm.types import CommandResult, PromptResult, SandboxInfo

_T = TypeVar("_T")

DEFAULT_BOAT_BASE_URL = "https://boat.dev/api/v1"
_READY_STATES = frozenset({"ready", "idle", "running"})
_TERMINAL_STATES = frozenset({"archived", "archiving", "error"})
_TERMINAL_PROMPT_STATES = frozenset({"finished", "failed"})


@runtime_checkable
class BoatAdapter(Protocol):
    """Async adapter interface for boat.dev sandbox lifecycle and execution."""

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
    ) -> SandboxInfo: ...

    async def wait_until_ready(
        self,
        sandbox_id: str,
        *,
        timeout_s: float = 300.0,
        poll_interval_s: float = 1.5,
    ) -> SandboxInfo: ...

    async def exec_command(
        self,
        sandbox_id: str,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_seconds: int = 60,
    ) -> CommandResult: ...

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
    ) -> PromptResult: ...

    async def read_file(self, sandbox_id: str, path: str) -> str: ...

    async def write_file(self, sandbox_id: str, path: str, content: str) -> None: ...

    async def save_snapshot(self, sandbox_id: str, name: str) -> str: ...

    async def stop_sandbox(self, sandbox_id: str, *, force: bool = False) -> None: ...

    async def delete_sandbox(self, sandbox_id: str) -> None: ...

    async def aclose(self) -> None: ...


class SandboxHandle:
    """Ergonomic async handle bound to a single provisioned sandbox."""

    def __init__(self, adapter: BoatAdapter, info: SandboxInfo) -> None:
        self._adapter = adapter
        self._info = info

    @property
    def id(self) -> str:
        return self._info.id

    @property
    def info(self) -> SandboxInfo:
        return self._info

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_seconds: int = 60,
    ) -> CommandResult:
        """Run a shell command inside this sandbox."""
        return await self._adapter.exec_command(
            self.id,
            command,
            cwd=cwd,
            env=env,
            timeout_seconds=timeout_seconds,
        )

    async def prompt(
        self,
        prompt: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        wait: bool = True,
        poll_interval_s: float = 2.0,
        timeout_s: float = 600.0,
    ) -> PromptResult:
        """Send an agent prompt to this sandbox."""
        return await self._adapter.prompt(
            self.id,
            prompt,
            provider=provider,
            model=model,
            reasoning_effort=reasoning_effort,
            wait=wait,
            poll_interval_s=poll_interval_s,
            timeout_s=timeout_s,
        )

    async def read_file(self, path: str) -> str:
        """Read a UTF-8 file from the sandbox filesystem."""
        return await self._adapter.read_file(self.id, path)

    async def write_file(self, path: str, content: str) -> None:
        """Write a UTF-8 file inside the sandbox filesystem."""
        await self._adapter.write_file(self.id, path, content)

    async def save_snapshot(self, name: str) -> str:
        """Save a named reusable snapshot of this sandbox."""
        return await self._adapter.save_snapshot(self.id, name)

    async def stop(self, *, force: bool = False) -> None:
        """Stop this sandbox."""
        await self._adapter.stop_sandbox(self.id, force=force)

    async def delete(self) -> None:
        """Permanently delete this sandbox."""
        await self._adapter.delete_sandbox(self.id)

    def __repr__(self) -> str:
        return f"SandboxHandle(id={self.id!r}, state={self._info.state!r})"


def _sandbox_to_info(sandbox: Any) -> SandboxInfo:
    return SandboxInfo(
        id=str(sandbox.id),
        state=str(getattr(sandbox, "state", "unknown")),
        name=getattr(sandbox, "name", None),
        url=getattr(sandbox, "url", None),
        sandbox_type=getattr(sandbox, "type", None),
    )


class AsyncBoatAdapter:
    """Non-blocking asyncio wrapper over the synchronous ``boat-sdk`` client.

    Offloads blocking ``BoatApi`` HTTP calls to a dedicated
    :class:`concurrent.futures.ThreadPoolExecutor` sized for high concurrency,
    and performs readiness/prompt polling on the event loop so sleeping pollers
    never tie up worker threads.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        host: str | None = None,
        max_workers: int = 32,
        boat_api: BoatApi | None = None,
        api_client: ApiClient | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1.")

        self._owns_client = boat_api is None and api_client is None
        if boat_api is not None:
            self._api = boat_api
            self._client = getattr(boat_api, "api_client", api_client)
        elif api_client is not None:
            self._client = api_client
            self._api = BoatApi(api_client)
        else:
            resolved_key = api_key or os.getenv("BOAT_API_KEY")
            if not resolved_key:
                raise ValueError("Provide api_key or set the BOAT_API_KEY environment variable.")
            resolved_host = host or os.getenv("BOAT_BASE_URL", DEFAULT_BOAT_BASE_URL)
            configuration = Configuration(
                host=resolved_host,
                access_token=resolved_key,
                connection_pool_maxsize=max(max_workers, 32),
            )
            self._client = ApiClient(configuration)
            self._api = BoatApi(self._client)

        self._max_workers = max_workers
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="boat-swarm",
        )
        self._closed = False

    @classmethod
    def from_env(cls, *, max_workers: int = 32) -> AsyncBoatAdapter:
        """Create an adapter configured from ``BOAT_API_KEY`` and ``BOAT_BASE_URL``."""
        return cls(max_workers=max_workers)

    @property
    def max_workers(self) -> int:
        return self._max_workers

    async def __aenter__(self) -> AsyncBoatAdapter:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def _run(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        if self._closed:
            raise RuntimeError("AsyncBoatAdapter is already closed.")
        loop = asyncio.get_running_loop()
        call = functools.partial(fn, *args, **kwargs)
        return await loop.run_in_executor(self._executor, call)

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
        if fork_from is not None:
            fork_kwargs: dict[str, Any] = {}
            if sandbox_type is not None:
                fork_kwargs["type"] = sandbox_type
            if ttl_seconds is not None:
                fork_kwargs["ttl_seconds"] = ttl_seconds
            if labels is not None:
                fork_kwargs["labels"] = labels
            if env is not None:
                fork_kwargs["env"] = env
            if environment is not None:
                fork_kwargs["environment"] = environment
            if no_env:
                fork_kwargs["no_env"] = True
            fork_req = ForkRequest(**fork_kwargs)
            response = await self._run(
                self._api.fork,
                fork_from,
                idempotency_key=idempotency_key,
                fork_request=fork_req,
            )
            if response.sandbox is not None:
                return _sandbox_to_info(response.sandbox)
            return SandboxInfo(id=str(response.id), state=str(response.status))

        create_kwargs: dict[str, Any] = {
            "snapshots": snapshots,
            "no_env": no_env,
            # Omit environment/monitoring unless explicitly specified so boat.dev
            # uses the account's own defaults (avoids unknown_environment or
            # 409 monitoring_off_for_account on custom org configs).
            "environment": environment,
            "monitoring": None,
        }
        if from_snapshot is not None:
            create_kwargs["var_from"] = from_snapshot
            # When creating from a saved snapshot, omit type unless explicitly requested
            # so boat.dev inherits the snapshot's machine type.
            create_kwargs["type"] = sandbox_type
        elif sandbox_type is not None:
            create_kwargs["type"] = sandbox_type
        if name is not None:
            create_kwargs["name"] = name
        if ttl_seconds is not None:
            create_kwargs["ttl_seconds"] = ttl_seconds
        if labels is not None:
            create_kwargs["labels"] = labels
        if env is not None:
            create_kwargs["env"] = env

        request = CreateSandboxRequest(**create_kwargs)
        created = await self._run(
            self._api.create,
            idempotency_key=idempotency_key,
            create_sandbox_request=request,
        )
        return _sandbox_to_info(created.sandbox)

    async def wait_until_ready(
        self,
        sandbox_id: str,
        *,
        timeout_s: float = 300.0,
        poll_interval_s: float = 1.5,
    ) -> SandboxInfo:
        deadline = time.monotonic() + timeout_s
        while True:
            info_resp = await self._run(self._api.get, sandbox_id)
            sandbox = info_resp.sandbox
            state = str(getattr(sandbox, "state", "unknown"))
            if state in _READY_STATES:
                return _sandbox_to_info(sandbox)
            if state in _TERMINAL_STATES:
                raise SandboxStartupError(
                    sandbox_id=sandbox_id,
                    state=state,
                    detail=getattr(sandbox, "error", None),
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out after {timeout_s:.1f}s waiting for sandbox {sandbox_id} to become ready (last state: {state})."
                )
            await asyncio.sleep(min(poll_interval_s, remaining))

    async def exec_command(
        self,
        sandbox_id: str,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_seconds: int = 60,
    ) -> CommandResult:
        request = CommandRequest(
            command=command,
            cwd=cwd,
            env=env,
            timeoutSeconds=timeout_seconds,
        )
        # Match boat_helpers.exec_command retry semantics for starting/restoring sandboxes
        # without blocking an executor thread with time.sleep().
        deadline = time.monotonic() + float(_shared.STREAM_RETRY_SECONDS)
        while True:
            try:
                raw = await self._run(self._api.command, sandbox_id, request)
                break
            except ApiException as exc:
                if not _shared.is_retryable(exc) or time.monotonic() + 1.0 >= deadline:
                    raise
                await asyncio.sleep(1.0)

        instance = raw.actual_instance
        if isinstance(instance, CommandResponse):
            return CommandResult(
                exit_code=int(instance.exit_code) if instance.exit_code is not None else -1,
                stdout=str(instance.stdout),
                stderr=str(instance.stderr),
                timed_out=bool(instance.timed_out),
                command_id=instance.command_id,
            )
        raise RuntimeError(
            f"Unexpected command response payload for sandbox {sandbox_id}: {type(instance).__name__}"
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
        if provider is None and model is None and reasoning_effort is None:
            # Boat runs prompts with no explicit provider on the account's default
            # harness; model_construct matches boat_sdk._shared.as_prompt_request.
            request = PromptRequest.model_construct(prompt=prompt)
        else:
            request = PromptRequest(
                provider=provider,
                model=model,
                reasoningEffort=reasoning_effort,
                prompt=prompt,
            )
        queued = await self._run(self._api.prompt, sandbox_id, request)
        prompt_id = str(queued.prompt_id)
        conversation_id = (
            str(queued.conversation_id) if queued.conversation_id is not None else None
        )
        status = str(queued.status)

        if not wait:
            return PromptResult(
                prompt_id=prompt_id,
                status=status,
                conversation_id=conversation_id,
            )

        deadline = time.monotonic() + timeout_s
        while True:
            run_resp = await self._run(self._api.prompt_run_status, sandbox_id, prompt_id)
            run = run_resp.prompt_run
            status = str(run.status)
            if status in _TERMINAL_PROMPT_STATES:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out after {timeout_s:.1f}s waiting for prompt {prompt_id} on {sandbox_id}."
                )
            await asyncio.sleep(min(poll_interval_s, remaining))

        output = await self._fetch_latest_response_text(sandbox_id, conversation_id)
        return PromptResult(
            prompt_id=prompt_id,
            status=status,
            conversation_id=conversation_id,
            output=output,
        )

    async def _fetch_latest_response_text(
        self,
        sandbox_id: str,
        conversation_id: str | None,
    ) -> str | None:
        try:
            events_resp = await self._run(
                self._api.events,
                sandbox_id,
                limit=10,
                type="response",
                conversation=conversation_id,
            )
        except Exception:
            return None
        events = getattr(events_resp, "events", None) or []
        for event in reversed(events):
            actual = getattr(event, "actual_instance", event)
            data = getattr(actual, "data", None)
            content = getattr(data, "content", None)
            if isinstance(content, str) and content:
                return content
        return None

    async def read_file(self, sandbox_id: str, path: str) -> str:
        resp = await self._run(self._api.read_file, sandbox_id, path, encoding="utf8")
        return str(resp.content)

    async def write_file(self, sandbox_id: str, path: str, content: str) -> None:
        req = FileWriteRequest(path=path, content=content, encoding="utf8")
        await self._run(self._api.write_file, sandbox_id, req)

    async def save_snapshot(self, sandbox_id: str, name: str) -> str:
        req = SavedSnapshotSaveRequest(sandboxId=sandbox_id, name=name)
        resp = await self._run(self._api.save_saved_snapshot, req)
        snapshot = getattr(resp, "snapshot", None)
        if snapshot is not None and getattr(snapshot, "name", None):
            return str(snapshot.name)
        return name

    async def stop_sandbox(self, sandbox_id: str, *, force: bool = False) -> None:
        stop_req = StopRequest(force=True) if force else None
        await self._run(self._api.stop, sandbox_id, stop_request=stop_req)

    async def delete_sandbox(self, sandbox_id: str) -> None:
        await self._run(
            self._api.delete_sandbox,
            sandbox_id=sandbox_id,
            x_ascii_confirm_delete=sandbox_id,
        )

    async def aclose(self) -> None:
        """Shut down the dedicated thread pool and clear HTTP connection pools."""
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self._owns_client and self._client is not None:
            rest_client = getattr(self._client, "rest_client", None)
            pool_manager = getattr(rest_client, "pool_manager", None)
            if pool_manager is not None and hasattr(pool_manager, "clear"):
                pool_manager.clear()
