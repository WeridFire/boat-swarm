"""Error types, transient-failure classification, and ``Retry-After`` parsing.

Classification rules match the ``boat-sdk`` HTTP/OpenAPI exception hierarchy:

* Retryable: HTTP ``429``, ``408``, ``425``, ``5xx``, ``409`` with
  ``idempotency_in_progress``, any response body containing ``retryable: true``,
  and ``urllib3`` / socket connection errors.
* Non-retryable: ``4xx`` client errors (``400``, ``401``, ``403``, ``404``,
  ``422``), cancellation, and arbitrary worker exceptions unless explicitly
  listed in ``SwarmConfig.retry_exceptions``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import email.utils
import json
from collections.abc import Mapping
from typing import Any

import urllib3.exceptions
from boat_sdk.exceptions import ApiException


class BoatSwarmError(Exception):
    """Base exception for boat-swarm operational errors."""


class SandboxStartupError(BoatSwarmError):
    """Raised when a sandbox enters a terminal state before becoming ready."""

    def __init__(self, sandbox_id: str, state: str, detail: str | None = None) -> None:
        self.sandbox_id = sandbox_id
        self.state = state
        suffix = f": {detail}" if detail else ""
        super().__init__(f"Sandbox {sandbox_id} entered terminal state '{state}'{suffix}")


def _parse_json_body(body: Any) -> dict[str, Any]:
    if not isinstance(body, str) or not body:
        return {}
    try:
        parsed = json.loads(body)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _lookup_header(headers: Any, name: str) -> str | None:
    if not isinstance(headers, Mapping):
        return None
    target = name.lower()
    for key, value in headers.items():
        if str(key).lower() == target and value is not None:
            return str(value)
    return None


def _parse_retry_after_value(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    text = str(raw).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        parsed_dt = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=dt.UTC)
    delta = (parsed_dt - dt.datetime.now(dt.UTC)).total_seconds()
    return max(0.0, delta)


def extract_retry_after(exc: BaseException) -> float | None:
    """Extract a retry delay in seconds from an exception if available.

    Supports ``Retry-After`` HTTP headers (numeric seconds or HTTP-date),
    boat.dev JSON body fields (``retryAfterSeconds`` / ``retryAfter``),
    and a direct ``retry_after`` attribute on custom exceptions.
    """
    direct = getattr(exc, "retry_after", None)
    if direct is not None:
        parsed = _parse_retry_after_value(direct)
        if parsed is not None:
            return parsed

    headers = getattr(exc, "headers", None)
    header_val = _lookup_header(headers, "Retry-After")
    if header_val is not None:
        parsed = _parse_retry_after_value(header_val)
        if parsed is not None:
            return parsed

    body = _parse_json_body(getattr(exc, "body", None))
    for key in ("retryAfterSeconds", "retryAfter", "retry_after"):
        if key in body:
            parsed = _parse_retry_after_value(body[key])
            if parsed is not None:
                return parsed
    return None


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if *exc* represents an HTTP 429 rate-limit response."""
    return getattr(exc, "status", None) == 429


def is_retryable_error(
    exc: BaseException,
    extra_types: tuple[type[BaseException], ...] = (),
) -> bool:
    """Classify whether *exc* is transient and safe to retry."""
    if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
        return False
    if extra_types and isinstance(exc, extra_types):
        return True
    if isinstance(exc, ApiException):
        status = exc.status
        if status == 429 or status in (408, 425):
            return True
        if isinstance(status, int) and 500 <= status <= 599:
            return True
        body = _parse_json_body(exc.body)
        if body.get("retryable") is True:
            return True
        return bool(status == 409 and body.get("code") == "idempotency_in_progress")
    return isinstance(exc, (urllib3.exceptions.HTTPError, ConnectionError))


def format_error_summary(exc: BaseException) -> str:
    """Return a concise single-line summary of *exc* suitable for logs and UI."""
    if isinstance(exc, ApiException):
        status = exc.status if exc.status is not None else "?"
        reason = exc.reason or "API Error"
        body = _parse_json_body(exc.body)
        code = body.get("code") or (
            body.get("error", {}).get("code") if isinstance(body.get("error"), dict) else None
        )
        msg = body.get("message") or (
            body.get("error", {}).get("message") if isinstance(body.get("error"), dict) else None
        )
        parts = [f"HTTP {status} {reason}".strip()]
        if isinstance(code, str) and code:
            parts.append(f"[{code}]")
        if isinstance(msg, str) and msg:
            parts.append(msg)
        return " ".join(parts)
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    name = type(exc).__name__
    return f"{name}: {text}" if text else name
