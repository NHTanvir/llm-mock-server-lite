"""While a mock is active, a DNS lookup for a real provider host fails the test with the host's name."""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterable
from typing import Any

DEFAULT_BLOCKED = (
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "api.mistral.ai",
    "api.groq.com",
    "openrouter.ai",
    "api.cohere.com",
    "api.together.xyz",
    "api.deepseek.com",
    "api.x.ai",
)


class RealAPICallBlocked(OSError):
    def __init__(self, host: str) -> None:
        super().__init__(
            f"a real API call to {host} was blocked: build the client after the llm_mock fixture starts, or point it at llm_mock.url"
        )
        self.host = host


_lock = threading.Lock()
_active: list[set[str]] = []
_orig: Any = None
attempts: list[str] = []


def _guarded(host: Any, *args: Any, **kwargs: Any) -> Any:
    h = host.decode() if isinstance(host, bytes) else str(host or "")
    with _lock:
        blocked = set().union(*_active) if _active else set()
    if h.lower() in blocked:
        attempts.append(h)
        raise RealAPICallBlocked(h)
    return _orig(host, *args, **kwargs)


def activate(hosts: Iterable[str]) -> None:
    global _orig
    with _lock:
        if not _active:
            _orig = socket.getaddrinfo
            socket.getaddrinfo = _guarded
        _active.append({h.lower() for h in hosts})


def deactivate() -> list[str]:
    """Stop guarding and return the hosts that were attempted while active (the caller fails the test with them)."""
    global _orig
    with _lock:
        if _active:
            _active.pop()
        if not _active and _orig is not None:
            socket.getaddrinfo = _orig
            _orig = None
        seen, attempts[:] = list(dict.fromkeys(attempts)), []
    return seen
