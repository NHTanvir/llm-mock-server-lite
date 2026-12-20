"""SSE framing, text chunking, and the faults that happen mid-stream."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any


def frame(data: Any, event: str | None = None) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return (f"event: {event}\n" if event else "").encode() + f"data: {payload}\n\n".encode()


def chunks(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), max(1, size))] or [""]


def paced(frames: list[bytes], delay_ms: int = 0, after_events: int | None = None) -> Iterator[bytes]:
    """Yield frames, optionally pausing between them, and stop early (a dropped connection) after N events."""
    for i, f in enumerate(frames):
        if after_events is not None and i >= after_events:
            return
        if delay_ms and i:
            time.sleep(delay_ms / 1000)
        yield f
