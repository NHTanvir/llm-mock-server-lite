"""A reply that does not depend on any wire: text, tool calls, usage, errors and faults."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Reply:
    text: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] | None = None
    stop: str | None = None
    refusal: str | None = None
    error: dict[str, Any] | None = None
    fault: str | None = None
    after_events: int = 3
    delay_ms: int = 0
    chunk_size: int = 8
    embedding: list[float] | None = None
    raw: dict[str, Any] | None = None

    @staticmethod
    def of(value: dict[str, Any] | Reply) -> Reply:
        if isinstance(value, Reply):
            return value
        known = {f for f in Reply.__dataclass_fields__}
        bad = set(value) - known
        if bad:
            raise ValueError(f"unknown reply field(s): {', '.join(sorted(bad))} (known: {', '.join(sorted(known))})")
        return Reply(**value)

    def tokens(self, prompt_chars: int) -> dict[str, int]:
        if self.usage:
            return {
                "input": int(self.usage.get("input", self.usage.get("prompt_tokens", 0))),
                "output": int(self.usage.get("output", self.usage.get("completion_tokens", 0))),
            }
        out = len(self.text or "") // 4 + sum(len(str(c.get("arguments", ""))) // 4 + 1 for c in self.tool_calls)
        return {"input": max(1, prompt_chars // 4), "output": max(1, out)}
