"""Fixture matching on the raw request: dotted paths with [*], the last user message, turn count and tool results."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

_TOKEN = re.compile(r"([^.\[\]]+)|\[(\*|\d+)\]")


def get_path(body: Any, path: str) -> list[Any]:
    """All values at a dotted path. `tools[*].function.name` fans out over the list; a missing key gives no values."""
    cur = [body]
    for key, idx in _TOKEN.findall(path):
        nxt: list[Any] = []
        for v in cur:
            if key:
                if isinstance(v, dict) and key in v:
                    nxt.append(v[key])
            elif isinstance(v, list):
                nxt.extend(v if idx == "*" else ([v[int(idx)]] if int(idx) < len(v) else []))
        cur = nxt
    return cur


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text")
        )
    return ""


def last_user(wire: str, body: dict[str, Any]) -> str:
    items = body.get("input") if wire == "openai.responses" else body.get("messages")
    if isinstance(items, str):
        return items
    for m in reversed(items or []):
        if isinstance(m, dict) and m.get("role") == "user":
            return _text_of(m.get("content"))
    return ""


def turn(wire: str, body: dict[str, Any]) -> int:
    items = body.get("input") if wire == "openai.responses" else body.get("messages")
    if not isinstance(items, list):
        return 0
    return sum(
        1
        for m in items
        if isinstance(m, dict)
        and (
            m.get("role") == "assistant"
            or m.get("type") in ("function_call", "message")
            and m.get("role") == "assistant"
        )
    )


def has_tool_result(wire: str, body: dict[str, Any]) -> bool:
    items = body.get("input") if wire == "openai.responses" else body.get("messages")
    if not isinstance(items, list):
        return False
    for m in items:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "tool" or m.get("type") == "function_call_output":
            return True
        if isinstance(m.get("content"), list) and any(
            isinstance(p, dict) and p.get("type") == "tool_result" for p in m["content"]
        ):
            return True
    return False


Predicate = Callable[[Any], bool]


def _value_matches(want: Any, got: list[Any]) -> bool:
    if callable(want):
        return any(want(g) for g in got)
    if isinstance(want, dict) and set(want) <= {"regex", "contains"}:
        return any(
            isinstance(g, str)
            and (
                ("regex" not in want or re.search(want["regex"], g))
                and ("contains" not in want or want["contains"] in g)
            )
            for g in got
        )
    return any(g == want for g in got)


def matches(m: dict[str, Any], wire: str, body: dict[str, Any]) -> bool:
    if "wire" in m and m["wire"] != wire:
        return False
    if "last_user" in m:
        want, text = m["last_user"], last_user(wire, body)
        if isinstance(want, dict):
            if "regex" in want and not re.search(want["regex"], text):
                return False
            if "contains" in want and want["contains"].lower() not in text.lower():
                return False
        elif callable(want):
            if not want(text):
                return False
        elif str(want).lower() not in text.lower():
            return False
    if "turn" in m and turn(wire, body) != m["turn"]:
        return False
    if "has_tool_result" in m and has_tool_result(wire, body) != m["has_tool_result"]:
        return False
    return all(_value_matches(w, get_path(body, p)) for p, w in (m.get("fields") or {}).items())


def explain_miss(m: dict[str, Any], wire: str, body: dict[str, Any]) -> list[str]:
    """Which parts of a fixture's match did not hold, for the failure message."""
    out = []
    if "wire" in m and m["wire"] != wire:
        out.append(f"wire: wanted {m['wire']}, got {wire}")
    if "last_user" in m and not matches({"last_user": m["last_user"]}, wire, body):
        out.append(f"last_user: wanted {m['last_user']!r}, got {last_user(wire, body)[:80]!r}")
    if "turn" in m and turn(wire, body) != m["turn"]:
        out.append(f"turn: wanted {m['turn']}, got {turn(wire, body)}")
    if "has_tool_result" in m and has_tool_result(wire, body) != m["has_tool_result"]:
        out.append(f"has_tool_result: wanted {m['has_tool_result']}")
    for p, w in (m.get("fields") or {}).items():
        if not _value_matches(w, get_path(body, p)):
            out.append(f"field {p}: wanted {w!r}, got {get_path(body, p)[:3]!r}")
    return out
