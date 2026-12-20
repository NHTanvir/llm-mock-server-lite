"""Embeddings and the models list."""

from __future__ import annotations

import hashlib
from typing import Any

from ..reply import Reply


def vector(text: str, dim: int = 8) -> list[float]:
    """Deterministic: the same text always gives the same unit-ish vector."""
    h = hashlib.sha256(text.encode()).digest()
    return [round((h[i] - 127.5) / 127.5, 6) for i in range(dim)]


def render(r: Reply | None, body: dict[str, Any]) -> dict[str, Any]:
    inp = body.get("input", "")
    texts = (
        inp
        if isinstance(inp, list) and inp and isinstance(inp[0], str)
        else [inp if isinstance(inp, str) else str(inp)]
    )
    data = [
        {"object": "embedding", "index": i, "embedding": (r.embedding if r and r.embedding else vector(t))}
        for i, t in enumerate(texts)
    ]
    n = sum(max(1, len(t) // 4) for t in texts)
    return {
        "object": "list",
        "data": data,
        "model": body.get("model", "mock-embedding"),
        "usage": {"prompt_tokens": n, "total_tokens": n},
    }


def models(ids: list[str]) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": i, "object": "model", "created": 0, "owned_by": "llm-mock-server-lite"} for i in ids],
    }
