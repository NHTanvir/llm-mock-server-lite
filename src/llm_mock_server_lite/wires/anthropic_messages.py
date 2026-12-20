"""Anthropic Messages."""

from __future__ import annotations

import json
import uuid
from typing import Any

from ..reply import Reply
from ..sse import chunks, frame


def error_body(status: int, message: str, typ: str = "api_error") -> dict[str, Any]:
    return {
        "type": "error",
        "error": {
            "type": {
                400: "invalid_request_error",
                401: "authentication_error",
                403: "permission_error",
                404: "not_found_error",
                429: "rate_limit_error",
                529: "overloaded_error",
            }.get(status, typ),
            "message": message,
        },
    }


def _blocks(r: Reply) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if r.text or r.refusal:
        out.append({"type": "text", "text": r.text or r.refusal or ""})
    for c in r.tool_calls:
        out.append(
            {
                "type": "tool_use",
                "id": c.get("id") or f"toolu_{uuid.uuid4().hex[:20]}",
                "name": c["name"],
                "input": c.get("arguments", {}),
            }
        )
    return out


def _stop(r: Reply) -> str:
    return r.stop or ("tool_use" if r.tool_calls else "end_turn")


def render(r: Reply, body: dict[str, Any], prompt_chars: int) -> dict[str, Any]:
    t = r.tokens(prompt_chars)
    return {
        "id": f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "role": "assistant",
        "model": body.get("model", "mock"),
        "content": _blocks(r),
        "stop_reason": _stop(r),
        "stop_sequence": None,
        "usage": {"input_tokens": t["input"], "output_tokens": t["output"]},
    }


def stream(r: Reply, body: dict[str, Any], prompt_chars: int) -> list[bytes]:
    t = r.tokens(prompt_chars)
    mid = f"msg_{uuid.uuid4().hex[:20]}"
    out = [
        frame(
            {
                "type": "message_start",
                "message": {
                    "id": mid,
                    "type": "message",
                    "role": "assistant",
                    "model": body.get("model", "mock"),
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": t["input"], "output_tokens": 1},
                },
            },
            "message_start",
        )
    ]
    for i, b in enumerate(_blocks(r)):
        if b["type"] == "text":
            out.append(
                frame(
                    {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
                    "content_block_start",
                )
            )
            for piece in chunks(b["text"], r.chunk_size):
                out.append(
                    frame(
                        {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": piece}},
                        "content_block_delta",
                    )
                )
        else:
            out.append(
                frame(
                    {
                        "type": "content_block_start",
                        "index": i,
                        "content_block": {"type": "tool_use", "id": b["id"], "name": b["name"], "input": {}},
                    },
                    "content_block_start",
                )
            )
            for piece in chunks(json.dumps(b["input"]), r.chunk_size):
                out.append(
                    frame(
                        {
                            "type": "content_block_delta",
                            "index": i,
                            "delta": {"type": "input_json_delta", "partial_json": piece},
                        },
                        "content_block_delta",
                    )
                )
        out.append(frame({"type": "content_block_stop", "index": i}, "content_block_stop"))
    out.append(
        frame(
            {
                "type": "message_delta",
                "delta": {"stop_reason": _stop(r), "stop_sequence": None},
                "usage": {"output_tokens": t["output"]},
            },
            "message_delta",
        )
    )
    out.append(frame({"type": "message_stop"}, "message_stop"))
    return out
