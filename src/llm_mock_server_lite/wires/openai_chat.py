"""OpenAI Chat Completions."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from ..reply import Reply
from ..sse import chunks, frame


def _calls(r: Reply) -> list[dict[str, Any]]:
    return [
        {
            "id": c.get("id") or f"call_{uuid.uuid4().hex[:10]}",
            "type": "function",
            "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments", {}))},
        }
        for c in r.tool_calls
    ]


def error_body(status: int, message: str, typ: str = "api_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": typ, "code": str(status)}}


def render(r: Reply, body: dict[str, Any], prompt_chars: int) -> dict[str, Any]:
    t = r.tokens(prompt_chars)
    calls = _calls(r)
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": r.text if r.text is not None else (None if calls else ""),
        "refusal": r.refusal,
    }
    if calls:
        msg["tool_calls"] = calls
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "mock"),
        "choices": [{"index": 0, "message": msg, "finish_reason": r.stop or ("tool_calls" if calls else "stop")}],
        "usage": {
            "prompt_tokens": t["input"],
            "completion_tokens": t["output"],
            "total_tokens": t["input"] + t["output"],
        },
    }


def stream(r: Reply, body: dict[str, Any], prompt_chars: int) -> list[bytes]:
    cid, created, model = f"chatcmpl-{uuid.uuid4().hex[:16]}", int(time.time()), body.get("model", "mock")

    def ev(delta: dict[str, Any], finish: str | None = None) -> bytes:
        return frame(
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
        )

    out = [ev({"role": "assistant", "content": ""})]
    for piece in chunks(r.text, r.chunk_size) if r.text else []:
        out.append(ev({"content": piece}))
    calls = _calls(r)
    for i, c in enumerate(calls):
        args = c["function"]["arguments"]
        out.append(
            ev(
                {
                    "tool_calls": [
                        {
                            "index": i,
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["function"]["name"], "arguments": ""},
                        }
                    ]
                }
            )
        )
        for piece in chunks(args, r.chunk_size):
            out.append(ev({"tool_calls": [{"index": i, "function": {"arguments": piece}}]}))
    out.append(ev({}, r.stop or ("tool_calls" if calls else "stop")))
    if (body.get("stream_options") or {}).get("include_usage"):
        t = r.tokens(prompt_chars)
        out.append(
            frame(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": t["input"],
                        "completion_tokens": t["output"],
                        "total_tokens": t["input"] + t["output"],
                    },
                }
            )
        )
    out.append(frame("[DONE]"))
    return out
