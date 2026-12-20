"""OpenAI Responses API."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from ..reply import Reply
from ..sse import chunks, frame


def error_body(status: int, message: str, typ: str = "api_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": typ, "code": str(status)}}


def _output(r: Reply) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if r.text:
        out.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": r.text, "annotations": []}],
            }
        )
    for c in r.tool_calls:
        out.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:12]}",
                "type": "function_call",
                "status": "completed",
                "call_id": c.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                "name": c["name"],
                "arguments": json.dumps(c.get("arguments", {})),
            }
        )
    return out


def _response(
    r: Reply, body: dict[str, Any], prompt_chars: int, rid: str, output: list[dict[str, Any]], status: str = "completed"
) -> dict[str, Any]:
    t = r.tokens(prompt_chars)
    return {
        "id": rid,
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "model": body.get("model", "mock"),
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": body.get("tools") or [],
        "usage": {
            "input_tokens": t["input"],
            "output_tokens": t["output"],
            "total_tokens": t["input"] + t["output"],
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def render(r: Reply, body: dict[str, Any], prompt_chars: int) -> dict[str, Any]:
    return _response(r, body, prompt_chars, f"resp_{uuid.uuid4().hex[:16]}", _output(r))


def stream(r: Reply, body: dict[str, Any], prompt_chars: int) -> list[bytes]:
    rid = f"resp_{uuid.uuid4().hex[:16]}"
    seq = iter(range(1000))
    out = [
        frame(
            {
                "type": "response.created",
                "sequence_number": next(seq),
                "response": _response(r, body, prompt_chars, rid, [], "in_progress"),
            },
            "response.created",
        )
    ]
    final = _output(r)
    for idx, item in enumerate(final):
        started: dict[str, Any] = {
            **item,
            "status": "in_progress",
            **({"content": []} if item["type"] == "message" else {"arguments": ""}),
        }
        out.append(
            frame(
                {
                    "type": "response.output_item.added",
                    "sequence_number": next(seq),
                    "output_index": idx,
                    "item": started,
                },
                "response.output_item.added",
            )
        )
        if item["type"] == "message":
            text = item["content"][0]["text"]
            part0 = {"type": "output_text", "text": "", "annotations": []}
            out.append(
                frame(
                    {
                        "type": "response.content_part.added",
                        "sequence_number": next(seq),
                        "item_id": item["id"],
                        "output_index": idx,
                        "content_index": 0,
                        "part": part0,
                    },
                    "response.content_part.added",
                )
            )
            for piece in chunks(text, r.chunk_size):
                out.append(
                    frame(
                        {
                            "type": "response.output_text.delta",
                            "sequence_number": next(seq),
                            "item_id": item["id"],
                            "output_index": idx,
                            "content_index": 0,
                            "delta": piece,
                        },
                        "response.output_text.delta",
                    )
                )
            out.append(
                frame(
                    {
                        "type": "response.output_text.done",
                        "sequence_number": next(seq),
                        "item_id": item["id"],
                        "output_index": idx,
                        "content_index": 0,
                        "text": text,
                    },
                    "response.output_text.done",
                )
            )
            out.append(
                frame(
                    {
                        "type": "response.content_part.done",
                        "sequence_number": next(seq),
                        "item_id": item["id"],
                        "output_index": idx,
                        "content_index": 0,
                        "part": item["content"][0],
                    },
                    "response.content_part.done",
                )
            )
        else:
            for piece in chunks(item["arguments"], r.chunk_size):
                out.append(
                    frame(
                        {
                            "type": "response.function_call_arguments.delta",
                            "sequence_number": next(seq),
                            "item_id": item["id"],
                            "output_index": idx,
                            "delta": piece,
                        },
                        "response.function_call_arguments.delta",
                    )
                )
            out.append(
                frame(
                    {
                        "type": "response.function_call_arguments.done",
                        "sequence_number": next(seq),
                        "item_id": item["id"],
                        "output_index": idx,
                        "arguments": item["arguments"],
                    },
                    "response.function_call_arguments.done",
                )
            )
        out.append(
            frame(
                {"type": "response.output_item.done", "sequence_number": next(seq), "output_index": idx, "item": item},
                "response.output_item.done",
            )
        )
    out.append(
        frame(
            {
                "type": "response.completed",
                "sequence_number": next(seq),
                "response": _response(r, body, prompt_chars, rid, final),
            },
            "response.completed",
        )
    )
    return out
