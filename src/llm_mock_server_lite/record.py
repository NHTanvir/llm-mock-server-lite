"""Record mode: forward one request to the real API, save the raw answer as a fixture. Request auth is used for the call and never saved."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler
from typing import TYPE_CHECKING, Any

from . import match

if TYPE_CHECKING:
    from .server import MockServer

SKIP_RESPONSE = {
    "content-length",
    "transfer-encoding",
    "connection",
    "set-cookie",
    "authorization",
    "x-api-key",
    "api-key",
}


def forward(h: BaseHTTPRequestHandler, server: MockServer, wire: str, path: str, body: dict[str, Any]) -> None:
    assert server.upstream and server.record_to
    base = server.upstream.rstrip("/")
    url = f"{base}{path}" if base.endswith("/v1") else f"{base}/v1{path}"
    headers = {
        k: v
        for k, v in h.headers.items()
        if k.lower()
        in ("authorization", "x-api-key", "api-key", "anthropic-version", "content-type", "openai-organization")
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=300)  # noqa: S310
        status = resp.status
    except urllib.error.HTTPError as e:
        resp, status = e, e.code
    ctype = resp.headers.get("Content-Type", "application/json")
    raw: dict[str, Any] = {
        "status": status,
        "headers": {k: v for k, v in resp.headers.items() if k.lower() not in SKIP_RESPONSE},
    }
    h.send_response(status)
    h.send_header("Content-Type", ctype)
    if "event-stream" in ctype:
        h.send_header("Connection", "close")
        h.end_headers()
        h.close_connection = True
        frames: list[str] = []
        buf = b""
        for line in iter(resp.readline, b""):
            buf += line
            h.wfile.write(line)
            h.wfile.flush()
            if line in (b"\n", b"\r\n"):
                frames.append(buf.decode("utf-8", "replace"))
                buf = b""
        if buf:
            frames.append(buf.decode("utf-8", "replace"))
        raw["sse"] = frames
    else:
        data = resp.read()
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)
        raw["body"] = data.decode("utf-8", "replace")
    fixture: dict[str, Any] = {
        "match": {"wire": wire, "last_user": match.last_user(wire, body)[:200], "fields": {"model": body.get("model")}},
        "reply": {"raw": raw},
        "times": 1,
    }
    existing = (
        json.loads(server.record_to.read_text(encoding="utf-8")) if server.record_to.exists() else {"fixtures": []}
    )
    existing["fixtures"].append(fixture)
    server.record_to.write_text(json.dumps(existing, indent=2), encoding="utf-8")
