"""A stdlib HTTP server in a thread: routes by path, matches fixtures on the raw request, replies on one of three wires."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import match, sse
from .reply import Reply
from .wires import anthropic_messages, embeddings, openai_chat, openai_responses

ROUTES = {
    "/chat/completions": "openai.chat",
    "/responses": "openai.responses",
    "/messages": "anthropic.messages",
    "/embeddings": "openai.embeddings",
}
SECRET_HEADERS = {"authorization", "x-api-key", "api-key", "proxy-authorization", "cookie"}


class FixtureError(ValueError):
    pass


@dataclass
class Fixture:
    match: dict[str, Any]
    reply: Reply
    times: int | None = None
    used: int = 0
    index: int = 0

    @staticmethod
    def of(d: dict[str, Any]) -> Fixture:
        if not isinstance(d, dict) or "reply" not in d:
            raise FixtureError("a fixture needs a `reply`")
        bad = set(d) - {"match", "reply", "times"}
        if bad:
            raise FixtureError(f"unknown fixture key(s): {', '.join(sorted(bad))}")
        return Fixture(d.get("match") or {}, Reply.of(d["reply"]), d.get("times"))

    @property
    def exhausted(self) -> bool:
        return self.times is not None and self.used >= self.times


class Pending:
    """`mock.on(last_user="hi")` waits for `.reply(...)`."""

    def __init__(self, server: MockServer, m: dict[str, Any]) -> None:
        self.server, self.m = server, m

    def reply(self, times: int | None = None, **kw: Any) -> Fixture:
        return self.server.add({"match": self.m, "reply": kw, "times": times})


@dataclass
class MockServer:
    fixtures: list[Fixture] = field(default_factory=list)
    models: list[str] = field(default_factory=lambda: ["mock-model"])
    requests: list[dict[str, Any]] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    record_to: Path | None = None
    upstream: str | None = None
    port: int = 0
    _httpd: ThreadingHTTPServer | None = None
    _thread: threading.Thread | None = None

    def on(
        self,
        wire: str | None = None,
        last_user: Any = None,
        fields: dict[str, Any] | None = None,
        turn: int | None = None,
        has_tool_result: bool | None = None,
    ) -> Pending:
        m: dict[str, Any] = {
            k: v
            for k, v in (
                ("wire", wire),
                ("last_user", last_user),
                ("fields", fields),
                ("turn", turn),
                ("has_tool_result", has_tool_result),
            )
            if v is not None
        }
        return Pending(self, m)

    def add(self, fixture: dict[str, Any] | Fixture) -> Fixture:
        f = fixture if isinstance(fixture, Fixture) else Fixture.of(fixture)
        f.index = len(self.fixtures)
        self.fixtures.append(f)
        return f

    def load(self, path: Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for d in data["fixtures"]:
                self.add(d)
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise FixtureError(f"{path}: not a valid fixture file ({error})") from error

    @property
    def url(self) -> str:
        assert self._httpd is not None, "the server is not started"
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    @property
    def openai_base_url(self) -> str:
        return f"{self.url}/v1"

    @property
    def anthropic_base_url(self) -> str:
        return self.url

    def unused(self) -> list[Fixture]:
        return [f for f in self.fixtures if f.used == 0]

    def assert_all_used(self) -> None:
        left = self.unused()
        if left:
            raise AssertionError(
                f"{len(left)} fixture(s) were never used: "
                + "; ".join(f"#{f.index} {json.dumps(f.match, default=str)[:80]}" for f in left)
            )

    def nearest_diff(self, wire: str, body: dict[str, Any]) -> str:
        best: tuple[int, Fixture] | None = None
        for f in self.fixtures:
            misses = len(match.explain_miss(f.match, wire, body))
            if best is None or misses < best[0]:
                best = (misses, f)
        if best is None:
            return "no fixtures are registered"
        why = match.explain_miss(best[1].match, wire, body) or ["it matched but was already used up (times)"]
        return f"nearest fixture #{best[1].index}: " + "; ".join(why)

    def start(self) -> MockServer:
        server = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _json(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                path = self.path.split("?")[0].removeprefix("/v1")
                if path == "/models":
                    server.requests.append(
                        {
                            "wire": "models",
                            "path": self.path,
                            "body": None,
                            "headers": _clean(self.headers),
                            "fixture_index": None,
                        }
                    )
                    return self._json(200, embeddings.models(server.models))
                self._json(404, {"error": {"message": f"no route {self.path}", "type": "mock_no_route"}})

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                path = self.path.split("?")[0].removeprefix("/v1")
                wire = ROUTES.get(path)
                if wire is None:
                    return self._json(404, {"error": {"message": f"no route {self.path}", "type": "mock_no_route"}})
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                except json.JSONDecodeError:
                    return self._json(
                        400, {"error": {"message": "the body is not JSON", "type": "invalid_request_error"}}
                    )
                if server.record_to and server.upstream:
                    return _record(self, server, wire, path, body)
                fx = next((f for f in server.fixtures if not f.exhausted and match.matches(f.match, wire, body)), None)
                server.requests.append(
                    {
                        "wire": wire,
                        "path": self.path,
                        "body": body,
                        "headers": _clean(self.headers),
                        "fixture_index": fx.index if fx else None,
                    }
                )
                if fx is None:
                    msg = f"no fixture matched this {wire} request: {server.nearest_diff(wire, body)}"
                    server.unmatched.append(msg)
                    return self._json(404, _err_body(wire, 404, msg, "mock_no_match"))
                fx.used += 1
                _send(self, wire, fx.reply, body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", self.port), H)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


def _clean(headers: Any) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in SECRET_HEADERS}


def _err_body(wire: str, status: int, message: str, typ: str = "api_error") -> dict[str, Any]:
    return (
        anthropic_messages.error_body(status, message, typ)
        if wire == "anthropic.messages"
        else openai_chat.error_body(status, message, typ)
    )


def _chunk(h: BaseHTTPRequestHandler, data: bytes) -> None:
    h.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
    h.wfile.flush()


def _send(h: BaseHTTPRequestHandler, wire: str, r: Reply, body: dict[str, Any]) -> Any:
    j = h._json  # type: ignore[attr-defined]
    if r.delay_ms:
        time.sleep(r.delay_ms / 1000)
    if r.raw is not None:
        return _send_raw(h, r.raw)
    if r.error:
        e = r.error
        extra = {"retry-after": str(e["retry_after"])} if "retry_after" in e else {}
        return j(
            int(e.get("status", 500)),
            _err_body(wire, int(e.get("status", 500)), e.get("message", "mock error"), e.get("type", "api_error")),
            extra,
        )
    if r.fault == "malformed_json":
        return j(200, b'{"id": "x", "choices": [')
    chars = len(json.dumps(body.get("messages") or body.get("input") or ""))
    if wire == "openai.embeddings":
        return j(200, embeddings.render(r, body))
    mod = {"openai.chat": openai_chat, "openai.responses": openai_responses, "anthropic.messages": anthropic_messages}[
        wire
    ]
    if not body.get("stream"):
        return j(200, mod.render(r, body, chars))
    h.send_response(200)
    h.send_header("Content-Type", "text/event-stream")
    h.send_header("Cache-Control", "no-cache")
    h.send_header("Transfer-Encoding", "chunked")
    h.send_header("Connection", "close")
    h.end_headers()
    h.close_connection = True
    frames = mod.stream(r, body, chars)
    after = r.after_events if r.fault == "disconnect" else None
    try:
        for f in sse.paced(frames, r.delay_ms, after):
            _chunk(h, f)
        if after is None:
            h.wfile.write(b"0\r\n\r\n")
            h.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        pass


def _send_raw(h: BaseHTTPRequestHandler, raw: dict[str, Any]) -> None:
    status = int(raw.get("status", 200))
    h.send_response(status)
    for k, v in (raw.get("headers") or {}).items():
        if k.lower() not in ("content-length", "transfer-encoding", "connection"):
            h.send_header(k, v)
    if "sse" in raw:
        h.send_header("Transfer-Encoding", "chunked")
        h.send_header("Connection", "close")
        h.end_headers()
        h.close_connection = True
        for f in raw["sse"]:
            _chunk(h, f.encode())
        h.wfile.write(b"0\r\n\r\n")
        h.wfile.flush()
        return
    data = str(raw.get("body", "")).encode()
    h.send_header("Content-Length", str(len(data)))
    h.end_headers()
    h.wfile.write(data)


def _record(h: BaseHTTPRequestHandler, server: MockServer, wire: str, path: str, body: dict[str, Any]) -> None:
    from .record import forward

    forward(h, server, wire, path, body)
