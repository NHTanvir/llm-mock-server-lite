"""llm-mock serve fixtures.json [--record --upstream URL]: the same mock for clients that are not Python."""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

from . import __version__
from .server import FixtureError, MockServer

EXIT_OK, EXIT_USAGE, EXIT_FIXTURES, EXIT_PORT = 0, 2, 3, 4


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="llm-mock", description="A local mock of the OpenAI and Anthropic APIs.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("fixtures", type=Path)
    s.add_argument("--port", type=int, default=0)
    s.add_argument(
        "--record", action="store_true", help="forward to --upstream and append the raw answers to the fixtures file"
    )
    s.add_argument("--upstream", help="the real API base URL, for --record")
    a = p.parse_args(argv)
    if a.record and not a.upstream:
        print("error: --record needs --upstream", file=sys.stderr)
        return EXIT_USAGE
    server = MockServer()
    try:
        if a.fixtures.exists():
            server.load(a.fixtures)
        elif not a.record:
            print(f"error: {a.fixtures} not found", file=sys.stderr)
            return EXIT_USAGE
    except FixtureError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FIXTURES
    if a.record:
        server.record_to, server.upstream = a.fixtures, a.upstream
    server.port = a.port
    try:
        server.start()
    except OSError:
        print(f"error: port {a.port} is in use", file=sys.stderr)
        return EXIT_PORT
    print(
        f"llm-mock on {server.url}  (OPENAI_BASE_URL={server.openai_base_url}, ANTHROPIC_BASE_URL={server.anthropic_base_url})"
        + ("  [recording]" if a.record else ""),
        flush=True,
    )
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    server.stop()
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
