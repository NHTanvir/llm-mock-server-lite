"""pytest fixtures: `llm_mock` per test, `llm_mock_session` per run."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from . import guard
from .server import MockServer


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini(
        "llm_mock_block_hosts",
        "provider hosts that fail the test if looked up while a mock is active",
        type="args",
        default=list(guard.DEFAULT_BLOCKED),
    )
    parser.addini("llm_mock_strict", "fail a test whose requests matched no fixture", default="true")
    parser.addini("llm_mock_fixtures", "folder of *.json fixture files loaded into every mock", default="")


def _make(config: pytest.Config) -> MockServer:
    server = MockServer()
    folder = config.getini("llm_mock_fixtures")
    if folder:
        for f in sorted((Path(config.rootpath) / folder).glob("*.json")):
            server.load(f)
    return server.start()


ENV = (("OPENAI_BASE_URL", "openai_base_url"), ("ANTHROPIC_BASE_URL", "anthropic_base_url"))


@pytest.fixture
def llm_mock(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[MockServer]:
    """A mock server for this test. Environment variables point the SDKs at it; real provider hosts are blocked while it runs."""
    server = _make(request.config)
    for var, attr in ENV:
        monkeypatch.setenv(var, getattr(server, attr))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    guard.activate(request.config.getini("llm_mock_block_hosts"))
    try:
        yield server
    finally:
        attempted = guard.deactivate()
        server.stop()
    if attempted:
        pytest.fail(f"a real API call was attempted to: {', '.join(attempted)}", pytrace=False)
    if server.unmatched and request.config.getini("llm_mock_strict").lower() == "true":
        pytest.fail("requests matched no fixture:\n  " + "\n  ".join(server.unmatched), pytrace=False)


@pytest.fixture(scope="session")
def llm_mock_session(request: pytest.FixtureRequest) -> Iterator[MockServer]:
    """One server for the whole run (no per-test environment patching or host guard)."""
    server = _make(request.config)
    saved = {v: os.environ.get(v) for v, _ in ENV}
    for var, attr in ENV:
        os.environ[var] = getattr(server, attr)
    try:
        yield server
    finally:
        for var, old in saved.items():
            if old is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = old
        server.stop()
