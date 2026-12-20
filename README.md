# llm-mock-server-lite: mock the OpenAI and Anthropic APIs in pytest, with no Node and no network

```python
def test_weather_tool(llm_mock):  # pip install llm-mock-server-lite; the plugin loads itself
    llm_mock.on(last_user="weather", fields={"tools[*].function.name": "get_weather"}).reply(
        tool_calls=[{"name": "get_weather", "arguments": {"city": "Paris"}}]
    )
    llm_mock.on(has_tool_result=True).reply(text="It is sunny in Paris.")
    client = OpenAI()  # OPENAI_BASE_URL and a dummy key are set for this test only
    ...
    assert llm_mock.requests[0]["body"]["model"] == "gpt-4o"
```

- **Pure Python, pytest first.** `llm_mock` starts a stdlib server on a free port in a thread, patches `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL` and dummy keys with `monkeypatch`, and stops after the test. Sync and async SDK clients and xdist workers work unchanged (each process gets its own port).
- **Real API calls fail the test.** While a mock is active, a DNS lookup for `api.openai.com`, `api.anthropic.com` and other provider hosts (`llm_mock_block_hosts`) raises `RealAPICallBlocked` naming the host, and the test fails at teardown.
- **Match on the raw request.** Dotted paths with `[*]` over the exact JSON the SDK sent (`fields={"response_format.type": "json_schema"}`), `last_user` (substring, `{"regex": ...}` or a function), `turn`, `has_tool_result`, `times`; first match in order wins.
- **Three wires plus embeddings and models:** OpenAI Chat Completions, OpenAI Responses, Anthropic Messages; text, streaming, tool calls, errors (`error={"status": 429, "retry_after": 1}`), faults (`fault="disconnect", after_events=3`, `"malformed_json"`), `delay_ms`, and raw replay of recorded answers.
- **Closed world.** An unmatched request gets a 404 and fails the test at teardown with the nearest fixture's diff; `llm_mock.assert_all_used()` checks for fixtures nobody called.
- **Non-Python clients:** `llm-mock serve fixtures.json` (fixture file `{"fixtures": [{"match": {...}, "reply": {...}, "times": 1}]}`); `--record --upstream https://api.openai.com` appends the real raw answers (the request's auth is used for the call and never saved).

ini options: `llm_mock_block_hosts`, `llm_mock_strict = true|false`, `llm_mock_fixtures = tests/llm_fixtures/`. Binds `127.0.0.1` only. Exit codes of the CLI: 0 ok, 2 usage, 3 invalid fixture file, 4 port in use.

## Limits

- Three wires only: no Gemini, Bedrock, Ollama-native, WebSocket or realtime, multimedia, MCP, A2A or vector DBs.
- The streaming shapes follow the documented event sequences; check them against your installed SDK versions in your own tests (the conformance tests in this repo use whatever `openai` and `anthropic` versions the dev group resolves).
- Clients created at import time (before the fixture) are caught by the host guard, not redirected.

MIT licensed.
