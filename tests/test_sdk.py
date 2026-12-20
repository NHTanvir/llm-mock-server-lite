import socket

import anthropic
import openai
import pytest

from llm_mock_server_lite import RealAPICallBlocked

pytest_plugins = ["pytester"]


def test_openai_chat_text_and_stream(llm_mock):
    llm_mock.on(last_user="hello").reply(text="Hi there, friend.", times=2)
    c = openai.OpenAI()
    r = c.chat.completions.create(model="gpt-x", messages=[{"role": "user", "content": "hello"}])
    assert r.choices[0].message.content == "Hi there, friend."
    assert r.usage.total_tokens > 0
    s = c.chat.completions.create(model="gpt-x", messages=[{"role": "user", "content": "hello"}], stream=True)
    assert "".join(ch.choices[0].delta.content or "" for ch in s if ch.choices) == "Hi there, friend."


def test_openai_tool_call_then_result(llm_mock):
    llm_mock.on(fields={"tools[*].function.name": "get_weather"}, has_tool_result=False).reply(
        tool_calls=[{"name": "get_weather", "arguments": {"city": "Paris"}}]
    )
    llm_mock.on(has_tool_result=True).reply(text="Sunny in Paris.")
    c = openai.OpenAI()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    msgs = [{"role": "user", "content": "weather in Paris?"}]
    r = c.chat.completions.create(model="m", messages=msgs, tools=tools)
    call = r.choices[0].message.tool_calls[0]
    assert call.function.name == "get_weather" and r.choices[0].finish_reason == "tool_calls"
    msgs += [r.choices[0].message, {"role": "tool", "tool_call_id": call.id, "content": "sunny"}]
    assert (
        c.chat.completions.create(model="m", messages=msgs, tools=tools).choices[0].message.content == "Sunny in Paris."
    )


def test_openai_responses_text_and_stream(llm_mock):
    llm_mock.on(wire="openai.responses").reply(text="From responses.", times=2)
    c = openai.OpenAI()
    assert c.responses.create(model="m", input="hi").output_text == "From responses."
    with c.responses.stream(model="m", input="hi") as s:
        for _ in s:
            pass
        assert s.get_final_response().output_text == "From responses."


def test_anthropic_text_stream_and_tool(llm_mock):
    llm_mock.on(last_user="ping").reply(text="pong pong pong", times=2)
    llm_mock.on(last_user="use tool").reply(tool_calls=[{"name": "calc", "arguments": {"x": 2}}])
    c = anthropic.Anthropic()
    m = c.messages.create(model="claude-x", max_tokens=50, messages=[{"role": "user", "content": "ping"}])
    assert m.content[0].text == "pong pong pong"
    with c.messages.stream(model="claude-x", max_tokens=50, messages=[{"role": "user", "content": "ping"}]) as s:
        assert s.get_final_message().content[0].text == "pong pong pong"
    t = c.messages.create(
        model="claude-x",
        max_tokens=50,
        messages=[{"role": "user", "content": "use tool"}],
        tools=[{"name": "calc", "description": "d", "input_schema": {"type": "object"}}],
    )
    assert t.stop_reason == "tool_use" and t.content[0].input == {"x": 2}


def test_error_with_retry_after(llm_mock):
    llm_mock.on(last_user="busy").reply(error={"status": 429, "message": "slow down", "retry_after": 2})
    c = openai.OpenAI(max_retries=0)
    with pytest.raises(openai.RateLimitError) as e:
        c.chat.completions.create(model="m", messages=[{"role": "user", "content": "busy"}])
    assert e.value.response.headers["retry-after"] == "2"


def test_disconnect_midstream_raises(llm_mock):
    llm_mock.on(last_user="cut").reply(text="a long answer that will be cut off", fault="disconnect", after_events=3)
    c = openai.OpenAI(max_retries=0)
    with pytest.raises(openai.APIError):
        list(c.chat.completions.create(model="m", messages=[{"role": "user", "content": "cut"}], stream=True))


def test_unmatched_is_404_and_reported(llm_mock):
    llm_mock.on(last_user="known").reply(text="x")
    c = openai.OpenAI(max_retries=0)
    with pytest.raises(openai.NotFoundError):
        c.chat.completions.create(model="m", messages=[{"role": "user", "content": "something else"}])
    assert "nearest fixture #0" in llm_mock.unmatched[0]
    llm_mock.unmatched.clear()


def test_host_guard_blocks_real_provider(llm_mock):
    with pytest.raises(RealAPICallBlocked):
        socket.getaddrinfo("api.openai.com", 443)
    from llm_mock_server_lite import guard

    guard.attempts.clear()


def test_embeddings_and_models(llm_mock):
    llm_mock.on(wire="openai.embeddings").reply(text="")
    c = openai.OpenAI()
    e = c.embeddings.create(model="e", input="same text")
    e2 = c.embeddings.create(model="e", input="same text")
    assert e.data[0].embedding == e2.data[0].embedding and len(e.data[0].embedding) == 8
    assert [m.id for m in c.models.list()] == ["mock-model"]


def test_requests_recorded_without_auth_headers(llm_mock):
    llm_mock.on(last_user="r").reply(text="ok")
    openai.OpenAI().chat.completions.create(model="m", messages=[{"role": "user", "content": "r"}])
    assert llm_mock.requests[0]["body"]["model"] == "m"
    assert "authorization" not in {k.lower() for k in llm_mock.requests[0]["headers"]}
