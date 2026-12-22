import json

import httpx2
import pytest

from personal_llm_benchmark.anthropic_client import (
    DEFAULT_MAX_TOKENS,
    AnthropicClient,
    request_kwargs,
)
from personal_llm_benchmark.client import ClientError, RetryPolicy
from personal_llm_benchmark.judge import JUDGE_SCHEMA

MESSAGES = [
    {"role": "system", "content": "Score from 0 to 1."},
    {"role": "user", "content": "Made-up question about tea?"},
]
FAST = RetryPolicy(attempts=3, initial_delay_s=2, max_delay_s=60)


def message(text="Green tea is fine.", *, stop_reason="end_turn", thinking=None):
    content = []
    if thinking is not None:
        content.append({"type": "thinking", "thinking": thinking, "signature": "sig"})
    content.append({"type": "text", "text": text})
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }


def sse(message_body: dict) -> str:
    """``message_body`` as the server-sent events of a streamed Messages reply."""
    events = []

    def add(name: str, data: dict) -> None:
        events.append(f"event: {name}\ndata: {json.dumps(data)}\n\n")

    start = {**message_body, "content": [], "stop_reason": None}
    start["usage"] = {"input_tokens": message_body["usage"]["input_tokens"], "output_tokens": 0}
    add("message_start", {"type": "message_start", "message": start})
    for index, block in enumerate(message_body["content"]):
        if block["type"] == "thinking":
            add(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
            )
            delta = {"type": "thinking_delta", "thinking": block["thinking"]}
        else:
            add(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "text", "text": ""},
                },
            )
            delta = {"type": "text_delta", "text": block["text"]}
        add("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta})
        add("content_block_stop", {"type": "content_block_stop", "index": index})
    add(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": message_body["stop_reason"], "stop_sequence": None},
            "usage": {"output_tokens": message_body["usage"]["output_tokens"]},
        },
    )
    add("message_stop", {"type": "message_stop"})
    return "".join(events)


def stream_error(kind: str) -> str:
    """A stream that starts, then reports an error event (HTTP status stays 200)."""
    start = {**message(), "content": [], "stop_reason": None}
    return (
        f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': start})}"
        f"\n\nevent: error\ndata: {json.dumps(error(kind))}\n\n"
    )


class FakeMessagesApi:
    """Plays POST /v1/messages from a script of replies: (status, JSON body) for an
    error, (200, message dict) for a streamed message, or (200, str) for raw events."""

    def __init__(self, script):
        self.script = list(script)
        self.requests: list[dict] = []
        self.headers: list[httpx2.Headers] = []
        self.paths: list[str] = []

    def http_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self._respond))

    def _respond(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        self.headers.append(request.headers)
        self.paths.append(request.url.path)
        status, body = self.script.pop(0)
        if status != 200:
            return httpx2.Response(status, json=body)
        text = body if isinstance(body, str) else sse(body)
        return httpx2.Response(200, text=text, headers={"content-type": "text/event-stream"})


def make_client(api: FakeMessagesApi, sleeps: list[float]) -> AnthropicClient:
    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    return AnthropicClient(
        base_url="https://anthropic.test",
        api_key="test-key",
        concurrency=1,
        retry=FAST,
        timeout_s=5.0,
        http_client=api.http_client(),
        sleep=fake_sleep,
    )


def error(kind="overloaded_error"):
    return {"type": "error", "error": {"type": kind, "message": "scripted"}}


async def test_request_and_result_are_translated():
    api = FakeMessagesApi([(200, message("  Fine.  ", thinking="Weigh it."))])
    client = make_client(api, [])

    result = await client.chat(
        model="claude-test", messages=MESSAGES, params={"effort": "low", "max_tokens": 512}
    )
    await client.aclose()

    assert api.paths == ["/v1/messages"]
    sent = api.requests[0]
    assert sent["model"] == "claude-test"
    assert sent["system"] == "Score from 0 to 1."
    assert sent["messages"] == [MESSAGES[1]]
    assert sent["max_tokens"] == 512
    assert sent["output_config"] == {"effort": "low"}
    assert "temperature" not in sent
    headers = api.headers[0]
    assert "test-key" in headers.get("x-api-key", headers.get("authorization", ""))
    assert result.answer == "Fine."
    assert result.reasoning == "Weigh it."
    assert result.usage == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    assert result.served_model == "claude-test"
    assert result.finish_reason == "stop"


async def test_sampling_params_are_ignored():
    api = FakeMessagesApi([(200, message())])
    client = make_client(api, [])

    params = {"temperature": 0.2, "top_p": 0.9, "extra_body": {"top_k": 5}, "max_tokens": 64}
    await client.chat(model="claude-test", messages=MESSAGES, params=params)
    await client.aclose()

    sent = api.requests[0]
    assert not {"temperature", "top_p", "top_k"} & sent.keys()
    assert sent["max_tokens"] == 64


async def test_max_tokens_stop_is_reported_as_length():
    api = FakeMessagesApi([(200, message("cut", stop_reason="max_tokens"))])
    client = make_client(api, [])

    result = await client.chat(model="m", messages=MESSAGES, params={})
    await client.aclose()

    assert result.finish_reason == "length"
    assert api.requests[0]["max_tokens"] == DEFAULT_MAX_TOKENS


async def test_overloaded_and_rate_limited_replies_are_retried():
    api = FakeMessagesApi([(529, error()), (429, error("rate_limit_error")), (200, message())])
    sleeps: list[float] = []
    client = make_client(api, sleeps)

    result = await client.chat(model="m", messages=MESSAGES, params={})
    await client.aclose()

    assert result.answer == "Green tea is fine."
    assert len(api.requests) == 3
    assert len(sleeps) == 2


async def test_bad_request_is_not_retried_and_keeps_its_status():
    api = FakeMessagesApi([(400, error("invalid_request_error"))])
    client = make_client(api, [])

    with pytest.raises(ClientError) as raised:
        await client.chat(model="m", messages=MESSAGES, params={})
    await client.aclose()

    assert raised.value.status_code == 400
    assert len(api.requests) == 1


async def test_retries_run_out():
    api = FakeMessagesApi([(500, error("api_error"))] * 3)
    client = make_client(api, [])

    with pytest.raises(ClientError, match="gave up after 3 attempts"):
        await client.chat(model="m", messages=MESSAGES, params={})
    await client.aclose()


def test_response_format_becomes_output_config_format():
    params = {
        "effort": "high",
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "judge_verdict", "schema": JUDGE_SCHEMA, "strict": True},
        },
        "thinking": {"type": "adaptive", "display": "summarized"},
        "unknown_field": 1,
    }
    kwargs = request_kwargs("m", MESSAGES, params)

    assert kwargs["output_config"] == {
        "effort": "high",
        "format": {"type": "json_schema", "schema": JUDGE_SCHEMA},
    }
    assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert kwargs["extra_body"] == {"unknown_field": 1}
    assert "extra_headers" not in kwargs


def test_other_response_formats_are_refused():
    with pytest.raises(ClientError, match="not supported"):
        request_kwargs("m", MESSAGES, {"response_format": {"type": "json_object"}})


async def test_missing_credentials_fail_the_request_not_the_stage(monkeypatch):
    api = FakeMessagesApi([])
    client = make_client(api, [])

    def no_credentials(**kwargs):
        raise TypeError(
            '"Could not resolve authentication method. Expected one of api_key, '
            'auth_token, or credentials to be set."'
        )

    monkeypatch.setattr(client._client.messages, "stream", no_credentials)
    with pytest.raises(ClientError, match="no Anthropic credentials"):
        await client.chat(model="m", messages=MESSAGES, params={})
    await client.aclose()


async def test_other_type_errors_are_not_hidden(monkeypatch):
    client = make_client(FakeMessagesApi([]), [])

    def broken(**kwargs):
        raise TypeError("a bug")

    monkeypatch.setattr(client._client.messages, "stream", broken)
    with pytest.raises(TypeError, match="a bug"):
        await client.chat(model="m", messages=MESSAGES, params={})
    await client.aclose()


async def test_requests_are_streamed():
    api = FakeMessagesApi([(200, message())])
    client = make_client(api, [])

    await client.chat(model="m", messages=MESSAGES, params={})
    await client.aclose()

    assert api.requests[0]["stream"] is True


async def test_overloaded_event_inside_the_stream_is_retried():
    api = FakeMessagesApi([(200, stream_error("overloaded_error")), (200, message("Fine."))])
    sleeps: list[float] = []
    client = make_client(api, sleeps)

    result = await client.chat(model="m", messages=MESSAGES, params={})
    await client.aclose()

    assert result.answer == "Fine."
    assert len(api.requests) == 2
    assert len(sleeps) == 1


async def test_other_error_event_inside_the_stream_is_not_retried():
    api = FakeMessagesApi([(200, stream_error("invalid_request_error"))])
    client = make_client(api, [])

    with pytest.raises(ClientError, match="invalid_request_error in the stream, not retried"):
        await client.chat(model="m", messages=MESSAGES, params={})
    await client.aclose()

    assert len(api.requests) == 1


class _BrokenStream(httpx2.AsyncByteStream):
    """Sends the start of a reply, then the connection breaks."""

    async def __aiter__(self):
        start = {**message(), "content": [], "stop_reason": None}
        data = json.dumps({"type": "message_start", "message": start})
        yield f"event: message_start\ndata: {data}\n\n".encode()
        raise httpx2.ReadError("connection broke")


async def test_connection_breaking_inside_the_stream_is_retried():
    replies = iter(
        [
            httpx2.Response(
                200, stream=_BrokenStream(), headers={"content-type": "text/event-stream"}
            ),
            httpx2.Response(
                200, text=sse(message("Fine.")), headers={"content-type": "text/event-stream"}
            ),
        ]
    )
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    client = AnthropicClient(
        base_url="https://anthropic.test",
        api_key="test-key",
        concurrency=1,
        retry=FAST,
        timeout_s=5.0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(lambda r: next(replies))),
        sleep=fake_sleep,
    )
    result = await client.chat(model="m", messages=MESSAGES, params={})
    await client.aclose()

    assert result.answer == "Fine."
    assert len(sleeps) == 1


async def test_long_timeout_does_not_stretch_the_connect_timeout():
    seen: list[dict] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.extensions["timeout"])
        return httpx2.Response(404, json=error("not_found_error"))

    client = AnthropicClient(
        base_url="https://anthropic.test",
        api_key="test-key",
        concurrency=1,
        retry=FAST,
        timeout_s=4800,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    )

    with pytest.raises(ClientError):
        await client.chat(model="m", messages=MESSAGES, params={})
    await client.aclose()

    assert seen == [{"connect": 10.0, "read": 4800, "write": 4800, "pool": 4800}]
