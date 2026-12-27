import asyncio
import json
from dataclasses import replace

import httpx2
import pytest
from helpers import BASE_URL, FakeEndpoint, chat_completion, error_body, llama_models, sse

from personal_llm_benchmark.client import FINISH_LOOP, ChatClient, ClientError, RetryPolicy
from personal_llm_benchmark.loops import CHECK_EVERY_CHARS, MIN_LOOP_CHARS

MESSAGES = [{"role": "user", "content": "Made-up question about tea?"}]
PARAMS = {"temperature": 0.0, "max_tokens": 64}
FAST = RetryPolicy(attempts=3, initial_delay_s=2, max_delay_s=60)


def make_client(
    endpoint: FakeEndpoint,
    sleeps: list[float],
    *,
    retry: RetryPolicy = FAST,
    concurrency: int = 1,
    timeout_s: float = 5.0,
) -> ChatClient:
    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    return ChatClient(
        base_url=BASE_URL,
        api_key="test-key",
        concurrency=concurrency,
        retry=retry,
        timeout_s=timeout_s,
        http_client=endpoint.http_client(),
        sleep=fake_sleep,
    )


async def test_success_returns_answer_usage_and_served_model():
    endpoint = FakeEndpoint(
        script=[(200, chat_completion("  Green tea is fine.  ", model="served-x"))]
    )
    sleeps: list[float] = []
    client = make_client(endpoint, sleeps)

    result = await client.chat(model="fake-model", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert result.answer == "Green tea is fine."
    assert result.reasoning is None
    assert result.usage == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    assert result.served_model == "served-x"
    assert result.finish_reason == "stop"
    assert result.latency_s >= 0
    assert sleeps == []
    sent = endpoint.requests[0]
    assert sent["model"] == "fake-model"
    assert sent["messages"] == MESSAGES
    assert sent["temperature"] == 0.0
    assert sent["max_tokens"] == 64


async def test_reasoning_content_field_is_used_as_reasoning():
    endpoint = FakeEndpoint(
        script=[(200, chat_completion("Final answer.", reasoning_content="Step one."))]
    )
    client = make_client(endpoint, [])

    result = await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert result.answer == "Final answer."
    assert result.reasoning == "Step one."


async def test_think_tags_are_split_out_of_the_answer():
    content = "<think>\nWeigh the options.\n</think>\n\nThe answer is 4."
    endpoint = FakeEndpoint(script=[(200, chat_completion(content))])
    client = make_client(endpoint, [])

    result = await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert result.answer == "The answer is 4."
    assert result.reasoning == "Weigh the options."


async def test_retry_on_429_then_success():
    endpoint = FakeEndpoint(
        script=[(429, error_body("slow down")), (200, chat_completion("Done."))]
    )
    sleeps: list[float] = []
    client = make_client(endpoint, sleeps)

    result = await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert result.answer == "Done."
    assert len(endpoint.requests) == 2
    assert len(sleeps) == 1
    assert 1.0 <= sleeps[0] <= 2.0  # initial 2 s, jittered to [0.5, 1.0]


async def test_retry_on_500_then_success():
    endpoint = FakeEndpoint(script=[(500, error_body()), (200, chat_completion("Recovered."))])
    client = make_client(endpoint, [])

    result = await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert result.answer == "Recovered."
    assert len(endpoint.requests) == 2


async def test_no_retry_on_400():
    endpoint = FakeEndpoint(script=[(400, error_body("bad field")), (200, chat_completion("x"))])
    sleeps: list[float] = []
    client = make_client(endpoint, sleeps)

    with pytest.raises(ClientError) as excinfo:
        await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert len(endpoint.requests) == 1
    assert sleeps == []
    assert "400" in str(excinfo.value)
    assert "Made-up question" not in str(excinfo.value)


async def test_retry_exhaustion_raises_client_error_without_text():
    endpoint = FakeEndpoint(script=[(500, error_body())] * 3)
    sleeps: list[float] = []
    client = make_client(endpoint, sleeps)

    with pytest.raises(ClientError) as excinfo:
        await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert len(endpoint.requests) == 3  # the policy's attempts, first try included
    assert len(sleeps) == 2  # no sleep after the last failure
    assert "Made-up question" not in str(excinfo.value)
    # Backoff doubles: first delay in [1, 2], second in [2, 4].
    assert 1.0 <= sleeps[0] <= 2.0
    assert 2.0 <= sleeps[1] <= 4.0


async def test_backoff_is_capped_at_max_delay():
    endpoint = FakeEndpoint(script=[(503, error_body())] * 5)
    sleeps: list[float] = []
    retry = RetryPolicy(attempts=5, initial_delay_s=2, max_delay_s=3)
    client = make_client(endpoint, sleeps, retry=retry)

    with pytest.raises(ClientError):
        await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert len(sleeps) == 4
    assert all(delay <= 3.0 for delay in sleeps)
    assert all(delay >= 1.5 for delay in sleeps[2:])  # 8 s and 16 s both capped to 3 s


async def test_timeout_is_retried():
    endpoint = FakeEndpoint(
        script=[httpx2.ReadTimeout("slow upstream"), (200, chat_completion("On time."))]
    )
    client = make_client(endpoint, [])

    result = await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert result.answer == "On time."
    assert len(endpoint.requests) == 2


async def test_connection_error_is_retried():
    endpoint = FakeEndpoint(
        script=[httpx2.ConnectError("refused"), (200, chat_completion("Back."))]
    )
    client = make_client(endpoint, [])

    result = await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert result.answer == "Back."
    assert len(endpoint.requests) == 2


@pytest.mark.parametrize("concurrency", [1, 2])
async def test_semaphore_limits_requests_in_flight(concurrency: int):
    endpoint = FakeEndpoint(script=[(200, chat_completion("ok"))] * 4, delay_s=0.01)
    client = make_client(endpoint, [], concurrency=concurrency)

    results = await asyncio.gather(
        *(client.chat(model="m", messages=MESSAGES, params=PARAMS) for _ in range(4))
    )
    await client.aclose()

    assert [r.answer for r in results] == ["ok"] * 4
    assert len(endpoint.requests) == 4
    assert endpoint.max_in_flight == concurrency


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"message": "context too long", "type": "fake_error"}},
        {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": []},
    ],
)
async def test_malformed_200_reply_raises_client_error_not_crash(body):
    endpoint = FakeEndpoint(script=[(200, body)])
    client = make_client(endpoint, [])

    with pytest.raises(ClientError, match="malformed") as excinfo:
        await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert excinfo.value.status_code is None
    assert "tea" not in str(excinfo.value)
    assert len(endpoint.requests) == 1


async def test_params_unknown_to_the_sdk_reach_the_request_body():
    endpoint = FakeEndpoint(script=[(200, chat_completion("Fine."))])
    client = make_client(endpoint, [])
    params = {
        "temperature": 0.5,
        "top_k": 40,
        "min_p": 0.05,
        "repeat_penalty": 1.1,
        "cache_prompt": True,
        "extra_body": {"mirostat": 2},
    }

    result = await client.chat(model="m", messages=MESSAGES, params=params)
    await client.aclose()

    assert result.answer == "Fine."
    sent = endpoint.requests[0]
    assert sent["temperature"] == 0.5
    assert sent["top_k"] == 40
    assert sent["min_p"] == 0.05
    assert sent["repeat_penalty"] == 1.1
    assert sent["cache_prompt"] is True
    assert sent["mirostat"] == 2
    assert "extra_body" not in sent


async def test_served_model_reads_llama_cpp_listing():
    endpoint = FakeEndpoint(models=(200, llama_models("/srv/m/qwen-27b-Q5_K_M.gguf")))
    client = make_client(endpoint, [])

    served = await client.served_model("local-model")

    assert (served.name, served.quantization) == ("qwen-27b", "Q5_K_M")
    assert endpoint.model_listings == 1
    await client.aclose()


@pytest.mark.parametrize(
    "models",
    [
        (404, error_body()),
        (200, {"object": "list", "data": [{"id": "gpt-x", "object": "model"}]}),
        httpx2.ConnectError("refused"),
        (200, [1, 2]),
        (200, {"models": []}),
        (200, {"data": "not a list"}),
        (200, {"data": ["not an entry"]}),
    ],
)
async def test_served_model_fails_once_without_llama_cpp_model(models):
    endpoint = FakeEndpoint(models=models)
    sleeps: list[float] = []
    client = make_client(endpoint, sleeps)

    with pytest.raises(ClientError):
        await client.served_model("gpt-x")

    assert endpoint.model_listings == 1
    assert sleeps == []
    await client.aclose()


async def test_served_model_rejects_a_reply_that_is_not_json():
    def html(_request):
        return httpx2.Response(200, text="<html>hi</html>", headers={"content-type": "text/html"})

    client = ChatClient(
        base_url=BASE_URL,
        api_key=None,
        concurrency=1,
        retry=FAST,
        timeout_s=5,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(html)),
    )

    with pytest.raises(ClientError, match="not JSON"):
        await client.served_model("m")
    await client.aclose()


async def test_long_timeout_does_not_stretch_the_connect_timeout():
    seen: list[dict] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.extensions["timeout"])
        return httpx2.Response(200, json=chat_completion("Fine."))

    client = ChatClient(
        base_url=BASE_URL,
        api_key=None,
        concurrency=1,
        retry=FAST,
        timeout_s=4800,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    )

    await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    await client.aclose()

    assert seen == [{"connect": 10.0, "read": 4800, "write": 4800, "pool": 4800}]


async def test_streamed_reply_gives_the_same_result_as_a_plain_one():
    reply = chat_completion(" Final answer. ", reasoning_content="Step one, then step two.")
    endpoint = FakeEndpoint(script=[(200, reply), (200, reply)])
    client = make_client(endpoint, [])

    plain = await client.chat(model="m", messages=MESSAGES, params=PARAMS)
    streamed = await client.chat(model="m", messages=MESSAGES, params=PARAMS, stop_loops=True)
    await client.aclose()

    assert replace(streamed, latency_s=0) == replace(plain, latency_s=0)
    assert "stream" not in endpoint.requests[0]
    assert endpoint.requests[1]["stream"] is True
    assert endpoint.requests[1]["stream_options"] == {"include_usage": True}


async def test_stream_errors_and_think_tags_are_handled_like_plain_ones():
    endpoint = FakeEndpoint(
        script=[
            (503, error_body()),
            (200, chat_completion("<think>Hm.</think>Four.")),
            (400, error_body()),
            (200, error_body()),
        ]
    )
    client = make_client(endpoint, [])

    result = await client.chat(model="m", messages=MESSAGES, params=PARAMS, stop_loops=True)
    assert (result.answer, result.reasoning) == ("Four.", "Hm.")
    with pytest.raises(ClientError, match="HTTP 400"):
        await client.chat(model="m", messages=MESSAGES, params=PARAMS, stop_loops=True)
    with pytest.raises(ClientError, match="malformed"):
        await client.chat(model="m", messages=MESSAGES, params=PARAMS, stop_loops=True)
    await client.aclose()


async def test_stream_that_ends_early_is_retried():
    whole = sse(chat_completion("Whole answer."))
    replies = iter([whole[: len(whole) // 2].rsplit("data:", 1)[0], whole])

    def reply(_request):
        return httpx2.Response(
            200, text=next(replies), headers={"content-type": "text/event-stream"}
        )

    client = ChatClient(
        base_url=BASE_URL,
        api_key=None,
        concurrency=1,
        retry=RetryPolicy(attempts=2, initial_delay_s=0, max_delay_s=0),
        timeout_s=5,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    )
    result = await client.chat(model="m", messages=MESSAGES, params=PARAMS, stop_loops=True)
    await client.aclose()

    assert result.answer == "Whole answer."


class ScriptedStream(httpx2.AsyncByteStream):
    """An SSE body that can fail (or wait forever) after ``events``, and on closing.
    An event that is a string is sent as is, not as JSON."""

    def __init__(
        self,
        events: list,
        *,
        error: Exception | None = None,
        close_error: Exception | None = None,
        hang: bool = False,
    ) -> None:
        self.events = events
        self.error = error
        self.close_error = close_error
        self.hang = hang
        self.waiting = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        for event in self.events:
            data = event if isinstance(event, str) else json.dumps(event)
            yield f"data: {data}\n\n".encode()
        if self.hang:
            self.waiting.set()
            await asyncio.Event().wait()
        if self.error:
            raise self.error
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        self.closed = True
        if self.close_error:
            raise self.close_error


def stream_client(*streams: ScriptedStream) -> ChatClient:
    """A client with one try per stream, each answered with the next of ``streams``."""
    replies = iter(streams)

    def reply(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, stream=next(replies), headers={"content-type": "text/event-stream"}
        )

    return ChatClient(
        base_url=BASE_URL,
        api_key=None,
        concurrency=1,
        retry=RetryPolicy(attempts=len(streams), initial_delay_s=0, max_delay_s=0),
        timeout_s=5,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    )


def stream_chunk(choices, **fields) -> dict:
    base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    return {**base, "choices": choices, **fields}


def piece(text, finish_reason: str | None = None, **fields) -> dict:
    """A chunk with one choice; ``fields`` are added to the choice."""
    return stream_chunk([{"delta": {"content": text}, "finish_reason": finish_reason, **fields}])


async def stream_chat(client: ChatClient):
    try:
        return await client.chat(model="m", messages=MESSAGES, params=PARAMS, stop_loops=True)
    finally:
        await client.aclose()


SECRET = "Made-up question about tea?"
LOOPING_TEXT = "loop " * MIN_LOOP_CHARS  # five times the least that counts


@pytest.mark.parametrize(
    "error",
    [
        {"code": 500, "message": SECRET},
        {"code": 429, "message": SECRET},
        {"code": "overloaded", "message": SECRET},
        {"message": SECRET},
        SECRET,
    ],
)
async def test_transient_error_event_in_a_stream_is_retried(error):
    failed = [piece("Half an"), {"error": error}]
    result = await stream_chat(
        stream_client(ScriptedStream(failed), ScriptedStream([piece("Whole.", "stop")]))
    )
    assert result.answer == "Whole."

    with pytest.raises(ClientError, match="gave up") as excinfo:
        await stream_chat(stream_client(ScriptedStream(failed)))
    assert "tea" not in str(excinfo.value)


async def test_other_error_event_in_a_stream_is_not_retried():
    failed = ScriptedStream([{"error": {"code": 400, "message": SECRET}}])
    unused = ScriptedStream([piece("Unused.", "stop")])

    with pytest.raises(ClientError, match="error 400") as excinfo:
        await stream_chat(stream_client(failed, unused))

    assert excinfo.value.status_code == 400
    assert "tea" not in str(excinfo.value)
    assert failed.closed


@pytest.mark.parametrize(
    "event",
    [
        piece(["a", "list"], "stop"),
        stream_chunk([{"index": 0, "delta": {"reasoning_content": 5}, "finish_reason": "stop"}]),
        stream_chunk({"index": 0}),
        stream_chunk([None]),
        stream_chunk(5),
    ],
)
async def test_malformed_stream_raises_client_error_not_crash(event):
    stream = ScriptedStream([event])
    with pytest.raises(ClientError, match="malformed"):
        await stream_chat(stream_client(stream))
    assert stream.closed


@pytest.mark.parametrize("close_error", [httpx2.ReadError("reset"), OSError("reset")])
@pytest.mark.parametrize("looping", [False, True])
async def test_error_on_closing_a_stream_keeps_the_reply(close_error, looping):
    event = piece(LOOPING_TEXT) if looping else piece("Whole.", "stop")
    stream = ScriptedStream([event], close_error=close_error)

    result = await stream_chat(stream_client(stream))

    assert stream.closed
    assert result.finish_reason == (FINISH_LOOP if looping else "stop")
    assert result.answer == (LOOPING_TEXT.strip() if looping else "Whole.")


async def test_finished_reply_is_never_reported_as_a_loop():
    same_chunk = ScriptedStream([piece(LOOPING_TEXT, "length")])
    later_chunk = ScriptedStream([piece("", "stop"), piece(LOOPING_TEXT)])

    assert (await stream_chat(stream_client(same_chunk))).finish_reason == "length"
    assert (await stream_chat(stream_client(later_chunk))).finish_reason == "stop"


@pytest.mark.parametrize("close_error", [None, httpx2.ReadError("reset"), OSError("reset")])
@pytest.mark.parametrize("finish_reason", [None, "stop"])
async def test_cancelling_a_stream_closes_it(close_error, finish_reason):
    stream = ScriptedStream([piece("Half", finish_reason)], hang=True, close_error=close_error)
    task = asyncio.create_task(stream_chat(stream_client(stream)))
    async with asyncio.timeout(5):
        await stream.waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert stream.closed


async def test_only_the_first_choice_of_a_stream_is_used():
    events = [
        piece("Tea", index=0),
        piece("Coffee", "length", index=1),
        stream_chunk(
            [
                {"index": 1, "delta": {"content": " too"}, "finish_reason": None},
                {"index": 0, "delta": {"content": " is"}, "finish_reason": None},
            ]
        ),
        piece(" fine.", "stop"),  # no index
    ]
    result = await stream_chat(stream_client(ScriptedStream(events)))
    assert (result.answer, result.finish_reason) == ("Tea is fine.", "stop")


@pytest.mark.parametrize("error", [httpx2.ReadError("reset"), httpx2.ReadTimeout("slow")])
async def test_stream_that_breaks_is_retried_only_if_unfinished(error):
    finished = ScriptedStream([piece("Whole.", "stop")], error=error)
    result = await stream_chat(stream_client(finished))
    assert (result.answer, result.finish_reason, result.usage) == ("Whole.", "stop", {})

    unfinished = ScriptedStream([piece("Half")], error=error)
    result = await stream_chat(
        stream_client(unfinished, ScriptedStream([piece("Second.", "stop")]))
    )
    assert result.answer == "Second."


@pytest.mark.parametrize(
    "event",
    [
        {"error": {"code": 500, "message": SECRET}},
        {"error": {"code": 400, "message": SECRET}},
        "{not json",
        "null",
        piece(["a", "list"]),
    ],
)
@pytest.mark.parametrize("last_delta", [{"content": " answer."}, {}, None])
async def test_bad_event_after_the_finish_reason_keeps_the_reply(event, last_delta):
    text = "Whole" if last_delta else "Whole answer."
    end = stream_chunk([{"index": 0, "delta": last_delta, "finish_reason": "stop"}])
    stream = ScriptedStream([piece(text), end, event])

    result = await stream_chat(stream_client(stream))

    assert (result.answer, result.finish_reason) == ("Whole answer.", "stop")
    assert stream.closed


@pytest.mark.parametrize("event", ["{not json", "null"])
async def test_bad_event_before_the_finish_reason_is_malformed(event):
    stream = ScriptedStream([piece("Half"), event, piece("Whole.", "stop")])
    with pytest.raises(ClientError, match="malformed"):
        await stream_chat(stream_client(stream))


async def test_null_delta_in_a_stream_counts_as_empty():
    end = stream_chunk([{"index": 0, "delta": None, "finish_reason": "stop"}])
    result = await stream_chat(stream_client(ScriptedStream([piece("Fine."), end])))
    assert (result.answer, result.finish_reason) == ("Fine.", "stop")


async def test_looping_stream_is_disconnected_from_a_real_server():
    """Over a real socket: the endless reply must end by the client hanging up, as that
    is what makes llama-server stop generating."""
    hung_up = asyncio.Event()

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n")
        event = sse(chat_completion("loop "), piece_chars=5).split("\n\n")[1] + "\n\n"
        try:
            while True:
                writer.write(event.encode())
                await writer.drain()
                await asyncio.sleep(0)
        except ConnectionError:
            hung_up.set()
        finally:
            writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = ChatClient(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key=None,
        concurrency=1,
        retry=FAST,
        timeout_s=5,
    )
    async with asyncio.timeout(10):
        result = await client.chat(model="m", messages=MESSAGES, params=PARAMS, stop_loops=True)
        await hung_up.wait()  # before aclose(): the request itself must hang up
    await client.aclose()
    server.close()

    assert result.finish_reason == FINISH_LOOP
    assert result.answer.startswith("loop loop")
    # Stopped at the first check with enough text, which came in chunks of 5 characters.
    checks = -(-MIN_LOOP_CHARS // CHECK_EVERY_CHARS)
    assert result.usage == {"completion_tokens": checks * CHECK_EVERY_CHARS // 5}
