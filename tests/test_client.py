import asyncio

import httpx2
import pytest
from helpers import BASE_URL, FakeEndpoint, chat_completion, error_body, llama_models

from personal_llm_benchmark.client import ChatClient, ClientError, RetryPolicy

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
