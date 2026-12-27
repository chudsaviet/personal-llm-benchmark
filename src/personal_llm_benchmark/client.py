"""Async chat clients: concurrency, retries, reasoning split.

``ChatClient`` speaks OpenAI-compatible Chat Completions; ``AnthropicClient``
(``anthropic_client.py``) speaks Anthropic's Messages API. Both share the
concurrency and retry logic in ``BaseChatClient`` and return a ``ChatResult``.
"""

from __future__ import annotations

import asyncio
import inspect
import random
import re
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import httpx2
import openai
from openai import AsyncOpenAI
from openai.resources.chat.completions import AsyncCompletions

from personal_llm_benchmark.loops import LoopDetector
from personal_llm_benchmark.served import ServedModel, pick_served_model

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
# Keyword arguments the SDK's create() takes. Any other param, such as a llama.cpp
# sampler setting (top_k, min_p, ...), would raise TypeError there, so it goes in
# extra_body, which the SDK merges into the request body as is.
_SDK_CREATE_KWARGS = frozenset(
    name
    for name, parameter in inspect.signature(AsyncCompletions.create).parameters.items()
    if parameter.kind is inspect.Parameter.KEYWORD_ONLY
) - {"extra_body"}
_USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
# ``ChatResult.finish_reason`` of a reply stopped because it was looping.
FINISH_LOOP = "loop"
SERVED_MODEL_TIMEOUT_S = 15
# Opening a connection gets this long, whatever ``timeout_s`` is: a long
# ``timeout_s`` is for a slow model, not for a server that is down or unreachable.
CONNECT_TIMEOUT_S = 10.0


def request_timeout(timeout_s: float) -> httpx2.Timeout:
    """``timeout_s`` for reads, writes and the pool; at most ``CONNECT_TIMEOUT_S`` to connect."""
    return httpx2.Timeout(timeout_s, connect=min(timeout_s, CONNECT_TIMEOUT_S))


@dataclass(frozen=True)
class RetryPolicy:
    """``attempts`` is the total number of tries, including the first."""

    attempts: int = 5
    initial_delay_s: float = 2
    max_delay_s: float = 60


class ClientError(Exception):
    """A request failed for good: a non-retryable error, or retries ran out.

    The message never includes prompt or answer text. ``status_code`` is the HTTP
    status of a non-retryable 4xx reply, or None when retries ran out.
    """

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class NoServedModelError(ClientError):
    """The endpoint answered the model listing but names no llama.cpp model: it is
    most likely another kind of server."""


@dataclass(frozen=True)
class ChatResult:
    answer: str
    reasoning: str | None
    usage: dict[str, int]
    latency_s: float
    served_model: str | None
    # "stop" for a finished reply, "length" when max_tokens ran out first, FINISH_LOOP
    # when the client stopped a looping reply.
    finish_reason: str | None = None


def _request_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    """Split ``params`` into create() keywords and an ``extra_body`` for the rest."""
    kwargs: dict[str, Any] = {}
    extra: dict[str, Any] = dict(params.get("extra_body") or {})
    for name, value in params.items():
        if name == "extra_body":
            continue
        if name in _SDK_CREATE_KWARGS:
            kwargs[name] = value
        else:
            extra[name] = value
    if extra:
        kwargs["extra_body"] = extra
    return kwargs


def _to_result(response: Any, latency_s: float) -> ChatResult:
    message = response.choices[0].message
    return _build_result(
        content=message.content or "",
        reasoning_field=getattr(message, "reasoning_content", None),
        usage=_usage_dict(response.usage),
        latency_s=latency_s,
        served_model=response.model,
        finish_reason=response.choices[0].finish_reason,
    )


def _usage_dict(reported: Any) -> dict[str, int]:
    usage: dict[str, int] = {}
    if reported is not None:
        for name in _USAGE_FIELDS:
            value = getattr(reported, name, None)
            if value is not None:
                usage[name] = value
    return usage


def _build_result(
    *,
    content: str,
    reasoning_field: str | None,
    usage: dict[str, int],
    latency_s: float,
    served_model: str | None,
    finish_reason: str | None,
) -> ChatResult:
    if reasoning_field is not None:
        answer, reasoning = content.strip(), reasoning_field
    else:
        blocks = _THINK_RE.findall(content)
        answer = _THINK_RE.sub("", content).strip()
        reasoning = "\n\n".join(block.strip() for block in blocks) if blocks else None
    return ChatResult(
        answer=answer,
        reasoning=reasoning,
        usage=usage,
        latency_s=latency_s,
        served_model=served_model,
        finish_reason=finish_reason,
    )


class Transient(Exception):
    """One try failed in a way worth retrying (timeout, connection, 429, 5xx)."""


def _stream_error(model: str, exc: openai.APIError) -> Exception:
    """What to raise for an error event inside a stream that began with status 200.
    The server's own message is left out, as it may quote the prompt."""
    code = exc.body.get("code") if isinstance(exc.body, dict) else None
    if type(code) is not int:
        return Transient("error event in the stream")
    if code == 429 or code >= 500:
        return Transient(f"error {code} in the stream")
    return ClientError(f"model {model}: error {code} in the stream, not retried", status_code=code)


class BaseChatClient:
    """At most ``concurrency`` requests in flight, each tried up to ``retry.attempts``
    times with exponential backoff. Subclasses implement ``_attempt``."""

    def __init__(
        self,
        concurrency: int,
        retry: RetryPolicy,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if retry.attempts < 1:
            raise ValueError("retry.attempts must be at least 1")
        self._retry = retry
        self._sleep = sleep
        self._semaphore = asyncio.Semaphore(concurrency)

    def _backoff(self, attempt: int) -> float:
        """Delay after the ``attempt``-th failed try (0-based), with jitter in [0.5, 1.0]."""
        policy = self._retry
        capped = min(policy.max_delay_s, policy.initial_delay_s * 2**attempt)
        return capped * random.uniform(0.5, 1.0)

    async def _attempt(
        self, *, model: str, messages: list[dict], params: dict[str, Any], stop_loops: bool
    ) -> ChatResult:
        """One try. Raises ``Transient`` to be retried, ``ClientError`` to stop."""
        raise NotImplementedError

    async def chat(
        self,
        *,
        model: str,
        messages: list[dict],
        params: dict[str, Any],
        stop_loops: bool = False,
    ) -> ChatResult:
        """``stop_loops`` streams the reply and stops it once it repeats itself without
        end (``loops.py``); the result's finish_reason is then ``FINISH_LOOP``."""
        async with self._semaphore:
            attempts = self._retry.attempts
            failure = "no attempt made"
            for attempt in range(attempts):
                try:
                    return await self._attempt(
                        model=model, messages=messages, params=params, stop_loops=stop_loops
                    )
                except Transient as exc:
                    failure = str(exc)
                if attempt + 1 < attempts:
                    await self._sleep(self._backoff(attempt))
            raise ClientError(f"model {model}: gave up after {attempts} attempts ({failure})")

    async def served_model(self, model: str) -> ServedModel:
        raise NoServedModelError(f"model {model}: the endpoint serves no llama.cpp model")

    async def aclose(self) -> None:
        pass


class ChatClient(BaseChatClient):
    """Chat Completions against one OpenAI-compatible endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        concurrency: int,
        retry: RetryPolicy,
        timeout_s: float,
        *,
        http_client: httpx2.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        super().__init__(concurrency, retry, sleep=sleep)
        # Local servers need no key, but the SDK insists on one.
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "not-needed",
            max_retries=0,  # retries are ours, so they are counted and backed off here
            timeout=request_timeout(timeout_s),
            http_client=http_client,
        )

    async def _attempt(
        self, *, model: str, messages: list[dict], params: dict[str, Any], stop_loops: bool
    ) -> ChatResult:
        start = time.perf_counter()
        try:
            if stop_loops:
                return await self._stream(model, messages, params, start)
            response = await self._client.chat.completions.create(
                model=model, messages=messages, **_request_kwargs(params)
            )
        except (openai.APITimeoutError, openai.APIConnectionError) as exc:
            raise Transient(type(exc).__name__) from None
        except openai.APIStatusError as exc:
            if exc.status_code != 429 and exc.status_code < 500:
                raise ClientError(
                    f"model {model}: HTTP {exc.status_code}, not retried",
                    status_code=exc.status_code,
                ) from None
            raise Transient(f"HTTP {exc.status_code}") from None
        except openai.APIError as exc:
            # Such as a reply body the SDK cannot validate: not transient.
            raise ClientError(f"model {model}: {type(exc).__name__}, not retried") from None
        latency_s = time.perf_counter() - start
        try:
            return _to_result(response, latency_s)
        except AttributeError, IndexError, KeyError, TypeError:
            # A 200 reply without a usable choice (some servers send an
            # error object with status 200). Fail this request, not the stage.
            raise ClientError(
                f"model {model}: malformed chat completion reply, not retried"
            ) from None

    async def _stream(
        self, model: str, messages: list[dict], params: dict[str, Any], start: float
    ) -> ChatResult:
        """Collect a streamed reply, closing the connection if it loops (llama-server
        then stops generating). Connection and HTTP errors are left to ``_attempt``."""
        kwargs = _request_kwargs(params)
        kwargs["stream"] = True
        kwargs.setdefault("stream_options", {"include_usage": True})
        content: list[str] = []
        reasoning: list[str] = []
        content_loop, reasoning_loop = LoopDetector(), LoopDetector()
        usage: dict[str, int] = {}
        served_model: str | None = None
        finish_reason: str | None = None
        got_choice = False
        finished = False  # the finish reason came, and all text up to it was accepted
        pieces = 0
        stream = await self._client.chat.completions.create(
            model=model, messages=messages, **kwargs
        )
        try:
            async for chunk in stream:
                served_model = chunk.model or served_model
                usage = _usage_dict(chunk.usage) or usage
                # Only the first choice counts, as in a plain reply. There is none in the
                # last chunk, which holds only the usage.
                choice = next((c for c in chunk.choices or [] if (c.index or 0) == 0), None)
                if choice is None:
                    continue
                got_choice = True
                finish_reason = choice.finish_reason or finish_reason
                text = None if choice.delta is None else choice.delta.content
                thought = getattr(choice.delta, "reasoning_content", None)
                if not isinstance(text, str | None) or not isinstance(thought, str | None):
                    raise TypeError("a delta that is not text")
                if text or thought:
                    pieces += 1
                looping = False
                if thought is not None:
                    reasoning.append(thought)
                    looping = reasoning_loop.feed(thought)
                if text:
                    content.append(text)
                    looping = content_loop.feed(text) or looping
                # A reply the server has finished is never called a loop.
                if looping and finish_reason is None:
                    finish_reason = FINISH_LOOP
                    break
                finished = finish_reason is not None
        # Whatever goes wrong once the reply is finished costs at most its usage.
        except openai.APIConnectionError:  # timeouts included
            if not finished:
                raise
        except openai.APIError as exc:
            if not finished:
                raise _stream_error(model, exc) from None
        except httpx2.RequestError, OSError:
            # The SDK wraps errors in reading; these come from its closing the response
            # once all of it was read.
            pass
        except AttributeError, IndexError, KeyError, TypeError, ValueError:
            if not finished:
                raise ClientError(
                    f"model {model}: malformed chat completion stream, not retried"
                ) from None
        finally:
            with suppress(Exception):  # a failed close must not cost the reply
                await stream.close()
            # An error in closing the response can take the place of a cancellation.
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise asyncio.CancelledError
        if not got_choice:
            # Such as an error object with status 200, or a server that does not stream.
            raise ClientError(f"model {model}: malformed chat completion stream, not retried")
        if finish_reason is None:
            raise Transient("the stream ended early")
        if finish_reason == FINISH_LOOP and not usage:
            # The server reports usage only at the end, which was not reached. It sends
            # about one chunk per token, so the chunk count stands in.
            usage = {"completion_tokens": pieces}
        return _build_result(
            content="".join(content),
            reasoning_field="".join(reasoning) if reasoning else None,
            usage=usage,
            latency_s=time.perf_counter() - start,
            served_model=served_model,
            finish_reason=finish_reason,
        )

    async def served_model(self, model: str) -> ServedModel:
        """The llama.cpp model this endpoint serves for ``model``, from ``GET /models``.

        One try, as the run can still be named without it. Raises ``ClientError`` when
        the request fails or the endpoint reports no llama.cpp model for ``model``.
        """
        try:
            # The raw reply, as llama-server's listing need not fit the SDK's model types.
            raw = await self._client.models.with_raw_response.list(timeout=SERVED_MODEL_TIMEOUT_S)
            body = raw.http_response.json()
        except openai.APIStatusError as exc:
            raise ClientError(f"listing models: HTTP {exc.status_code}", exc.status_code) from None
        except openai.APIError as exc:
            raise ClientError(f"listing models: {type(exc).__name__}") from None
        except ValueError:
            raise ClientError("listing models: the reply is not JSON") from None
        entries = body.get("data") if isinstance(body, dict) else None
        served = pick_served_model(entries if isinstance(entries, list) else [], model)
        if served is None:
            raise NoServedModelError(f"model {model}: the endpoint names no llama.cpp model for it")
        return served

    async def aclose(self) -> None:
        await self._client.close()
