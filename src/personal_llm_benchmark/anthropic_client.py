"""Async client for Anthropic's Messages API (``POST /v1/messages``).

It takes the same messages and params as the Chat Completions client and turns
them into a Messages request:

- system messages become the top-level ``system`` field;
- ``effort`` goes in ``output_config.effort``;
- a ``response_format`` JSON schema goes in ``output_config.format``;
- ``max_tokens`` is required by the API, so it defaults to ``DEFAULT_MAX_TOKENS``;
- ``temperature``, ``top_p`` and ``top_k`` are dropped: API version 2026-10-21,
  which the SDK sends, rejects them on every model. They stay in the config (and
  in the settings a run records) but have no effect here.

Other params go in as SDK keywords when ``messages.create`` takes them, else in
the request body as they are.

Requests are streamed and collected into the final message, so a long reply
(much thinking, a large ``max_tokens``) does not hit the timeout: ``timeout_s``
then bounds each wait for data, not the whole reply. Connecting gets at most
``CONNECT_TIMEOUT_S``.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from typing import Any

import anthropic
import httpx2
from anthropic import AsyncAnthropic
from anthropic.resources.messages import AsyncMessages

from personal_llm_benchmark.client import (
    BaseChatClient,
    ChatResult,
    ClientError,
    RetryPolicy,
    Transient,
    request_timeout,
)

EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
SAMPLING_PARAMS = ("temperature", "top_p", "top_k")
DEFAULT_MAX_TOKENS = 16000
_SDK_CREATE_KWARGS = frozenset(
    name
    for name, parameter in inspect.signature(AsyncMessages.stream).parameters.items()
    if parameter.kind is inspect.Parameter.KEYWORD_ONLY
) - {"extra_body", "extra_headers", "extra_query", "timeout", "stream"}
# The start of the TypeError the SDK raises when it finds no key, token or profile.
_NO_CREDENTIALS = "Could not resolve authentication method"
# Error types worth retrying when they arrive as an event inside a stream, whose
# HTTP status is then 200.
_TRANSIENT_ERROR_TYPES = frozenset({"overloaded_error", "api_error", "rate_limit_error"})
# Messages API stop reasons, as Chat Completions finish reasons.
_FINISH_REASONS = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


def request_kwargs(model: str, messages: list[dict], params: dict[str, Any]) -> dict[str, Any]:
    """The ``messages.create`` keywords for one request (see the module docstring)."""
    rest = dict(params)
    system = [m["content"] for m in messages if m["role"] == "system"]
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [m for m in messages if m["role"] != "system"],
        "max_tokens": rest.pop("max_tokens", DEFAULT_MAX_TOKENS),
    }
    if system:
        kwargs["system"] = "\n\n".join(system)

    extra_body: dict[str, Any] = dict(rest.pop("extra_body", None) or {})
    output_config: dict[str, Any] = dict(rest.pop("output_config", None) or {})
    if "effort" in rest:
        output_config["effort"] = rest.pop("effort")
    response_format = rest.pop("response_format", None)
    if response_format is not None:
        if response_format.get("type") != "json_schema":
            raise ClientError(
                f"model {model}: response_format {response_format.get('type')!r} "
                "is not supported by the Messages API"
            )
        output_config["format"] = {
            "type": "json_schema",
            "schema": response_format["json_schema"]["schema"],
        }
    if output_config:
        kwargs["output_config"] = output_config

    for name in SAMPLING_PARAMS:
        rest.pop(name, None)
        extra_body.pop(name, None)

    for name, value in rest.items():
        if name in _SDK_CREATE_KWARGS:
            kwargs[name] = value
        else:
            extra_body[name] = value
    if extra_body:
        kwargs["extra_body"] = extra_body
    return kwargs


def to_result(response: Any, latency_s: float) -> ChatResult:
    texts = [block.text for block in response.content if block.type == "text"]
    # Thinking text is empty unless the request asks for it (thinking.display).
    thoughts = [
        block.thinking
        for block in response.content
        if block.type == "thinking" and getattr(block, "thinking", "")
    ]
    usage: dict[str, int] = {}
    if response.usage is not None:
        usage["prompt_tokens"] = response.usage.input_tokens
        usage["completion_tokens"] = response.usage.output_tokens
        usage["total_tokens"] = response.usage.input_tokens + response.usage.output_tokens
    return ChatResult(
        answer="".join(texts).strip(),
        reasoning="\n\n".join(thoughts) if thoughts else None,
        usage=usage,
        latency_s=latency_s,
        served_model=response.model,
        finish_reason=_FINISH_REASONS.get(response.stop_reason, response.stop_reason),
    )


def _stream_error_type(exc: anthropic.APIStatusError) -> str | None:
    body = exc.body
    error = body.get("error") if isinstance(body, dict) else None
    error_type = error.get("type") if isinstance(error, dict) else None
    return error_type if isinstance(error_type, str) else None


class AnthropicClient(BaseChatClient):
    """Messages API requests against one Anthropic endpoint."""

    def __init__(
        self,
        base_url: str | None,
        api_key: str | None,
        concurrency: int,
        retry: RetryPolicy,
        timeout_s: float,
        *,
        http_client: httpx2.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        super().__init__(concurrency, retry, sleep=sleep)
        options: dict[str, Any] = {
            "max_retries": 0,  # retries are ours, so they are counted and backed off here
            "timeout": request_timeout(timeout_s),
        }
        # Without them the SDK finds the key (ANTHROPIC_API_KEY, `ant auth login`)
        # and the base URL (ANTHROPIC_BASE_URL) itself.
        if base_url is not None:
            options["base_url"] = base_url
        if api_key is not None:
            options["api_key"] = api_key
        if http_client is not None:
            options["http_client"] = http_client
        try:
            self._client = AsyncAnthropic(**options)
        except anthropic.AnthropicError as exc:
            # Such as an `ant auth login` profile that ANTHROPIC_PROFILE names but
            # that does not exist.
            raise ClientError(f"Anthropic credentials: {exc}") from None

    async def _attempt(
        self, *, model: str, messages: list[dict], params: dict[str, Any], stop_loops: bool
    ) -> ChatResult:
        # ``stop_loops`` is ignored: hosted Claude models are not what it is for.
        kwargs = request_kwargs(model, messages, params)
        start = time.perf_counter()
        try:
            async with self._client.messages.stream(**kwargs) as stream:
                response = await stream.get_final_message()
        except (anthropic.APITimeoutError, anthropic.APIConnectionError) as exc:
            raise Transient(type(exc).__name__) from None
        except httpx2.TransportError as exc:
            # The connection broke while the stream was being read.
            raise Transient(type(exc).__name__) from None
        except anthropic.APIStatusError as exc:
            if exc.status_code < 400:
                # An error event inside the stream: its type says what went wrong.
                error_type = _stream_error_type(exc)
                if error_type in _TRANSIENT_ERROR_TYPES:
                    raise Transient(error_type) from None
                raise ClientError(
                    f"model {model}: {error_type or 'error'} in the stream, not retried"
                ) from None
            # 529 (overloaded) is >= 500, so it is retried too.
            if exc.status_code != 429 and exc.status_code < 500:
                raise ClientError(
                    f"model {model}: HTTP {exc.status_code}, not retried",
                    status_code=exc.status_code,
                ) from None
            raise Transient(f"HTTP {exc.status_code}") from None
        except anthropic.APIError as exc:
            raise ClientError(f"model {model}: {type(exc).__name__}, not retried") from None
        except TypeError as exc:
            if not str(exc).strip('"').startswith(_NO_CREDENTIALS):
                raise
            raise ClientError(
                f"model {model}: no Anthropic credentials (set the endpoint's api_key_env, "
                "ANTHROPIC_API_KEY, or run `ant auth login`), not retried"
            ) from None
        latency_s = time.perf_counter() - start
        try:
            return to_result(response, latency_s)
        except AttributeError, TypeError:
            raise ClientError(f"model {model}: malformed Messages API reply, not retried") from None

    async def aclose(self) -> None:
        await self._client.close()
