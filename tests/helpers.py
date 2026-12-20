"""Test helpers: a scripted OpenAI-compatible endpoint built on httpx2.MockTransport.

httpx2 is the HTTP library the installed openai SDK uses, so the mock has to be an
httpx2 transport for the SDK to accept it.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from typing import Any

import httpx2

BASE_URL = "http://fake-endpoint.test/v1"

# A script step is a (status, json_body) reply, or an exception to raise in the transport.
Step = tuple[int, dict[str, Any]] | BaseException
Handler = Callable[[dict[str, Any], int], Any]


def chat_completion(
    content: str,
    *,
    reasoning_content: str | None = None,
    usage: bool = True,
    model: str = "fake-served-model",
) -> dict[str, Any]:
    """A well-formed chat completion body."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    body: dict[str, Any] = {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }
    if usage:
        body["usage"] = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    return body


def error_body(message: str = "scripted error") -> dict[str, Any]:
    """An error body in the OpenAI style."""
    return {"error": {"message": message, "type": "fake_error"}}


class FakeEndpoint:
    """Plays an OpenAI-compatible server.

    Either ``script`` (replies used in order; an exhausted script is a test bug) or
    ``handler(body, index)`` decides each reply. The handler may be async and may
    return an exception to raise. ``delay_s`` makes every reply slow. Parsed request
    bodies are recorded in ``requests``; ``max_in_flight`` is the peak number of
    requests being served at once.
    """

    def __init__(
        self,
        script: list[Step] | None = None,
        handler: Handler | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self._script = list(script or [])
        self._handler = handler
        self.delay_s = delay_s
        self.requests: list[dict[str, Any]] = []
        self.in_flight = 0
        self.max_in_flight = 0

    def http_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self._respond))

    async def _respond(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            step = await self._next_step(body, request)
            if isinstance(step, BaseException):
                raise step
            status, payload = step
            return httpx2.Response(status, json=payload)
        finally:
            self.in_flight -= 1

    async def _next_step(self, body: dict[str, Any], request: httpx2.Request) -> Step:
        if self._handler is not None:
            step = self._handler(body, len(self.requests))
            if inspect.isawaitable(step):
                step = await step
        else:
            if not self._script:
                raise RuntimeError("fake endpoint script exhausted")
            step = self._script.pop(0)
        if isinstance(step, httpx2.RequestError):
            # Re-create the error with the real request attached, as httpx would.
            return type(step)(str(step), request=request)
        return step
