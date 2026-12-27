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
    finish_reason: str = "stop",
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
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }
    if usage:
        body["usage"] = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    return body


def sse(completion: dict[str, Any], piece_chars: int = 5) -> str:
    """``completion`` as the server-sent events of a streamed reply, as llama-server
    sends them: small deltas, then the finish reason, then the usage on its own."""
    choice = completion["choices"][0]
    base = {key: completion[key] for key in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"

    def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
        return {
            **base,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    chunks = [chunk({"role": "assistant", "content": None})]
    for name in ("reasoning_content", "content"):
        text = choice["message"].get(name) or ""
        for start in range(0, len(text), piece_chars):
            chunks.append(chunk({name: text[start : start + piece_chars]}))
    chunks.append(chunk({}, choice["finish_reason"]))
    if "usage" in completion:
        chunks.append({**base, "choices": [], "usage": completion["usage"]})
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def error_body(message: str = "scripted error") -> dict[str, Any]:
    """An error body in the OpenAI style."""
    return {"error": {"message": message, "type": "fake_error"}}


def llama_models(model_id: str, ftype: str = "Q5_K - Medium") -> dict[str, Any]:
    """A ``GET /v1/models`` body as llama-server sends it for one loaded model."""
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "aliases": [model_id],
                "object": "model",
                "created": 0,
                "owned_by": "llamacpp",
                "meta": {"n_params": 27_000_000_000, "ftype": ftype},
            }
        ],
    }


class FakeEndpoint:
    """Plays an OpenAI-compatible server.

    Either ``script`` (replies used in order; an exhausted script is a test bug) or
    ``handler(body, index)`` decides each reply. The handler may be async and may
    return an exception to raise. ``delay_s`` makes every reply slow. Parsed request
    bodies are recorded in ``requests``; ``max_in_flight`` is the peak number of
    requests being served at once.

    ``models`` is the reply to ``GET /models`` (a 404, as from a server that is not
    llama.cpp, by default). Those requests are counted in ``model_listings`` only.
    """

    def __init__(
        self,
        script: list[Step] | None = None,
        handler: Handler | None = None,
        delay_s: float = 0.0,
        models: Step = (404, {"error": {"message": "not found", "type": "fake_error"}}),
    ) -> None:
        self.models = models
        self.model_listings = 0
        self._script = list(script or [])
        self._handler = handler
        self.delay_s = delay_s
        self.requests: list[dict[str, Any]] = []
        self.in_flight = 0
        self.max_in_flight = 0

    def http_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self._respond))

    async def _respond(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            self.model_listings += 1
            if isinstance(self.models, BaseException):
                raise self.models
            status, payload = self.models
            return httpx2.Response(status, json=payload)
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
            if status == 200 and body.get("stream") and payload.get("choices"):
                return httpx2.Response(
                    200, text=sse(payload), headers={"content-type": "text/event-stream"}
                )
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


# --- a made-up project for end-to-end and CLI tests ------------------------------

JUDGE_API_MODEL = "judge-api-model"
ITEM_IDS = (
    "5b1d0c7e-3f2a-4e6b-9c8d-1a2b3c4d5e01",
    "5b1d0c7e-3f2a-4e6b-9c8d-1a2b3c4d5e02",
    "5b1d0c7e-3f2a-4e6b-9c8d-1a2b3c4d5e03",
    "5b1d0c7e-3f2a-4e6b-9c8d-1a2b3c4d5e04",
)
# question text -> (tags, answer the fake model gives)
MADE_UP_ITEMS = {
    "Q alpha?": (["coding"], "GOOD"),
    "Q beta?": (["coding", "history"], "OK"),
    "Q gamma?": (["history"], "BAD"),
    "Q delta?": ([], "GOOD"),
}
# the fake judge's score for each answer it can be shown
JUDGE_SCORES = {"GOOD": 0.9, "OK": 0.6, "BAD": 0.1}

CONFIG_TEXT = f"""\
schema_version: 1
endpoints:
  fake:
    base_url: {BASE_URL}
    concurrency: 2
models:
  under:
    endpoint: fake
    model: model-under
    params: {{temperature: 0.0, max_tokens: 64}}
  other:
    endpoint: fake
    model: model-other
  judge-m:
    endpoint: fake
    model: {JUDGE_API_MODEL}
judge:
  model: judge-m
  samples: 3
retry:
  attempts: 2
  initial_delay_s: 0
  max_delay_s: 0
  timeout_s: 5
"""


def questions_text(replace: dict[int, str] | None = None) -> str:
    """The made-up question file; ``replace`` maps an item index to a new question text."""
    replace = replace or {}
    lines = ["schema_version: 1", "source: made-up-app", "items:"]
    for index, (item_id, (question, (tags, _answer))) in enumerate(
        zip(ITEM_IDS, MADE_UP_ITEMS.items(), strict=True)
    ):
        question = replace.get(index, question)
        lines += [
            f"  - id: {item_id}",
            f"    name: Made-up item {index + 1}",
            f'    question: "{question}"',
            "    answer: made-up reference answer",
            f"    tags: [{', '.join(tags)}]",
        ]
    return "\n".join(lines) + "\n"


def write_project(root) -> tuple:
    """Write config.yaml and questions/made-up.yaml under ``root``. Returns their paths."""
    config = root / "config.yaml"
    config.write_text(CONFIG_TEXT, encoding="utf-8")
    questions = root / "questions"
    questions.mkdir()
    (questions / "made-up.yaml").write_text(questions_text(), encoding="utf-8")
    return config, questions


def project_handler(body: dict[str, Any], _index: int) -> tuple[int, dict[str, Any]]:
    """Plays the made-up model under test and the made-up judge."""
    if body["model"] == JUDGE_API_MODEL:
        candidate = body["messages"][-1]["content"].rsplit("## Candidate answer", 1)[1].strip()
        verdict = {"reasoning": "made-up reasoning", "score": JUDGE_SCORES[candidate]}
        return 200, chat_completion(json.dumps(verdict))
    question = body["messages"][-1]["content"]
    _tags, answer = MADE_UP_ITEMS.get(question, ([], "OK"))
    return 200, chat_completion(answer)
