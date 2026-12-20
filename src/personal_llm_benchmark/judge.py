"""Judge stage: judge prompt, JSON schema, verdict validation, samples and resume."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from string import Template
from typing import Any

from personal_llm_benchmark.client import ChatClient, ClientError, RetryPolicy
from personal_llm_benchmark.config import Judge, Model
from personal_llm_benchmark.questions import Question
from personal_llm_benchmark.store import (
    RunDir,
    append_jsonl,
    read_jsonl_latest,
    sha256_text,
    write_json_once,
)

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "score": {"type": "number"},
    },
    "required": ["reasoning", "score"],
    "additionalProperties": False,
}

# HTTP statuses that mean the endpoint does not accept the request's response_format.
_SCHEMA_REJECTED_STATUSES = (400, 422)


class VerdictError(Exception):
    """The judge's reply is not a valid verdict. Messages never include reply text."""


class _SchemaRejected(Exception):
    """The endpoint refused the json_schema response_format."""


@dataclass(frozen=True)
class JudgeCall:
    score: float
    reasoning: str
    usage: dict[str, int]


@dataclass
class JudgeStats:
    ok: int = 0
    skipped: int = 0
    errors: int = 0
    json_schema_fallback: bool = False


def load_judge_prompt() -> str:
    """The judge instructions shipped in the package (``prompts/judge.md``)."""
    path = resources.files("personal_llm_benchmark").joinpath("prompts", "judge.md")
    return path.read_text(encoding="utf-8")


def judge_prompt_sha256() -> str:
    return sha256_text(load_judge_prompt())


def _validate_verdict(obj: Mapping[str, Any]) -> tuple[float, str]:
    if "reasoning" not in obj or "score" not in obj:
        raise VerdictError("verdict lacks reasoning or score")
    reasoning = obj["reasoning"]
    if not isinstance(reasoning, str):
        raise VerdictError("reasoning is not a string")
    score = obj["score"]
    # bool is a subclass of int, so it has to be excluded explicitly.
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise VerdictError("score is not a number")
    if not math.isfinite(score) or not 0.0 < score < 1.0:
        raise VerdictError("score is outside (0, 1)")
    return float(score), reasoning


def parse_verdict(text: str) -> tuple[float, str]:
    """Return ``(score, reasoning)`` from the first JSON object in ``text``.

    Raises VerdictError when there is no such object or it is not a valid verdict.
    """
    decoder = json.JSONDecoder()
    index = text.find("{")
    while index != -1:
        try:
            obj, _ = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            index = text.find("{", index + 1)
            continue
        return _validate_verdict(obj)
    raise VerdictError("no JSON object in judge reply")


async def judge_one(
    client: ChatClient,
    model: Model,
    prompt_text: str,
    *,
    params: Mapping[str, Any],
    use_json_schema: bool = True,
    attempts: int = 1,
) -> JudgeCall:
    """Ask the judge once per attempt, up to ``attempts`` times, until the reply is valid.

    With ``use_json_schema`` the request carries the JSON schema as response_format.
    A 400/422 for that request raises _SchemaRejected, so the caller can switch to
    plain JSON. Invalid replies are retried; when they run out, VerdictError is raised.
    """
    request_params: dict[str, Any] = dict(params)
    if use_json_schema:
        request_params["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "judge_verdict", "schema": JUDGE_SCHEMA, "strict": True},
        }
    messages = [{"role": "user", "content": prompt_text}]
    failure = "no attempt made"
    for _ in range(attempts):
        try:
            result = await client.chat(model=model.model, messages=messages, params=request_params)
        except ClientError as exc:
            if use_json_schema and exc.status_code in _SCHEMA_REJECTED_STATUSES:
                raise _SchemaRejected() from exc
            raise
        try:
            score, reasoning = parse_verdict(result.answer)
        except VerdictError as exc:
            failure = str(exc)
            continue
        return JudgeCall(score=score, reasoning=reasoning, usage=result.usage)
    raise VerdictError(f"judge reply invalid after {attempts} attempts: {failure}")


@dataclass
class _Mode:
    """Shared by all judging tasks of one run: whether json_schema is still tried."""

    use_json_schema: bool = True
    fallback: bool = False


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


async def _judge_item(
    *,
    verdict_path: Path,
    question: Question,
    candidate: str,
    candidate_sha256: str,
    sample: int,
    template: Template,
    judge: Judge,
    judge_model: Model,
    client: ChatClient,
    retry: RetryPolicy,
    mode: _Mode,
) -> str:
    """Judge one sample, append its record, and return ``"ok"`` or ``"error"``."""
    prompt = template.substitute(
        context=question.context or "",
        question=question.question,
        reference_answer=question.answer,
        judge_notes=question.judge_notes or "",
        candidate_answer=candidate,
    )
    while True:
        try:
            call = await judge_one(
                client,
                judge_model,
                prompt,
                params=judge.params,
                use_json_schema=mode.use_json_schema,
                attempts=retry.attempts,
            )
        except _SchemaRejected:
            # Switch for the whole run; this attempt does not count against the budget.
            mode.use_json_schema = False
            mode.fallback = True
            continue
        except (ClientError, VerdictError) as exc:
            record = {
                "id": question.id,
                "sample": sample,
                "answer_sha256": candidate_sha256,
                "status": "error",
                "error": str(exc),
                "finished_at": _now(),
            }
            append_jsonl(verdict_path, record)
            return "error"
        record = {
            "id": question.id,
            "sample": sample,
            "answer_sha256": candidate_sha256,
            "status": "ok",
            "score": call.score,
            "reasoning": call.reasoning,
            "usage": call.usage,
            "finished_at": _now(),
        }
        append_jsonl(verdict_path, record)
        return "ok"


async def run_judgments(
    *,
    run: RunDir,
    label: str,
    questions: Sequence[Question],
    judge: Judge,
    judge_model: Model,
    client: ChatClient,
    samples: int | None = None,
    retry: RetryPolicy | None = None,
) -> JudgeStats:
    """Judge every answered question ``samples`` times, skipping samples already ok
    for the current answer text.

    Verdicts go to ``judgments/<label>/verdicts.jsonl``; ``judge.json`` beside them is
    written once. Only answers whose last record is ``ok`` are judged.
    """
    retry = RetryPolicy() if retry is None else retry
    total = judge.samples if samples is None else samples
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise ValueError("samples must be an integer >= 1")

    verdict_path = run.judgments_path(label)
    write_json_once(
        verdict_path.parent / "judge.json",
        {
            "label": label,
            "model": {
                "name": judge_model.name,
                "endpoint": judge_model.endpoint,
                "model": judge_model.model,
            },
            "samples": total,
            "params": dict(judge.params),
            "prompt_sha256": judge_prompt_sha256(),
            "created_at": _now(),
        },
    )

    answers = read_jsonl_latest(run.answers_path, "id")
    verdicts = read_jsonl_latest(verdict_path, ("id", "sample"))
    template = Template(load_judge_prompt())
    mode = _Mode()
    stats = JudgeStats()

    pending = []
    for question in questions:
        answer = answers.get(question.id)
        if answer is None or answer.get("status") != "ok":
            continue
        candidate = answer.get("answer", "")
        candidate_sha256 = sha256_text(candidate)
        for sample in range(total):
            verdict = verdicts.get((question.id, sample))
            # A verdict for an earlier version of the answer (re-answered since) is stale.
            if (
                verdict is not None
                and verdict.get("status") == "ok"
                and verdict.get("answer_sha256") == candidate_sha256
            ):
                stats.skipped += 1
                continue
            pending.append(
                _judge_item(
                    verdict_path=verdict_path,
                    question=question,
                    candidate=candidate,
                    candidate_sha256=candidate_sha256,
                    sample=sample,
                    template=template,
                    judge=judge,
                    judge_model=judge_model,
                    client=client,
                    retry=retry,
                    mode=mode,
                )
            )

    outcomes = await asyncio.gather(*pending)
    stats.ok = outcomes.count("ok")
    stats.errors = outcomes.count("error")
    stats.json_schema_fallback = mode.fallback
    return stats
