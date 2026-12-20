"""Judge stage: judge prompt, JSON schema, verdict validation, samples and resume."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from string import Template
from typing import Any

from personal_llm_benchmark.answer import indent, question_sha256
from personal_llm_benchmark.client import ChatClient, ClientError, RetryPolicy
from personal_llm_benchmark.config import Judge, Model
from personal_llm_benchmark.eta import Eta
from personal_llm_benchmark.questions import Question
from personal_llm_benchmark.store import (
    RunDir,
    append_jsonl,
    read_jsonl_latest,
    sha256_text,
    update_json,
)

log = logging.getLogger(__name__)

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
    """The endpoint answered a json_schema request with 400/422: maybe the schema."""

    def __init__(self, error: ClientError) -> None:
        super().__init__(str(error))
        self.error = error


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
    changed: int = 0  # answers to an older question text, not judged
    json_schema_fallback: bool = False


def _load_prompt(name: str) -> str:
    path = resources.files("personal_llm_benchmark").joinpath("prompts", name)
    return path.read_text(encoding="utf-8")


def load_judge_prompt() -> str:
    """The judge's user message template shipped in the package (``prompts/judge.md``)."""
    return _load_prompt("judge.md")


def load_judge_system_prompt() -> str:
    """The judge's system message, which explains the score scale
    (``prompts/judge_system.md``)."""
    return _load_prompt("judge_system.md")


def _join_for_hash(system: str, user: str) -> str:
    # The shipped system text holds no NUL, so the split point is unambiguous.
    return f"{system}\0{user}"


def judge_prompt_sha256() -> str:
    """Hash of both shipped judge prompts: the system message and the user template."""
    return sha256_text(_join_for_hash(load_judge_system_prompt(), load_judge_prompt()))


def judge_messages(system: str, user: str) -> list[dict[str, str]]:
    """The messages of one judge call: the scale as system message, then the item."""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def judge_input_sha256(
    question: Question,
    candidate: str,
    prompt: str | None = None,
    system: str | None = None,
) -> str:
    """Hash of everything the judge is given for one item: the system message and the
    rendered user message. A change to either makes earlier verdicts stale."""
    system = load_judge_system_prompt() if system is None else system
    return sha256_text(_join_for_hash(system, render_judge_prompt(question, candidate, prompt)))


def render_judge_prompt(question: Question, candidate: str, prompt: str | None = None) -> str:
    """The judge's user message: ``prompt`` (default: the shipped one) filled in."""
    template = Template(load_judge_prompt() if prompt is None else prompt)
    return template.substitute(
        context=question.context or "",
        question=question.question,
        reference_answer=question.answer,
        judge_notes=question.judge_notes or "",
        candidate_answer=candidate,
    )


def verdict_is_current(
    verdict: Mapping[str, Any] | None, candidate_sha256: str, judge_input_sha256: str
) -> bool:
    """Whether ``verdict`` is ok and judged exactly the judge input that is current now.

    ``judge_input_sha256`` is the hash of the rendered judge prompt, so a changed
    reference, notes, question, context, candidate or shipped prompt makes a verdict
    stale. Verdicts written before that hash was recorded lack it; they are checked
    against ``answer_sha256`` alone, as they were then.
    """
    if verdict is None or verdict.get("status") != "ok":
        return False
    if verdict.get("answer_sha256") != candidate_sha256:
        return False
    recorded = verdict.get("judge_input_sha256")
    return recorded is None or recorded == judge_input_sha256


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
    system_text: str,
    params: Mapping[str, Any],
    use_json_schema: bool = True,
    attempts: int = 1,
) -> JudgeCall:
    """Ask the judge once per attempt, up to ``attempts`` times, until the reply is valid.

    With ``use_json_schema`` the request carries the JSON schema as response_format.
    A 400/422 for that request raises _SchemaRejected, so the caller can try the item
    without the schema. Invalid replies are retried; when they run out, VerdictError
    is raised.
    """
    request_params: dict[str, Any] = dict(params)
    if use_json_schema:
        request_params["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "judge_verdict", "schema": JUDGE_SCHEMA, "strict": True},
        }
    messages = judge_messages(system_text, prompt_text)
    failure = "no attempt made"
    for _ in range(attempts):
        try:
            result = await client.chat(model=model.model, messages=messages, params=request_params)
        except ClientError as exc:
            if use_json_schema and exc.status_code in _SCHEMA_REJECTED_STATUSES:
                raise _SchemaRejected(exc) from exc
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
    """Shared by all judging tasks of one run: whether json_schema is still tried,
    and how many of the run's ``total`` judge calls are done (for progress logs)."""

    use_json_schema: bool = True
    fallback: bool = False
    total: int = 0
    done: int = 0
    eta: Eta | None = None

    def progress(self, question: Question, sample: int, outcome: str, ok: bool = True) -> None:
        self.done += 1
        if self.eta is not None:
            self.eta.finish_call("judge", ok)
            outcome += f"; {self.eta.describe()}"
        log.info(
            "judge [%d/%d] %s (%s) sample %d: %s",
            self.done,
            self.total,
            question.id,
            question.name,
            sample,
            outcome,
        )


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


async def _judge_item(
    *,
    verdict_path: Path,
    question: Question,
    candidate: str,
    candidate_sha256: str,
    sample: int,
    prompt: str,
    system: str,
    input_sha256: str,
    judge: Judge,
    judge_model: Model,
    client: ChatClient,
    retry: RetryPolicy,
    mode: _Mode,
) -> str:
    """Judge one sample, append its record, and return ``"ok"`` or ``"error"``.

    ``prompt`` is the rendered user message, ``system`` the system message, and
    ``input_sha256`` the hash of both (``judge_input_sha256``). A 400/422 to a
    json_schema request may mean the endpoint does not take the schema, or something
    else (a too-long prompt). So the item is tried once more without the schema: only if
    that succeeds is the schema switched off for the rest of the run. If the plain
    request is refused too, the original error is kept; if it is taken but the reply is
    no valid verdict, the schema is switched off and that verdict error is recorded.
    """
    base = {
        "id": question.id,
        "sample": sample,
        "answer_sha256": candidate_sha256,
        "judge_input_sha256": input_sha256,
    }

    async def ask(use_json_schema: bool) -> JudgeCall:
        return await judge_one(
            client,
            judge_model,
            prompt,
            system_text=system,
            params=judge.params,
            use_json_schema=use_json_schema,
            attempts=retry.attempts,
        )

    error: Exception | None = None
    try:
        call = await ask(mode.use_json_schema)
    except _SchemaRejected as rejected:
        try:
            call = await ask(False)
        except ClientError:
            error = rejected.error  # rejected without the schema too: not the schema
        except VerdictError as exc:
            # The endpoint took the plain request, so the schema was what it refused;
            # the reply itself was unusable, and that is the error worth recording.
            mode.use_json_schema = False
            mode.fallback = True
            error = exc
        else:
            mode.use_json_schema = False
            mode.fallback = True
    except (ClientError, VerdictError) as exc:
        error = exc
    if error is not None:
        append_jsonl(
            verdict_path, {**base, "status": "error", "error": str(error), "finished_at": _now()}
        )
        mode.progress(question, sample, f"failed: {error}", ok=False)
        return "error"
    record = {
        **base,
        "status": "ok",
        "score": call.score,
        "reasoning": call.reasoning,
        "usage": call.usage,
        "finished_at": _now(),
    }
    append_jsonl(verdict_path, record)
    # Reasoning quotes the answer, so it is shown only at DEBUG (--verbose).
    log.debug("verdict for %s sample %d:\n%s", question.id, sample, indent(call.reasoning))
    mode.progress(question, sample, f"score {call.score:.2f}")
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
    eta: Eta | None = None,
    parallelism: int = 4,
) -> JudgeStats:
    """Judge every answered question ``samples`` times, skipping samples that already
    have an ok verdict for the current judge input (see ``verdict_is_current``).

    Verdicts go to ``judgments/<label>/verdicts.jsonl``; ``judge.json`` beside them is
    written on the first run, and its ``samples`` is set to ``samples`` on every run,
    so ``report`` knows how many verdicts each item needs. Only answers whose last
    record is ``ok`` are judged, and only when they answered the current question
    text; the others are counted in ``changed``. With ``eta``, each progress line
    ends with the estimated time left. At most ``parallelism`` samples are judged at
    once (the endpoint's ``concurrency`` caps them too).
    """
    if isinstance(parallelism, bool) or not isinstance(parallelism, int) or parallelism < 1:
        raise ValueError("parallelism must be an integer >= 1")
    retry = RetryPolicy() if retry is None else retry
    total = judge.samples if samples is None else samples
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise ValueError("samples must be an integer >= 1")

    verdict_path = run.judgments_path(label)
    update_json(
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
        {"samples": total},
    )

    answers = read_jsonl_latest(run.answers_path, "id")
    verdicts = read_jsonl_latest(verdict_path, ("id", "sample"))
    judge_prompt = load_judge_prompt()
    judge_system = load_judge_system_prompt()
    mode = _Mode(eta=eta)
    stats = JudgeStats()

    pending = []
    for question in questions:
        answer = answers.get(question.id)
        if answer is None or answer.get("status") != "ok":
            continue
        recorded_hash = answer.get("question_sha256")
        if recorded_hash is not None and recorded_hash != question_sha256(question):
            # Answered an older question text: scoring would discard the verdicts.
            stats.changed += 1
            continue
        candidate = answer.get("answer", "")
        candidate_sha256 = sha256_text(candidate)
        prompt = render_judge_prompt(question, candidate, judge_prompt)
        input_sha256 = judge_input_sha256(question, candidate, judge_prompt, judge_system)
        for sample in range(total):
            verdict = verdicts.get((question.id, sample))
            # Stale if the answer, the question's texts or the judge prompt changed since.
            if verdict_is_current(verdict, candidate_sha256, input_sha256):
                stats.skipped += 1
                continue
            pending.append(
                _judge_item(
                    verdict_path=verdict_path,
                    question=question,
                    candidate=candidate,
                    candidate_sha256=candidate_sha256,
                    sample=sample,
                    prompt=prompt,
                    system=judge_system,
                    input_sha256=input_sha256,
                    judge=judge,
                    judge_model=judge_model,
                    client=client,
                    retry=retry,
                    mode=mode,
                )
            )

    mode.total = len(pending)
    if eta is not None:
        eta.start("judge", mode.total)
    if pending:
        log.info("judge %s: %d call(s) to make, %d already done", label, mode.total, stats.skipped)
    semaphore = asyncio.Semaphore(parallelism)

    async def limited(item: Awaitable[str]) -> str:
        async with semaphore:
            return await item

    outcomes = await asyncio.gather(*(limited(item) for item in pending))
    stats.ok = outcomes.count("ok")
    stats.errors = outcomes.count("error")
    stats.json_schema_fallback = mode.fallback
    return stats
