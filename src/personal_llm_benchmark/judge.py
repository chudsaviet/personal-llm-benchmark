"""Judge stage: judge prompt, JSON schema, verdict validation, samples and resume."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from string import Template
from typing import Any

from personal_llm_benchmark.answer import indent, question_sha256
from personal_llm_benchmark.client import BaseChatClient, ClientError, RetryPolicy
from personal_llm_benchmark.config import Judge, Model
from personal_llm_benchmark.eta import Eta
from personal_llm_benchmark.questions import Question
from personal_llm_benchmark.store import (
    RunDir,
    append_jsonl,
    now_iso,
    read_json,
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

# HTTP statuses that may mean the endpoint does not accept the request's form: its
# response_format, or its system message.
_REJECTED_STATUSES = (400, 422)


class VerdictError(Exception):
    """The judge's reply is not a valid verdict. Messages never include reply text."""


class _Rejected(Exception):
    """The endpoint answered with 400/422: maybe the schema or the system message."""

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
    system_message_fallback: bool = False  # the scale went into the user message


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


def judge_messages(
    system: str, user: str, *, use_system_message: bool = True
) -> list[dict[str, str]]:
    """The messages of one judge call: the scale as system message, then the item.

    Without ``use_system_message`` (for endpoints that refuse the system role) there is
    one user message: the scale, a blank line, then the item.
    """
    if not use_system_message:
        return [{"role": "user", "content": f"{system.rstrip()}\n\n{user}"}]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def judge_input_sha256(
    question: Question,
    candidate: str,
    prompt: str | None = None,
    system: str | None = None,
) -> str:
    """Hash of everything the judge is given for one item: the system message and the
    rendered user message. A change to either makes earlier verdicts stale. It does
    not depend on whether the scale is sent as a system message or in the user one."""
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
    client: BaseChatClient,
    model: Model,
    prompt_text: str,
    *,
    system_text: str,
    params: Mapping[str, Any],
    use_json_schema: bool = True,
    use_system_message: bool = True,
    attempts: int = 1,
) -> JudgeCall:
    """Ask the judge once per attempt, up to ``attempts`` times, until the reply is valid.

    With ``use_json_schema`` the request carries the JSON schema as response_format;
    with ``use_system_message`` the scale goes in a system message (``judge_messages``).
    A 400/422 raises _Rejected, so the caller can try the item in a plainer form.
    Invalid replies are retried; when they run out, VerdictError is raised.
    """
    request_params: dict[str, Any] = dict(params)
    if use_json_schema:
        request_params["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "judge_verdict", "schema": JUDGE_SCHEMA, "strict": True},
        }
    messages = judge_messages(system_text, prompt_text, use_system_message=use_system_message)
    failure = "no attempt made"
    for _ in range(attempts):
        try:
            result = await client.chat(model=model.model, messages=messages, params=request_params)
        except ClientError as exc:
            if exc.status_code in _REJECTED_STATUSES:
                raise _Rejected(exc) from exc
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
    """Shared by all judging tasks of one run: whether json_schema and the system
    message are still tried, and how many of the run's ``total`` judge calls are done
    (for progress logs)."""

    use_json_schema: bool = True
    use_system_message: bool = True
    fallback: bool = False  # json_schema switched off
    system_fallback: bool = False  # system message switched off

    def forms(self) -> list[tuple[bool, bool]]:
        """The request forms (use_json_schema, use_system_message) left to try, the
        current one first: drop the schema, then the system message, then both."""
        order = [(True, True), (False, True), (True, False), (False, False)]
        return [
            (schema, system)
            for schema, system in order
            if schema <= self.use_json_schema and system <= self.use_system_message
        ]

    def settle(self, use_json_schema: bool, use_system_message: bool) -> None:
        """The endpoint took a request in this form: keep using it for the run."""
        if self.use_json_schema and not use_json_schema:
            self.use_json_schema = False
            self.fallback = True
        if self.use_system_message and not use_system_message:
            self.use_system_message = False
            self.system_fallback = True

    total: int = 0
    done: int = 0
    eta: Eta | None = None
    position: tuple[int, int] | None = None  # (question number, question count), if given

    def progress(self, question: Question, sample: int, outcome: str, ok: bool = True) -> None:
        self.done += 1
        if self.eta is not None:
            self.eta.finish_call("judge", ok)
            outcome += f"; {self.eta.describe()}"
        shown = self.position if self.position is not None else (self.done, self.total)
        log.info("judge [%d/%d] %s sample %d: %s", *shown, question.id, sample, outcome)
        log.debug("judge [%d/%d] %s name: %s", *shown, question.id, question.name)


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
    client: BaseChatClient,
    retry: RetryPolicy,
    mode: _Mode,
) -> str:
    """Judge one sample, append its record, and return ``"ok"`` or ``"error"``.

    ``prompt`` is the rendered user message, ``system`` the system message, and
    ``input_sha256`` the hash of both (``judge_input_sha256``). A 400/422 may mean the
    endpoint does not take the JSON schema or the system message, or something else (a
    too-long prompt). So the item is tried again in plainer forms (``_Mode.forms``):
    without the schema, then with the scale in the user message, then both. The first
    form the endpoint takes is kept for the rest of the run, even if its reply is no
    valid verdict (that verdict error is then recorded). If every form is refused, or a
    plainer try fails otherwise, the first refusal is recorded.
    """
    base = {
        "id": question.id,
        "sample": sample,
        "answer_sha256": candidate_sha256,
        "judge_input_sha256": input_sha256,
    }

    async def ask(use_json_schema: bool, use_system_message: bool) -> JudgeCall:
        return await judge_one(
            client,
            judge_model,
            prompt,
            system_text=system,
            params=judge_model.params,
            use_json_schema=use_json_schema,
            use_system_message=use_system_message,
            attempts=retry.attempts,
        )

    error: Exception | None = None
    refusal: ClientError | None = None  # the first 400/422 for this item
    call: JudgeCall | None = None
    for use_json_schema, use_system_message in mode.forms():
        try:
            call = await ask(use_json_schema, use_system_message)
        except _Rejected as rejected:
            refusal = refusal or rejected.error
            continue
        except ClientError as exc:
            # After a refusal the refusal is the cause worth recording, not this.
            error = refusal or exc
            break
        except VerdictError as exc:
            # The endpoint took this form; the reply itself was unusable.
            mode.settle(use_json_schema, use_system_message)
            error = exc
            break
        mode.settle(use_json_schema, use_system_message)
        break
    else:
        error = refusal  # every form refused: not the form
    if error is not None or call is None:
        append_jsonl(
            verdict_path, {**base, "status": "error", "error": str(error), "finished_at": now_iso()}
        )
        mode.progress(question, sample, f"failed: {error}", ok=False)
        return "error"
    record = {
        **base,
        "status": "ok",
        "score": call.score,
        "reasoning": call.reasoning,
        "usage": call.usage,
        "finished_at": now_iso(),
    }
    append_jsonl(verdict_path, record)
    # Reasoning quotes the answer, so it is shown only at DEBUG (--verbose).
    log.debug("verdict for %s sample %d:\n%s", question.id, sample, indent(call.reasoning))
    mode.progress(question, sample, f"score {call.score:.2f}")
    return "ok"


class ChangedJudgeError(Exception):
    """The judge's settings differ from those its earlier verdicts in the run used."""


def _check_judge_settings(path: Path, judge_model: Model, params: Mapping[str, Any]) -> None:
    """Refuse to add verdicts made with another API model or other params than the
    ones ``judge.json`` records, so one set of verdicts never mixes two settings."""
    recorded = read_json(path)
    if recorded is None:
        return
    changes = []
    recorded_model = (recorded.get("model") or {}).get("model")
    if recorded_model != judge_model.model:
        changes.append(f"model {recorded_model!r} is now {judge_model.model!r}")
    if recorded.get("params") != dict(params):
        changes.append(f"params {recorded.get('params')} are now {dict(params)}")
    if changes:
        raise ChangedJudgeError(
            f"{path.parent.name}: the run was judged with other settings ("
            + "; ".join(changes)
            + f"). Restore them, or delete {path.parent} to judge the run again."
        )


async def run_judgments(
    *,
    run: RunDir,
    label: str,
    questions: Sequence[Question],
    judge: Judge,
    judge_model: Model,
    client: BaseChatClient,
    samples: int | None = None,
    retry: RetryPolicy | None = None,
    eta: Eta | None = None,
    parallelism: int = 4,
    position: tuple[int, int] | None = None,
) -> JudgeStats:
    """Judge every answered question ``samples`` times, skipping samples that already
    have an ok verdict for the current judge input (see ``verdict_is_current``).

    Verdicts go to ``judgments/<label>/verdicts.jsonl``; ``judge.json`` beside them is
    written on the first run, and its ``samples`` is set to ``samples`` on every run,
    so ``report`` knows how many verdicts each item needs. A judge whose API model or
    params differ from those ``judge.json`` records raises ``ChangedJudgeError``. Only
    answers whose last record is ``ok`` are judged, and only when they answered the current question
    text; the others are counted in ``changed``. An answer cut off at
    max_tokens or stopped in a loop (``truncated``) is not judged. With ``eta``, each progress line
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
    _check_judge_settings(verdict_path.parent / "judge.json", judge_model, judge_model.params)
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
            "params": dict(judge_model.params),
            "prompt_sha256": judge_prompt_sha256(),
            "created_at": now_iso(),
        },
        {"samples": total},
    )

    answers = read_jsonl_latest(run.answers_path, "id")
    verdicts = read_jsonl_latest(verdict_path, ("id", "sample"))
    judge_prompt = load_judge_prompt()
    judge_system = load_judge_system_prompt()
    mode = _Mode(eta=eta, position=position)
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
        if answer.get("truncated"):
            # Cut off at max_tokens or stopped in a loop: a non-answer, which scoring
            # gives a fixed score.
            shown = "" if position is None else f"[{position[0]}/{position[1]}] "
            why = "stopped in a loop" if answer.get("looped") else "cut off at max_tokens"
            log.info("judge %s%s: not judged, %s", shown, question.id, why)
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
    stats.system_message_fallback = mode.system_fallback
    return stats
