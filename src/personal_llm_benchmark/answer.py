"""The answer stage: ask the model under test each question and record the answers.

Records go to `answers.jsonl` in the run directory (ARCHITECTURE.md, Stages > answer and
Resume). Reads use last-record-wins per item id.
"""

from __future__ import annotations

import asyncio
import logging
import random
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from personal_llm_benchmark.client import FINISH_LOOP, BaseChatClient, ChatResult, ClientError
from personal_llm_benchmark.config import Model
from personal_llm_benchmark.eta import Eta
from personal_llm_benchmark.questions import Question
from personal_llm_benchmark.store import (
    RunDir,
    append_jsonl,
    now_iso,
    read_jsonl_latest,
    sha256_text,
)

log = logging.getLogger(__name__)


class ChangedQuestionError(Exception):
    """Questions changed since they were answered. The message names their ids."""


@dataclass
class AnswerStats:
    ok: int = 0
    skipped: int = 0
    errors: int = 0


def build_user_text(question: Question) -> str:
    """The user message text: context (if any), a blank line, then the question."""
    if question.context:
        return f"{question.context}\n\n{question.question}"
    return question.question


LOG_TEXT_MAX_CHARS = 1024


def indent(text: str, max_chars: int = LOG_TEXT_MAX_CHARS) -> str:
    """``text`` indented for a multi-line log message, cut to ``max_chars`` characters.

    A cut text ends with a ``...`` line, so a reader can tell it was shortened.
    """
    shown = text[:max_chars]
    if len(text) > max_chars:
        shown += "\n..."
    return textwrap.indent(shown, "    ", lambda _line: True)


def question_sha256(question: Question) -> str:
    """Hash of the exact user text the model is given."""
    return sha256_text(build_user_text(question))


def _build_messages(question: Question, model: Model) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if model.system_prompt is not None:
        messages.append({"role": "system", "content": model.system_prompt})
    messages.append({"role": "user", "content": build_user_text(question)})
    return messages


def ask_order(questions: Sequence[Question]) -> list[Question]:
    """The questions in a new random order, so each run asks them in a different order."""
    ordered = list(questions)
    random.shuffle(ordered)
    return ordered


async def run_answers(
    *,
    run: RunDir,
    questions: list[Question],
    model_name: str,
    model: Model,
    client: BaseChatClient,
    reanswer_changed: bool = False,
    reanswer_truncated: bool = False,
    limit: int | None = None,
    eta: Eta | None = None,
    parallelism: int = 1,
    position: tuple[int, int] | None = None,
) -> AnswerStats:
    """Answer every question that has no finished answer yet.

    Raises ChangedQuestionError before any request is
    made if a finished answer exists for a question whose text has changed, unless
    `reanswer_changed` is set. With `reanswer_truncated`, answers that were cut off at
    max_tokens or stopped in a loop count as unfinished, unless the question changed.
    `limit` caps the number of model calls.
    At most ``parallelism`` questions are in flight at once (the endpoint's
    ``concurrency`` caps them too).
    With ``eta``, each progress line ends with the estimated time left. ``position``
    (question number, question count) replaces the counter in the progress lines, for a
    caller that runs one question at a time.
    """
    if isinstance(parallelism, bool) or not isinstance(parallelism, int) or parallelism < 1:
        raise ValueError("parallelism must be an integer >= 1")
    existing = read_jsonl_latest(run.answers_path, "id")
    stats = AnswerStats()
    pending: list[tuple[Question, str]] = []
    changed: list[str] = []

    for question in ask_order(questions):
        current_hash = question_sha256(question)
        last = existing.get(question.id)
        if last is not None and last.get("status") == "ok":
            if last.get("question_sha256") == current_hash:
                if not (reanswer_truncated and last.get("truncated")):
                    stats.skipped += 1
                    continue
            elif not reanswer_changed:
                changed.append(question.id)
                continue
        pending.append((question, current_hash))

    if changed:
        ids = ", ".join(changed)
        raise ChangedQuestionError(
            f"question text changed since it was answered for item(s): {ids}. "
            "Use --reanswer-changed to answer them again."
        )

    if limit is not None:
        pending = pending[:limit]

    total = len(pending)
    done = 0
    if eta is not None:
        eta.start("answer", total)
    if total and position is not None:
        # A caller that runs one question at a time: say where this one is in the run.
        index, count = position
        # Names are logged only at DEBUG.
        names = ", ".join(f"{q.id} ({q.name})" for q, _ in pending)
        log.debug("[%d/%d]: Asking %s", index, count, names)
    elif total:
        log.info("answer: asking %d question(s), %d already done", total, stats.skipped)

    def progress(question: Question, outcome: str, ok: bool = True) -> None:
        nonlocal done
        done += 1
        if eta is not None:
            eta.finish_call("answer", ok)
            outcome += f"; {eta.describe()}"
        shown = position if position is not None else (done, total)
        log.info("answer [%d/%d] %s: %s", *shown, question.id, outcome)
        log.debug("answer [%d/%d] %s name: %s", *shown, question.id, question.name)

    semaphore = asyncio.Semaphore(parallelism)

    async def answer_one(question: Question, current_hash: str) -> None:
        async with semaphore:
            await _answer_one(question, current_hash)

    async def _answer_one(question: Question, current_hash: str) -> None:
        try:
            result: ChatResult = await client.chat(
                model=model.model,
                messages=_build_messages(question, model),
                params=dict(model.params),
                stop_loops=model.stop_loops,
            )
        except ClientError as exc:
            # ClientError messages never include question or answer text.
            append_jsonl(
                run.answers_path,
                {
                    "id": question.id,
                    "question_sha256": current_hash,
                    "status": "error",
                    "error": str(exc),
                    "finished_at": now_iso(),
                },
            )
            stats.errors += 1
            progress(question, f"failed: {exc}", ok=False)
            return
        # finish_reason "length" means max_tokens ran out, often inside the model's
        # reasoning, so the reply may be cut short or empty. It is still saved as ok,
        # so it is asked again only with ``reanswer_truncated``, but it is never judged:
        # scoring gives it a fixed score.
        # A looping reply, which the client stopped, would have ended the same way.
        looped = result.finish_reason == FINISH_LOOP
        truncated = looped or result.finish_reason == "length"
        record: dict[str, Any] = {
            "id": question.id,
            "question_sha256": current_hash,
            "status": "ok",
            "answer": result.answer,
            "reasoning": result.reasoning,
            "usage": result.usage,
            "latency_s": result.latency_s,
            "served_model": result.served_model,
            "finished_at": now_iso(),
        }
        if truncated:
            record["truncated"] = True
        if looped:
            record["looped"] = True
        append_jsonl(run.answers_path, record)
        stats.ok += 1
        log.debug("answer to %s:\n%s", question.id, indent(result.answer))
        if looped:
            progress(question, f"stopped in a loop after {result.latency_s:.1f}s")
        elif truncated:
            progress(question, f"cut off at max_tokens after {result.latency_s:.1f}s")
        else:
            progress(question, f"answered in {result.latency_s:.1f}s")

    await asyncio.gather(*(answer_one(q, h) for q, h in pending))
    return stats
