"""The answer stage: ask the model under test each question and record the answers.

Records go to `answers.jsonl` in the run directory (ARCHITECTURE.md, Stages > answer and
Resume). Reads use last-record-wins per item id.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from personal_llm_benchmark.client import ChatClient, ChatResult, ClientError
from personal_llm_benchmark.config import Model
from personal_llm_benchmark.questions import Question
from personal_llm_benchmark.store import RunDir, append_jsonl, read_jsonl_latest, sha256_text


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


def question_sha256(question: Question) -> str:
    """Hash of the exact user text the model is given."""
    return sha256_text(build_user_text(question))


def _build_messages(question: Question, model: Model) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if model.system_prompt is not None:
        messages.append({"role": "system", "content": model.system_prompt})
    messages.append({"role": "user", "content": build_user_text(question)})
    return messages


def _now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


async def run_answers(
    *,
    run: RunDir,
    questions: list[Question],
    model_name: str,
    model: Model,
    client: ChatClient,
    reanswer_changed: bool = False,
    limit: int | None = None,
) -> AnswerStats:
    """Answer every question that has no finished answer yet.

    Raises ChangedQuestionError before any request is
    made if a finished answer exists for a question whose text has changed, unless
    `reanswer_changed` is set. `limit` caps the number of model calls.
    """
    existing = read_jsonl_latest(run.answers_path, "id")
    stats = AnswerStats()
    pending: list[tuple[Question, str]] = []
    changed: list[str] = []

    for question in sorted(questions, key=lambda q: q.id):
        current_hash = question_sha256(question)
        last = existing.get(question.id)
        if last is not None and last.get("status") == "ok":
            if last.get("question_sha256") == current_hash:
                stats.skipped += 1
                continue
            if not reanswer_changed:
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

    async def answer_one(question: Question, current_hash: str) -> None:
        try:
            result: ChatResult = await client.chat(
                model=model.model,
                messages=_build_messages(question, model),
                params=dict(model.params),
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
                    "finished_at": _now_utc(),
                },
            )
            stats.errors += 1
            return
        record: dict[str, Any] = {
            "id": question.id,
            "question_sha256": current_hash,
            "status": "ok",
            "answer": result.answer,
            "reasoning": result.reasoning,
            "usage": result.usage,
            "latency_s": result.latency_s,
            "served_model": result.served_model,
            "finished_at": _now_utc(),
        }
        append_jsonl(run.answers_path, record)
        stats.ok += 1

    await asyncio.gather(*(answer_one(q, h) for q, h in pending))
    return stats
