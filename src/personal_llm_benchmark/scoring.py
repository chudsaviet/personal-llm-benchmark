"""Scoring: pure functions over judged items, plus the summary built from a run directory.

The arithmetic (item score, overall score, failure rate, spread, breakdowns, coverage)
is pure. ``summarize`` is the only function here that reads files; it reads them through
``RunDir`` and then hands everything to ``build_summary``, which reads nothing but the
shipped judge prompt (when not given), to tell current verdicts from stale ones.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import pstdev
from typing import Any

from personal_llm_benchmark.answer import question_sha256
from personal_llm_benchmark.judge import (
    judge_input_sha256,
    load_judge_prompt,
    load_judge_system_prompt,
    verdict_is_current,
)
from personal_llm_benchmark.questions import Question
from personal_llm_benchmark.store import RunDir, read_jsonl_latest, sha256_text

SUMMARY_SCHEMA_VERSION = 1

# An answer cut off at max_tokens, or stopped because it was looping, is a non-answer:
# never judged, always this score.
TRUNCATED_SCORE = 0.01


def item_score(sample_scores: Sequence[float]) -> float:
    """Mean of one item's sample scores."""
    if not sample_scores:
        raise ValueError("an item needs at least one sample score")
    return sum(sample_scores) / len(sample_scores)


def overall_score(item_scores: Sequence[float]) -> float:
    """Mean of the item scores (DESCRIPTION.md)."""
    if not item_scores:
        raise ValueError("overall score needs at least one item")
    return sum(item_scores) / len(item_scores)


def score_stdev(item_scores: Sequence[float]) -> float:
    """Population standard deviation of the item scores; 0.0 when there is only one."""
    if not item_scores:
        raise ValueError("standard deviation needs at least one item")
    return pstdev(item_scores)


def failure_rate(item_scores: Sequence[float], threshold: float) -> float:
    """Share of items whose score is strictly below ``threshold``."""
    if not item_scores:
        raise ValueError("failure rate needs at least one item")
    below = sum(1 for score in item_scores if score < threshold)
    return below / len(item_scores)


def spread(sample_scores: Sequence[float]) -> float:
    """Max minus min of an item's samples; 0.0 when there is only one sample."""
    if not sample_scores:
        raise ValueError("spread needs at least one sample score")
    return max(sample_scores) - min(sample_scores)


def coverage(judged: int, total: int) -> float:
    """Share of the questions that have judged items; 1.0 when there are no questions."""
    if total == 0:
        return 1.0
    return judged / total


def mean_latency(latencies: Iterable[float | None]) -> float | None:
    """Mean of the known latencies, or None when none is known."""
    known = [value for value in latencies if value is not None]
    if not known:
        return None
    return sum(known) / len(known)


@dataclass(frozen=True)
class ItemResult:
    """One judged question with everything the reports show about it."""

    id: str
    name: str
    tags: tuple[str, ...]
    source: str
    question: str
    context: str | None
    reference: str
    candidate: str
    reasoning: tuple[str, ...]  # per judge sample, in sample order; empty if truncated
    sample_scores: tuple[float, ...]  # in sample order; empty if truncated
    score: float
    spread: float
    tokens: int
    latency_s: float | None
    # The answer was cut off, at max_tokens or (``looped``) because it was repeating
    # itself without end; not judged, TRUNCATED_SCORE.
    truncated: bool = False
    looped: bool = False

    @property
    def not_judged_reason(self) -> str | None:
        """Why a truncated answer has no sample scores, or None for a judged one."""
        if not self.truncated:
            return None
        return "not judged: " + ("stopped in a loop" if self.looped else "cut off at max_tokens")


@dataclass(frozen=True)
class GroupStats:
    """Numbers for one tag or one source."""

    name: str
    item_count: int
    score: float
    failure_rate: float
    total_tokens: int
    mean_latency_s: float | None


@dataclass(frozen=True)
class Summary:
    run: dict[str, Any]
    judge_label: str
    threshold: float
    total_items: int
    judged_items: int
    coverage: float
    incomplete: bool
    score: float | None
    score_stdev: float | None
    failure_rate: float | None
    total_tokens: int
    mean_latency_s: float | None
    items: tuple[ItemResult, ...]  # judged items only, in question order
    unjudged_ids: tuple[str, ...]
    by_tag: dict[str, GroupStats] = field(default_factory=dict)
    by_source: dict[str, GroupStats] = field(default_factory=dict)
    # Unjudged items whose verdicts judged an older judge input: the question, its
    # reference or notes, or the judge prompt changed since. Judging again fixes them.
    stale_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Machine-readable form for summary.json: numbers and ids, no question or answer text."""
        return {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "run": dict(self.run),
            "judge": self.judge_label,
            "threshold": self.threshold,
            "total_items": self.total_items,
            "judged_items": self.judged_items,
            "coverage": self.coverage,
            "incomplete": self.incomplete,
            "score": self.score,
            "score_stdev": self.score_stdev,
            "failure_rate": self.failure_rate,
            "total_tokens": self.total_tokens,
            "mean_latency_s": self.mean_latency_s,
            "by_tag": {name: _group_dict(group) for name, group in self.by_tag.items()},
            "by_source": {name: _group_dict(group) for name, group in self.by_source.items()},
            "items": [
                {
                    "id": item.id,
                    "name": item.name,
                    "tags": list(item.tags),
                    "source": item.source,
                    "score": item.score,
                    "sample_scores": list(item.sample_scores),
                    "spread": item.spread,
                    "tokens": item.tokens,
                    "latency_s": item.latency_s,
                }
                for item in self.items
            ],
            "unjudged_ids": list(self.unjudged_ids),
        }


def _group_dict(group: GroupStats) -> dict[str, Any]:
    return {
        "item_count": group.item_count,
        "score": group.score,
        "failure_rate": group.failure_rate,
        "total_tokens": group.total_tokens,
        "mean_latency_s": group.mean_latency_s,
    }


def group_stats(name: str, items: Sequence[ItemResult], threshold: float) -> GroupStats:
    """Score, failure rate, tokens and latency over a set of judged items."""
    scores = [item.score for item in items]
    return GroupStats(
        name=name,
        item_count=len(items),
        score=overall_score(scores),
        failure_rate=failure_rate(scores, threshold),
        total_tokens=sum(item.tokens for item in items),
        mean_latency_s=mean_latency(item.latency_s for item in items),
    )


def breakdown(items: Sequence[ItemResult], threshold: float, *, by: str) -> dict[str, GroupStats]:
    """Group stats per tag (``by="tags"``, an item counts under each of its tags) or per source."""
    if by not in ("tags", "source"):
        raise ValueError(f"unknown breakdown: {by!r}")
    groups: dict[str, list[ItemResult]] = {}
    for item in items:
        # dict.fromkeys drops repeated tags, so an item counts once per group.
        keys = dict.fromkeys(item.tags) if by == "tags" else (item.source,)
        for key in keys:
            groups.setdefault(key, []).append(item)
    return {name: group_stats(name, members, threshold) for name, members in sorted(groups.items())}


def _tokens(usage: Mapping[str, Any] | None) -> int:
    if not usage:
        return 0
    if isinstance(usage.get("total_tokens"), int):
        return usage["total_tokens"]
    return int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)


def build_summary(
    *,
    run: Mapping[str, Any],
    judge_label: str,
    threshold: float,
    questions: Sequence[Question],
    answers: Mapping[str, Mapping[str, Any]],
    verdicts: Mapping[tuple[str, int], Mapping[str, Any]],
    samples: int,
    judge_prompt: str | None = None,
    judge_system: str | None = None,
) -> Summary:
    """Build the summary from already-read records. No run files are touched.

    An answer cut off at max_tokens or in a loop (``truncated`` in its record) is a non-answer: it
    scores ``TRUNCATED_SCORE``, needs no verdicts, and any it has are ignored.

    ``answers`` maps item id to its latest answer record; ``verdicts`` maps
    ``(id, sample)`` to its latest verdict record. Only ``ok`` records count, an answer
    counts only when it answered the current question text, and a verdict counts only
    when it judged the current judge input (``judge.verdict_is_current``), made of
    ``judge_system`` and ``judge_prompt`` (default: the shipped prompts).

    Any other item is judged only when samples ``0 .. samples-1`` all have a current ``ok``
    verdict; its score is their mean, and samples beyond them are ignored. An item
    with fewer is unjudged, which marks the run incomplete.
    """
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("samples must be an integer >= 1")
    prompt = load_judge_prompt() if judge_prompt is None else judge_prompt
    system = load_judge_system_prompt() if judge_system is None else judge_system
    samples_by_id: dict[str, dict[int, Mapping[str, Any]]] = {}
    for (item_id, sample), verdict in verdicts.items():
        samples_by_id.setdefault(item_id, {})[sample] = verdict

    items: list[ItemResult] = []
    unjudged: list[str] = []
    stale: list[str] = []
    for question in questions:
        item = _judged_item(
            question,
            answers.get(question.id),
            samples_by_id.get(question.id, {}),
            samples=samples,
            judge_prompt=prompt,
            judge_system=system,
        )
        if item is None:
            unjudged.append(question.id)
            if _has_stale_verdict(
                question,
                answers.get(question.id),
                samples_by_id.get(question.id, {}),
                prompt,
                system,
            ):
                stale.append(question.id)
        else:
            items.append(item)

    total = len(questions)
    judged = len(items)
    scores = [item.score for item in items]
    return Summary(
        run=dict(run),
        judge_label=judge_label,
        threshold=threshold,
        total_items=total,
        judged_items=judged,
        coverage=coverage(judged, total),
        incomplete=judged < total,
        score=overall_score(scores) if scores else None,
        score_stdev=score_stdev(scores) if scores else None,
        failure_rate=failure_rate(scores, threshold) if scores else None,
        total_tokens=sum(item.tokens for item in items),
        mean_latency_s=mean_latency(item.latency_s for item in items),
        items=tuple(items),
        unjudged_ids=tuple(unjudged),
        by_tag=breakdown(items, threshold, by="tags"),
        by_source=breakdown(items, threshold, by="source"),
        stale_ids=tuple(stale),
    )


def _has_stale_verdict(
    question: Question,
    answer: Mapping[str, Any] | None,
    verdicts: Mapping[int, Mapping[str, Any]],
    judge_prompt: str,
    judge_system: str,
) -> bool:
    """Whether an ok verdict judged this very answer, but with another judge input."""
    if answer is None or answer.get("status") != "ok":
        return False
    candidate = answer.get("answer")
    if not isinstance(candidate, str):
        return False
    candidate_sha = sha256_text(candidate)
    input_sha = judge_input_sha256(question, candidate, judge_prompt, judge_system)
    return any(
        verdict.get("status") == "ok"
        and verdict.get("answer_sha256") == candidate_sha
        and verdict.get("judge_input_sha256") not in (None, input_sha)
        for verdict in verdicts.values()
    )


def _judged_item(
    question: Question,
    answer: Mapping[str, Any] | None,
    verdicts: Mapping[int, Mapping[str, Any]],
    *,
    samples: int,
    judge_prompt: str,
    judge_system: str,
) -> ItemResult | None:
    if answer is None or answer.get("status") != "ok":
        return None
    recorded_hash = answer.get("question_sha256")
    if recorded_hash is not None and recorded_hash != question_sha256(question):
        return None  # answered an older version of the question
    candidate = answer.get("answer")
    if not isinstance(candidate, str):
        return None
    truncated = bool(answer.get("truncated"))

    judged: list[tuple[float, str]] = []
    if not truncated:
        candidate_sha = sha256_text(candidate)
        input_sha = judge_input_sha256(question, candidate, judge_prompt, judge_system)
        for sample in range(samples):
            verdict = verdicts.get(sample)
            if not verdict_is_current(verdict, candidate_sha, input_sha):
                return None  # not fully judged
            judged.append((float(verdict["score"]), str(verdict.get("reasoning", ""))))

    sample_scores = tuple(score for score, _ in judged)
    usage = answer.get("usage")
    latency = answer.get("latency_s")
    return ItemResult(
        id=question.id,
        name=question.name,
        tags=tuple(question.tags),
        source=question.source,
        question=question.question,
        context=question.context,
        reference=question.answer,
        candidate=candidate,
        reasoning=tuple(reasoning for _, reasoning in judged),
        sample_scores=sample_scores,
        score=TRUNCATED_SCORE if truncated else item_score(sample_scores),
        spread=0.0 if truncated else spread(sample_scores),
        tokens=_tokens(usage if isinstance(usage, Mapping) else None),
        latency_s=float(latency) if isinstance(latency, int | float) else None,
        truncated=truncated,
        looped=truncated and bool(answer.get("looped")),
    )


def run_info(run_dir: RunDir) -> dict[str, Any]:
    """The run's name and the manifest fields a summary shows."""
    manifest = run_dir.read_manifest()
    info: dict[str, Any] = {"name": run_dir.path.name}
    for key in ("started_at", "model", "program_version"):
        if key in manifest:
            info[key] = manifest[key]
    served = manifest.get("served_model")
    if isinstance(served, dict):
        info["served_model"] = served.get("name")
        info["quantization"] = served.get("quantization")
    return info


def model_line(run: dict[str, Any]) -> str:
    """``qwen3-27b Q5_K_M (local-llama)``, or the config name alone when the server did
    not report its model."""
    name = str(run.get("model", "?"))
    served = run.get("served_model")
    if not served:
        return name
    quantization = run.get("quantization")
    return f"{served} {quantization} ({name})" if quantization else f"{served} ({name})"


def summarize(
    run_dir: RunDir,
    questions: Iterable[Question],
    judge_label: str,
    threshold: float,
    samples: int,
) -> Summary:
    """Read a run's answers and the verdicts of ``judge_label``, and summarize them.

    ``samples`` is the number of judge samples an item needs to count as judged.
    """
    answers = read_jsonl_latest(run_dir.answers_path, "id")
    verdicts = read_jsonl_latest(run_dir.judgments_path(judge_label), ("id", "sample"))
    return build_summary(
        run=run_info(run_dir),
        judge_label=judge_label,
        threshold=threshold,
        questions=list(questions),
        answers=answers,
        verdicts=verdicts,
        samples=samples,
    )
