"""Rough time-left estimates for the answer and judge stages.

Each stage's speed is measured as wall-clock seconds per finished call, from the
stage's start to its last finished call, so endpoint concurrency is already in the
number. That only holds once the endpoint's parallel slots have filled: until as
many calls have finished as run in parallel, a stage uses the speed it had in
earlier runs (``timings.json`` beside the config, outside the runs directory, keyed
by stage and model), or failing that its elapsed time over the parallel calls. A
stage that has not started yet uses the earlier speed, when there is one. The
estimate is the calls left in each stage times that stage's speed.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from personal_llm_benchmark.store import read_json, update_json

TIMINGS_FILE_NAME = "timings.json"

log = logging.getLogger(__name__)


def timings_key(stage: str, model: str) -> str:
    """The key of a stage's speed in ``timings.json``: a model judging and the same
    model answering have different speeds."""
    return f"{stage}:{model}"


@dataclass
class _Stage:
    model: str
    remaining: int
    prior_s: float | None = None  # seconds per call from earlier runs
    concurrency: int = 1  # calls the endpoint runs in parallel
    started_at: float | None = None
    last_finished_at: float | None = None
    calls: int = 0  # calls the stage started with
    done: int = 0
    failed: int = 0
    # Spanning stages run in several batches over one command (run, one question at a
    # time): they keep their plan and clock, and their speed is the time spent calling.
    spanning: bool = False
    busy_s: float = 0.0

    def _parallel(self) -> int:
        """Calls that actually run in parallel: no more than the stage has."""
        return max(1, min(self.concurrency, self.calls))

    def _measured(self) -> float | None:
        if self.spanning:
            return self.busy_s / self.done if self.done else None
        if self.started_at is None or self.last_finished_at is None or not self.done:
            return None
        elapsed = self.last_finished_at - self.started_at
        # Until the parallel slots have filled, the calls finished so far took about
        # ``elapsed`` each while the others ran alongside them.
        return elapsed / max(self.done, self._parallel())

    def seconds_per_call(self) -> float | None:
        if self.done >= self._parallel() or self.prior_s is None:
            measured = self._measured()
            if measured is not None:
                return measured
        return self.prior_s

    def saved_speed(self) -> float | None:
        """The speed worth keeping for later runs, if this stage gives one: no failed
        call (errors are often fast), and the parallel slots full."""
        if self.failed or self.done < self.concurrency:
            return None
        return self._measured()


class Eta:
    """Tracks the stages of one command, in the order they run."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._stages: dict[str, _Stage] = {}

    def add_stage(
        self,
        name: str,
        model: str,
        calls: int,
        prior_s: float | None = None,
        concurrency: int = 1,
    ) -> None:
        """Plan a stage of ``calls`` model calls by ``model``; a rough count is fine.
        ``concurrency`` is how many calls the model's endpoint runs in parallel."""
        self._stages[name] = _Stage(
            model=model,
            remaining=max(calls, 0),
            prior_s=prior_s,
            concurrency=max(concurrency, 1),
        )

    def begin_run(self, name: str) -> None:
        """The stage spans the whole command: its planned calls stay as the plan, and
        later batches of it do not restart the plan (see ``start``)."""
        stage = self._stages[name]
        stage.spanning = True
        stage.calls = stage.remaining
        stage.started_at = self._clock()
        stage.last_finished_at = None
        stage.done = 0
        stage.failed = 0
        stage.busy_s = 0.0

    def add_busy(self, name: str, seconds: float) -> None:
        """Time a spanning stage spent in one batch of calls."""
        self._stages[name].busy_s += max(seconds, 0.0)

    def skip(self, name: str, calls: int) -> None:
        """Planned calls that will not be made, such as answers already done."""
        stage = self._stages[name]
        stage.remaining = max(stage.remaining - max(calls, 0), 0)

    def start(self, name: str, calls: int) -> None:
        """The stage starts now with exactly ``calls`` calls to make."""
        stage = self._stages.get(name)
        if stage is not None and stage.spanning:
            return
        if stage is None:
            self.add_stage(name, model=name, calls=calls)
            stage = self._stages[name]
        stage.remaining = calls
        stage.calls = calls
        stage.started_at = self._clock()
        stage.last_finished_at = None
        stage.done = 0
        stage.failed = 0

    def finish_call(self, name: str, ok: bool = True) -> None:
        stage = self._stages[name]
        stage.done += 1
        stage.failed += 0 if ok else 1
        stage.last_finished_at = self._clock()
        stage.remaining = max(stage.remaining - 1, 0)

    def remaining_s(self) -> tuple[float, list[str]]:
        """Seconds left for the stages with a known speed, and the names of the
        stages with calls left whose speed is not known yet."""
        total = 0.0
        unknown = []
        for name, stage in self._stages.items():
            if not stage.remaining:
                continue
            rate = stage.seconds_per_call()
            if rate is None:
                unknown.append(name)
            else:
                total += stage.remaining * rate
        return total, unknown

    def describe(self) -> str:
        seconds, unknown = self.remaining_s()
        if unknown and not seconds:
            return "time left unknown until " + " and ".join(unknown) + " starts"
        text = f"~{format_duration(seconds)} left"
        if unknown:
            text += " + " + " and ".join(unknown) + " (speed not known yet)"
        return text

    def measured(self) -> dict[str, float]:
        """Seconds per call measured in this command, by ``timings_key``. Each stage's
        speed ends at its last finished call, so later stages do not count in it."""
        rates = {}
        for name, stage in self._stages.items():
            speed = stage.saved_speed()
            if speed is not None and speed > 0:
                rates[timings_key(name, stage.model)] = speed
        return rates


def format_duration(seconds: float) -> str:
    seconds = max(0, math.ceil(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def load_timings(directory: Path) -> dict[str, float]:
    """Seconds per call by ``timings_key``, from earlier runs. Unreadable values are
    ignored."""
    try:
        data = read_json(directory / TIMINGS_FILE_NAME) or {}
    except OSError, ValueError:
        return {}
    return {
        name: float(value)
        for name, value in data.items()
        if isinstance(value, int | float) and not isinstance(value, bool) and value > 0
    }


def save_timings(directory: Path, eta: Eta) -> None:
    """Record the speeds measured by ``eta``. A failure only costs future estimates."""
    measured = eta.measured()
    if not measured:
        return
    path = directory / TIMINGS_FILE_NAME
    try:
        try:
            usable = read_json(path) is not None or not path.exists()
        except ValueError:
            usable = False
        if not usable:
            path.unlink()  # not a JSON object: start the file over
        update_json(path, {}, measured)
    except Exception as exc:  # runs after the work is done: never fail the command
        log.warning("could not save timings for time-left estimates: %s", exc)
