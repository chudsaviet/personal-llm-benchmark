"""Command-line entry point: answer, judge, report, run, compare and fill-ids.

Exit codes: 0 success; 1 stage or data error (a changed question, a run without
summary.json, items that failed); 2 usage or configuration error.

Common options go after the subcommand, for example
`personal-llm-benchmark run --model qwen-local --tag coding`.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from personal_llm_benchmark import __version__, fill_ids
from personal_llm_benchmark.answer import (
    AnswerStats,
    ChangedQuestionError,
    ask_order,
    run_answers,
)
from personal_llm_benchmark.anthropic_client import AnthropicClient
from personal_llm_benchmark.client import (
    BaseChatClient,
    ChatClient,
    ClientError,
    NoServedModelError,
    RetryPolicy,
)
from personal_llm_benchmark.compare import (
    CompareError,
    compare_runs,
    load_summary,
    write_markdown,
)
from personal_llm_benchmark.compare import format_terminal as format_comparison
from personal_llm_benchmark.config import (
    DEFAULT_CONFIG_PATH,
    SCHEMA_VERSION,
    Config,
    ConfigError,
    Endpoint,
    Model,
    Retry,
    api_key_for,
    apply_overrides,
    load_config,
    load_dotenv_file,
)
from personal_llm_benchmark.eta import Eta, load_timings, save_timings, timings_key
from personal_llm_benchmark.judge import (
    ChangedJudgeError,
    JudgeStats,
    load_judge_prompt,
    load_judge_system_prompt,
    run_judgments,
)
from personal_llm_benchmark.questions import (
    DEFAULT_QUESTIONS_DIR,
    Question,
    QuestionError,
    load_questions,
)
from personal_llm_benchmark.report import format_terminal as format_summary
from personal_llm_benchmark.report import write_reports
from personal_llm_benchmark.scoring import Summary, build_summary, run_info, summarize
from personal_llm_benchmark.served import ServedModel
from personal_llm_benchmark.store import (
    LatestRecords,
    RunDir,
    now_iso,
    read_json,
    read_jsonl_latest,
    run_name,
)

EXIT_OK = 0
EXIT_STAGE_ERROR = 1
EXIT_USAGE_ERROR = 2

RUNS_DIR_NAME = "runs"  # created beside the config file: personal/runs by default

log = logging.getLogger(__name__)


class UsageError(Exception):
    """A bad selection or missing option. Exit code 2."""


# --- argument parsing ----------------------------------------------------------


def _common_options() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        metavar="PATH",
        help=f"configuration file (default: {DEFAULT_CONFIG_PATH})",
    )
    common.add_argument("--model", metavar="NAME", help="model under test (a name in models)")
    common.add_argument("--judge", metavar="NAME", help="judge model (a name in models)")
    common.add_argument(
        "--samples",
        type=int,
        metavar="N",
        help=(
            "judge verdicts per answer, averaged (default: judge.samples, 3 if unset; "
            "report: the count the run was last judged with)"
        ),
    )
    common.add_argument(
        "--concurrency", type=int, metavar="N", help="in-flight requests per endpoint"
    )
    common.add_argument(
        "--model-parallelism",
        type=int,
        metavar="N",
        help="in-flight requests to the model under test (default: 1)",
    )
    common.add_argument(
        "--judge-parallelism",
        type=int,
        metavar="N",
        help="in-flight requests to the judge (default: 4)",
    )
    common.add_argument("--tag", metavar="TAG", help="only questions with this tag")
    common.add_argument("--limit", type=int, metavar="N", help="only the first N questions")
    common.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS_DIR,
        metavar="DIR",
        help=f"question files (default: {DEFAULT_QUESTIONS_DIR})",
    )
    common.add_argument("--verbose", action="store_true", help="debug logging")
    return common


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="personal-llm-benchmark")
    subparsers = parser.add_subparsers(dest="command")
    common = _common_options()

    answer = subparsers.add_parser(
        "answer", parents=[common], help="ask the model under test each question"
    )
    answer.add_argument(
        "--run", type=Path, metavar="DIR", help="existing run directory (default: a new one)"
    )
    answer.add_argument(
        "--reanswer-changed",
        action="store_true",
        help="answer again the questions whose text changed since they were answered",
    )
    answer.add_argument(
        "--reanswer-truncated",
        action="store_true",
        help="ask again for the answers cut off at max_tokens or stopped in a loop",
    )

    judge = subparsers.add_parser("judge", parents=[common], help="judge the answers of a run")
    judge.add_argument("--run", type=Path, metavar="DIR", required=True, help="run directory")

    report = subparsers.add_parser(
        "report", parents=[common], help="summarize a run and write its reports"
    )
    report.add_argument("--run", type=Path, metavar="DIR", required=True, help="run directory")

    subparsers.add_parser("run", parents=[common], help="answer, judge and report in one go")

    compare = subparsers.add_parser(
        "compare", help="compare runs over the items they share (reads summary.json)"
    )
    compare.add_argument("runs", nargs="+", type=Path, metavar="RUN", help="run directories")
    compare.add_argument("--markdown", type=Path, metavar="PATH", help="also write a table")
    compare.add_argument("--verbose", action="store_true", help="debug logging")

    fill = subparsers.add_parser(
        "fill-ids",
        help="replace `id: GENERATE` placeholders with UUIDv4s",
    )
    fill.add_argument(
        "paths",
        nargs="*",
        metavar="PATH",
        help=f"YAML files or directories (default: {fill_ids.DEFAULT_PATH})",
    )
    return parser


# --- setup ---------------------------------------------------------------------


@dataclass(frozen=True)
class Setup:
    config: Config
    questions: list[Question]


def select_questions(
    questions: Sequence[Question],
    tag: str | None,
    limit: int | None,
    item_ids: Sequence[str] | None = None,
) -> list[Question]:
    """Questions with ``tag`` (if given), in file order, the first ``limit`` (if given).

    ``item_ids`` (a run's manifest) keeps only the items that belong to that run.
    """
    if item_ids is not None:
        wanted = set(item_ids)
        questions = [q for q in questions if q.id in wanted]
    selected = [q for q in questions if tag is None or tag in q.tags]
    if tag is not None and not selected:
        raise UsageError(f"no question has the tag {tag!r}")
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise UsageError("no questions to process")
    return selected


def _load_setup(args: argparse.Namespace, run: RunDir | None = None) -> Setup:
    """Config with overrides and the selected questions.

    With an existing ``run``, only the items listed in its manifest are selected, so
    a stage on that run covers the same items the run was created with.
    """
    item_ids = None
    if run is not None:
        manifest_ids = run.read_manifest().get("item_ids")
        if isinstance(manifest_ids, list):
            item_ids = manifest_ids
    config = apply_overrides(
        load_config(args.config),
        model=args.model,
        judge=args.judge,
        samples=args.samples,
        concurrency=args.concurrency,
        tag=args.tag,
        limit=args.limit,
        model_parallelism=args.model_parallelism,
        judge_parallelism=args.judge_parallelism,
    )
    questions = select_questions(
        load_questions(args.questions), config.run.tag, config.run.limit, item_ids
    )
    log.debug("config %s, %d question(s) from %s", args.config, len(questions), args.questions)
    return Setup(config=config, questions=questions)


def _model_under_test(config: Config, run_model: str | None) -> str:
    """The model to answer with: ``--model``, or the model of an existing run.

    ``--model`` must match the model of an existing run, so one run never mixes the
    answers of two models.
    """
    if config.run.model and run_model and config.run.model != run_model:
        raise UsageError(
            f"--model {config.run.model!r} does not match the run's model {run_model!r}"
        )
    name = config.run.model or run_model
    if name is None:
        raise UsageError("no model under test: pass --model NAME")
    if name not in config.models:
        raise ConfigError(f"model {name!r} is not defined in models")
    return name


def config_snapshot(config: Config) -> dict[str, Any]:
    """The effective configuration without secrets (API keys are never stored, only names)."""
    return {
        "schema_version": SCHEMA_VERSION,
        "endpoints": {
            name: {
                "kind": endpoint.kind,
                "base_url": endpoint.base_url,
                "api_key_env": endpoint.api_key_env,
                "concurrency": endpoint.concurrency,
            }
            for name, endpoint in config.endpoints.items()
        },
        "models": {
            name: {
                "endpoint": model.endpoint,
                "model": model.model,
                "system_prompt": model.system_prompt,
                "params": dict(model.params),
                "stop_loops": model.stop_loops,
            }
            for name, model in config.models.items()
        },
        "judge": {
            "model": config.judge.model,
            "samples": config.judge.samples,
        },
        "scoring": asdict(config.scoring),
        "retry": asdict(config.retry),
        "parallelism": asdict(config.parallelism),
    }


def _question_file_hashes(questions: Sequence[Question]) -> dict[str, str]:
    hashes = {}
    for path in sorted({q.file for q in questions}):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


async def _ask_served_model(config: Config, model_name: str) -> ServedModel | None:
    """The model and quantization the llama.cpp server behind ``model_name`` has loaded.
    None when the endpoint does not say: logged as a warning when it could not be
    asked, as information when it answered and is not llama.cpp."""
    model = config.models[model_name]
    client = make_client(config.endpoints[model.endpoint], config.retry)
    try:
        served = await client.served_model(model.model)
    except NoServedModelError as e:
        log.info("served model of %s unknown (%s)", model_name, e)
        return None
    except ClientError as e:
        log.warning("served model of %s unknown (%s)", model_name, e)
        return None
    finally:
        await client.aclose()
    log.info(
        "%s serves %s, quantization %s", model_name, served.name, served.quantization or "unknown"
    )
    return served


def _check_served_model(config: Config, model_name: str, manifest: dict[str, Any]) -> None:
    """Refuse when the server now serves another model or quantization than the one the
    run was started with, as the run would then mix the answers of two models. The
    file's path may change. A run or server that reports no model is not checked."""
    recorded = _recorded_served_model(manifest)
    if recorded is None:
        return
    served = asyncio.run(_ask_served_model(config, model_name))
    if served is None:
        return
    if (served.name, served.quantization) != (recorded.name, recorded.quantization):
        raise UsageError(
            f"the run was started with {_describe(recorded)}, but {model_name} now serves "
            f"{_describe(served)}: load that model again, or start a new run"
        )


def _describe(served: ServedModel) -> str:
    return f"{served.name} {served.quantization}" if served.quantization else served.name


def _recorded_served_model(manifest: dict[str, Any]) -> ServedModel | None:
    """The served model in a run's manifest, or None when it was not recorded."""
    recorded = manifest.get("served_model")
    if not isinstance(recorded, dict) or not isinstance(recorded.get("id"), str):
        return None
    ftype = recorded.get("ftype")
    return ServedModel(id=recorded["id"], ftype=ftype if isinstance(ftype, str) else None)


def _speed_name(model_name: str, manifest: dict[str, Any]) -> str:
    """The name the answer stage's speed is saved under in timings.json:
    ``<config name>@<served model>_<quantization>`` when the run knows the served
    model, as one config name may serve models of very different speeds."""
    served = _recorded_served_model(manifest)
    return f"{model_name}@{served.label}" if served else model_name


def _create_run(config_path: Path, setup: Setup, model_name: str) -> RunDir:
    """Create ``<config dir>/runs/<timestamp>_<served model>_<quantization>`` with its
    run.json manifest. Without a served model, the config's model name stands in."""
    config = setup.config
    served = asyncio.run(_ask_served_model(config, model_name))
    manifest = {
        "program_version": __version__,
        "started_at": now_iso(),
        "model": model_name,
        "served_model": served.manifest() if served else None,
        "judge": config.judge.model,
        "config": config_snapshot(config),
        "selection": {"tag": config.run.tag, "limit": config.run.limit},
        "question_files": _question_file_hashes(setup.questions),
        "item_ids": [q.id for q in setup.questions],
    }
    root = Path(config_path).parent / RUNS_DIR_NAME
    return RunDir.create(root, run_name(served.label if served else model_name), manifest)


def _open_run(path: Path) -> RunDir:
    try:
        return RunDir.open(path)
    except FileNotFoundError as e:
        raise UsageError(str(e)) from e


# --- stages --------------------------------------------------------------------


def make_client(endpoint: Endpoint, retry: Retry) -> BaseChatClient:
    """The client for one endpoint. Tests replace this to reach a fake endpoint."""
    client_class = AnthropicClient if endpoint.kind == "anthropic" else ChatClient
    try:
        return client_class(
            base_url=endpoint.base_url,
            api_key=api_key_for(endpoint),
            concurrency=endpoint.concurrency,
            retry=RetryPolicy(
                attempts=retry.attempts,
                initial_delay_s=retry.initial_delay_s,
                max_delay_s=retry.max_delay_s,
            ),
            timeout_s=retry.timeout_s,
        )
    except ClientError as e:
        raise ConfigError(f"endpoints.{endpoint.name}: {e}") from None


class ClientPool:
    """One client per endpoint, so the answer and judge stages share its semaphore."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._clients: dict[str, BaseChatClient] = {}

    def for_model(self, model: Model) -> BaseChatClient:
        if model.endpoint not in self._clients:
            endpoint = self._config.endpoints[model.endpoint]
            self._clients[model.endpoint] = make_client(endpoint, self._config.retry)
        return self._clients[model.endpoint]

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.aclose()


async def _with_pool[T](config: Config, body: Callable[[ClientPool], Awaitable[T]]) -> T:
    pool = ClientPool(config)
    try:
        return await body(pool)
    finally:
        await pool.aclose()


def _retry_policy(config: Config) -> RetryPolicy:
    return RetryPolicy(
        attempts=config.retry.attempts,
        initial_delay_s=config.retry.initial_delay_s,
        max_delay_s=config.retry.max_delay_s,
    )


async def _answer(
    *,
    config: Config,
    questions: list[Question],
    run: RunDir,
    model_name: str,
    reanswer_changed: bool,
    reanswer_truncated: bool,
    pool: ClientPool,
    eta: Eta | None = None,
    position: tuple[int, int] | None = None,
) -> AnswerStats:
    model = config.models[model_name]
    return await run_answers(
        run=run,
        questions=questions,
        model_name=model_name,
        model=model,
        client=pool.for_model(model),
        reanswer_changed=reanswer_changed,
        reanswer_truncated=reanswer_truncated,
        eta=eta,
        parallelism=config.parallelism.model,
        position=position,
    )


async def _judge(
    *,
    config: Config,
    questions: list[Question],
    run: RunDir,
    pool: ClientPool,
    eta: Eta | None = None,
    position: tuple[int, int] | None = None,
) -> JudgeStats:
    judge_model = config.models[config.judge.model]
    return await run_judgments(
        run=run,
        label=config.judge.model,
        questions=questions,
        judge=config.judge,
        judge_model=judge_model,
        client=pool.for_model(judge_model),
        retry=_retry_policy(config),
        eta=eta,
        parallelism=config.parallelism.judge,
        position=position,
    )


def _print_answer(stats: AnswerStats) -> None:
    print(f"answer: {stats.ok} answered, {stats.skipped} already done, {stats.errors} failed")


def _print_judge(label: str, stats: JudgeStats) -> None:
    print(
        f"judge {label}: {stats.ok} verdicts, {stats.skipped} already done, {stats.errors} failed"
    )
    if stats.json_schema_fallback:
        log.info("judge %s: the endpoint refused the JSON schema; asked without it", label)
    if stats.system_message_fallback:
        log.info(
            "judge %s: the endpoint refused the system message; sent the scale in the user message",
            label,
        )
    if stats.changed:
        log.warning(
            "judge %s: skipped %d answer(s) to an older question text; "
            "use answer --reanswer-changed to answer them again",
            label,
            stats.changed,
        )


def _log_failures(run: RunDir, label: str, questions: Sequence[Question]) -> None:
    """Log the ids of items whose last record is an error; names only at DEBUG. Never their text."""
    names = {q.id: q.name for q in questions}
    for key, record in read_jsonl_latest(run.answers_path, "id").items():
        if record.get("status") == "error":
            log.warning("answer failed for item %s", key)
            log.debug("item %s name: %s", key, names.get(key, "?"))
    for key, record in read_jsonl_latest(run.judgments_path(label), ("id", "sample")).items():
        if record.get("status") == "error":
            item_id, sample = key
            log.warning("judge %s failed for item %s, sample %d", label, item_id, sample)
            log.debug("item %s name: %s", item_id, names.get(item_id, "?"))


def _expected_samples(run: RunDir, config: Config, override: int | None) -> int:
    """Verdicts each item needs: ``--samples``, else the count the run was last judged
    with (``judge.json``), else the config's."""
    if override is not None:
        return override
    recorded = read_json(run.judgments_path(config.judge.model).parent / "judge.json")
    samples = None if recorded is None else recorded.get("samples")
    if isinstance(samples, int) and not isinstance(samples, bool) and samples >= 1:
        return samples
    return config.judge.samples


def _report(run: RunDir, setup: Setup, samples_override: int | None = None) -> Summary:
    config = setup.config
    summary = summarize(
        run,
        setup.questions,
        judge_label=config.judge.model,
        threshold=config.scoring.failure_threshold,
        samples=_expected_samples(run, config, samples_override),
    )
    write_reports(run, summary)
    print(format_summary(summary), end="")
    log.info("reports written to %s", run.path)
    return summary


def _plan_eta(
    config_path: Path,
    setup: Setup,
    model_name: str | None,
    *,
    judging: bool,
    per_question: bool = False,
    speed_name: str | None = None,
) -> Eta:
    """An estimator for the stages a command runs, with speeds from earlier runs
    (``timings.json`` beside the config).

    Before the stages start, the call counts are rough: every selected question
    answered, and judged ``samples`` times. Each stage sets its exact count as it starts.
    ``speed_name`` is the answer stage's name in timings.json (``_speed_name``).
    """
    timings = load_timings(Path(config_path).parent)
    config = setup.config
    count = len(setup.questions)
    eta = Eta()

    def add(stage: str, name: str, calls: int, parallelism: int, saved_as: str) -> None:
        endpoint_concurrency = config.endpoints[config.models[name].endpoint].concurrency
        eta.add_stage(
            stage,
            saved_as,
            calls,
            prior_s=timings.get(timings_key(stage, saved_as)),
            concurrency=min(endpoint_concurrency, parallelism),
        )

    if model_name is not None:
        # Questions one at a time: one answer in flight at once.
        add(
            "answer",
            model_name,
            count,
            1 if per_question else config.parallelism.model,
            speed_name or model_name,
        )
    if judging:
        # Question by question, only one question's samples are in flight.
        add(
            "judge",
            config.judge.model,
            count * config.judge.samples,
            config.judge.samples if per_question else config.parallelism.judge,
            config.judge.model,
        )
    return eta


# --- commands ------------------------------------------------------------------


def _cmd_answer(args: argparse.Namespace) -> int:
    if args.run is not None:
        run = _open_run(args.run)
        setup = _load_setup(args, run)
        manifest = run.read_manifest()
        model_name = _model_under_test(setup.config, manifest.get("model"))
        _check_served_model(setup.config, model_name, manifest)
    else:
        setup = _load_setup(args)
        model_name = _model_under_test(setup.config, None)
        run = _create_run(args.config, setup, model_name)
        log.info("new run directory: %s", run.path)

    eta = _plan_eta(
        args.config,
        setup,
        model_name,
        judging=False,
        speed_name=_speed_name(model_name, run.read_manifest()),
    )

    async def body(pool: ClientPool) -> AnswerStats:
        return await _answer(
            config=setup.config,
            questions=setup.questions,
            run=run,
            model_name=model_name,
            reanswer_changed=args.reanswer_changed,
            reanswer_truncated=args.reanswer_truncated,
            pool=pool,
            eta=eta,
        )

    try:
        stats = asyncio.run(_with_pool(setup.config, body))
    finally:
        save_timings(Path(args.config).parent, eta)
    _print_answer(stats)
    _log_failures(run, setup.config.judge.model, setup.questions)
    print(f"Run directory: {run.path}")
    return EXIT_STAGE_ERROR if stats.errors else EXIT_OK


def _cmd_judge(args: argparse.Namespace) -> int:
    run = _open_run(args.run)
    setup = _load_setup(args, run)

    eta = _plan_eta(args.config, setup, None, judging=True)

    async def body(pool: ClientPool) -> JudgeStats:
        return await _judge(
            config=setup.config, questions=setup.questions, run=run, pool=pool, eta=eta
        )

    try:
        stats = asyncio.run(_with_pool(setup.config, body))
    finally:
        save_timings(Path(args.config).parent, eta)
    _print_judge(setup.config.judge.model, stats)
    _log_failures(run, setup.config.judge.model, setup.questions)
    print(f"Run directory: {run.path}")
    return EXIT_STAGE_ERROR if stats.errors else EXIT_OK


def _cmd_report(args: argparse.Namespace) -> int:
    run = _open_run(args.run)
    setup = _load_setup(args, run)
    _report(run, setup, args.samples)
    print(f"Run directory: {run.path}")
    return EXIT_OK


def _add_answer_stats(total: AnswerStats, part: AnswerStats) -> AnswerStats:
    return AnswerStats(
        ok=total.ok + part.ok,
        skipped=total.skipped + part.skipped,
        errors=total.errors + part.errors,
    )


def _add_judge_stats(total: JudgeStats, part: JudgeStats) -> JudgeStats:
    return JudgeStats(
        ok=total.ok + part.ok,
        skipped=total.skipped + part.skipped,
        errors=total.errors + part.errors,
        changed=total.changed + part.changed,
        json_schema_fallback=total.json_schema_fallback or part.json_schema_fallback,
        system_message_fallback=total.system_message_fallback or part.system_message_fallback,
    )


def _question_line(
    index: int, count: int, question: Question, summary: Summary, label: str, left: str
) -> str:
    """One progress line: this question's score, then the running average and standard
    deviation over every judged item so far."""
    item = next((item for item in summary.items if item.id == question.id), None)
    if item is None:
        this = "not judged"
    else:
        this = f"score {item.score:.3f}"
    if summary.score is None:
        running = "average n/a | std dev n/a"
    else:
        running = f"average {summary.score:.3f} | std dev {_num(summary.score_stdev)}"
    return (
        f"[{index}/{count}] {question.name}: {this} | {running} "
        f"({summary.judged_items} judged) [{label}] | {left}"
    )


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _cmd_run(args: argparse.Namespace) -> int:
    setup = _load_setup(args)
    model_name = _model_under_test(setup.config, None)
    run = _create_run(args.config, setup, model_name)
    print(f"Run directory: {run.path}", flush=True)
    config = setup.config
    ordered = ask_order(setup.questions)
    samples = _expected_samples(run, config, None)
    eta = _plan_eta(
        args.config,
        setup,
        model_name,
        judging=True,
        per_question=True,
        speed_name=_speed_name(model_name, run.read_manifest()),
    )
    eta.begin_run("answer")
    eta.begin_run("judge")
    # Each question reads only the records appended since the last one, not the whole run.
    answers_log = LatestRecords(run.answers_path, "id")
    verdicts_log = LatestRecords(run.judgments_path(config.judge.model), ("id", "sample"))
    judge_prompt = load_judge_prompt()
    judge_system = load_judge_system_prompt()
    info = run_info(run)

    async def body(pool: ClientPool) -> tuple[AnswerStats, JudgeStats]:
        answer_total = AnswerStats()
        judge_total = JudgeStats()
        for index, question in enumerate(ordered, 1):
            # One question at a time: answer it, judge it, then report the running numbers.
            started = time.monotonic()
            answered = await _answer(
                config=config,
                questions=[question],
                run=run,
                model_name=model_name,
                reanswer_changed=False,  # a new run has nothing to answer again
                reanswer_truncated=False,
                pool=pool,
                eta=eta,
                position=(index, len(ordered)),
            )
            eta.add_busy("answer", time.monotonic() - started)
            # Planned answers not made (already done, or failed before a call) leave the plan.
            eta.skip("answer", 1 - (answered.ok + answered.errors))

            started = time.monotonic()
            judged = await _judge(
                config=config,
                questions=[question],
                run=run,
                pool=pool,
                eta=eta,
                position=(index, len(ordered)),
            )
            eta.add_busy("judge", time.monotonic() - started)
            eta.skip("judge", config.judge.samples - (judged.ok + judged.errors))

            answer_total = _add_answer_stats(answer_total, answered)
            judge_total = _add_judge_stats(judge_total, judged)
            summary = build_summary(
                run=info,
                judge_label=config.judge.model,
                threshold=config.scoring.failure_threshold,
                questions=setup.questions,
                answers=answers_log.refresh(),
                verdicts=verdicts_log.refresh(),
                samples=samples,
                judge_prompt=judge_prompt,
                judge_system=judge_system,
            )
            print(
                _question_line(
                    index, len(ordered), question, summary, config.judge.model, eta.describe()
                ),
                flush=True,
            )
        return answer_total, judge_total

    try:
        answer_stats, judge_stats = asyncio.run(_with_pool(config, body))
    finally:
        save_timings(Path(args.config).parent, eta)
    _print_answer(answer_stats)
    _print_judge(setup.config.judge.model, judge_stats)
    _log_failures(run, setup.config.judge.model, setup.questions)
    _report(run, setup)
    print(f"Run directory: {run.path}")
    failed = answer_stats.errors or judge_stats.errors
    return EXIT_STAGE_ERROR if failed else EXIT_OK


def _cmd_compare(args: argparse.Namespace) -> int:
    runs = []
    for path in args.runs:
        summary = load_summary(path)
        runs.append((path.name or str(path), summary))
    comparison = compare_runs(runs)
    print(format_comparison(comparison), end="")
    if args.markdown is not None:
        write_markdown(args.markdown, comparison)
        log.info("comparison written to %s", args.markdown)
    return EXIT_OK


_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "answer": _cmd_answer,
    "judge": _cmd_judge,
    "report": _cmd_report,
    "run": _cmd_run,
    "compare": _cmd_compare,
}


def _configure_logging(verbose: bool) -> None:
    """Log to the current stderr. Item ids at INFO; names and text only at DEBUG (--verbose)."""
    logger = logging.getLogger("personal_llm_benchmark")
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_OK
    if args.command == "fill-ids":
        return fill_ids.main([str(p) for p in args.paths])

    _configure_logging(getattr(args, "verbose", False))
    load_dotenv_file()
    try:
        return _COMMANDS[args.command](args)
    except (UsageError, ConfigError, QuestionError) as e:
        log.error("%s", e)
        return EXIT_USAGE_ERROR
    except (ChangedJudgeError, ChangedQuestionError, CompareError, OSError, ValueError) as e:
        log.error("%s", e)
        return EXIT_STAGE_ERROR


if __name__ == "__main__":
    sys.exit(main())
