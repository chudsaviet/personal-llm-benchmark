"""Load and strictly validate personal/config.yaml (ARCHITECTURE.md, Configuration).

API keys are never stored here. `api_key_env` names the environment variable
that holds the key, and `api_key_for` reads it.
"""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

SCHEMA_VERSION = 1
DEFAULT_CONFIG_PATH = Path("personal/config.yaml")
DEFAULT_DOTENV_PATH = Path(".env")


class ConfigError(Exception):
    """The configuration is invalid. The message names the file and the key."""


# The API an endpoint speaks: OpenAI-compatible Chat Completions, or Anthropic's
# Messages API.
ENDPOINT_KINDS = ("openai", "anthropic")
# The model name sent when an openai endpoint's model leaves `model` out. A
# llama-server with one model loaded serves it whatever name a request gives.
DEFAULT_OPENAI_MODEL = "default"
# Values of `effort` in an anthropic endpoint's params (output_config.effort).
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class Endpoint:
    name: str
    # None only for kind "anthropic": the SDK's default (or ANTHROPIC_BASE_URL).
    base_url: str | None
    api_key_env: str | None = None
    concurrency: int = 1
    kind: str = "openai"


@dataclass(frozen=True)
class Model:
    name: str
    endpoint: str
    model: str
    system_prompt: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    # Under test, stop a reply that repeats itself without end (openai endpoints only).
    stop_loops: bool = True


# Verdicts per answer; an item's score is their mean.
DEFAULT_JUDGE_SAMPLES = 3


@dataclass(frozen=True)
class Judge:
    """Judge calls send the judge model's own `params` (in `models`)."""

    model: str
    samples: int = DEFAULT_JUDGE_SAMPLES


@dataclass(frozen=True)
class Scoring:
    failure_threshold: float = 0.3


@dataclass(frozen=True)
class Parallelism:
    """Calls each stage keeps in flight, on top of each endpoint's `concurrency`."""

    model: int = 1  # model under test (answer stage)
    judge: int = 4  # judge stage


@dataclass(frozen=True)
class Retry:
    attempts: int = 5
    initial_delay_s: float = 2
    max_delay_s: float = 60
    timeout_s: float = 4800


@dataclass(frozen=True)
class RunOptions:
    """Per-invocation selections set by CLI flags. Not read from the file."""

    model: str | None = None  # model under test, a name in `models`
    tag: str | None = None
    limit: int | None = None


@dataclass(frozen=True)
class Config:
    endpoints: Mapping[str, Endpoint]
    models: Mapping[str, Model]
    judge: Judge
    scoring: Scoring = Scoring()
    retry: Retry = Retry()
    parallelism: Parallelism = Parallelism()
    run: RunOptions = RunOptions()


# --- loading -----------------------------------------------------------------


def load_config(path: str | os.PathLike = DEFAULT_CONFIG_PATH) -> Config:
    path = Path(path)
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"{path}: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e

    if not isinstance(document, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    _check_fields(
        path,
        "top level",
        document,
        required=("schema_version", "endpoints", "models", "judge"),
        optional=("scoring", "retry", "parallelism"),
    )
    if type(document["schema_version"]) is not int or document["schema_version"] != SCHEMA_VERSION:
        _fail(path, "top level", f"schema_version must be {SCHEMA_VERSION}")

    endpoints = _parse_endpoints(path, document["endpoints"])
    models = _parse_models(path, document["models"], endpoints)
    judge = _parse_judge(path, document["judge"], models)
    scoring = _parse_scoring(path, document.get("scoring"))
    retry = _parse_retry(path, document.get("retry"))
    parallelism = _parse_parallelism(path, document.get("parallelism"))
    return Config(
        endpoints=endpoints,
        models=models,
        judge=judge,
        scoring=scoring,
        retry=retry,
        parallelism=parallelism,
    )


def _parse_endpoints(path: Path, value: Any) -> dict[str, Endpoint]:
    mapping = _named_mapping(path, "endpoints", value)
    endpoints = {}
    for name, raw in mapping.items():
        where = f"endpoints.{name}"
        body = _mapping(path, where, raw)
        _check_fields(
            path,
            where,
            body,
            required=(),
            optional=("kind", "base_url", "api_key_env", "concurrency"),
        )
        kind = _optional_string(path, where, body, "kind") or "openai"
        if kind not in ENDPOINT_KINDS:
            _fail(path, where, f"kind must be one of {', '.join(ENDPOINT_KINDS)}")
        if kind == "openai" or "base_url" in body:
            base_url = _string(path, where, body, "base_url")
            if not base_url.startswith(("http://", "https://")):
                _fail(path, where, "base_url must start with http:// or https://")
            if kind == "anthropic" and base_url.rstrip("/").endswith("/v1"):
                # The SDK adds /v1/messages itself.
                _fail(path, where, "base_url of an anthropic endpoint must not end in /v1")
        else:
            base_url = None
        api_key_env = _optional_string(path, where, body, "api_key_env")
        endpoints[name] = Endpoint(
            name=name,
            base_url=base_url,
            api_key_env=api_key_env,
            concurrency=_integer(path, where, body, "concurrency", default=1, minimum=1),
            kind=kind,
        )
    return endpoints


def _parse_models(path: Path, value: Any, endpoints: Mapping[str, Endpoint]) -> dict[str, Model]:
    mapping = _named_mapping(path, "models", value, path_safe=True)
    models = {}
    for name, raw in mapping.items():
        where = f"models.{name}"
        body = _mapping(path, where, raw)
        _check_fields(
            path,
            where,
            body,
            required=("endpoint",),
            optional=("model", "system_prompt", "params", "stop_loops"),
        )
        endpoint = _string(path, where, body, "endpoint")
        if endpoint not in endpoints:
            _fail(path, where, f"endpoint {endpoint!r} is not defined in endpoints")
        kind = endpoints[endpoint].kind
        if "model" in body:
            model = _string(path, where, body, "model")
        elif kind == "openai":
            # Enough for a llama-server with one model loaded (router mode needs a name).
            model = DEFAULT_OPENAI_MODEL
        else:
            _fail(path, where, f"model is required for {kind} endpoints")
        stop_loops = body.get("stop_loops", True)
        if not isinstance(stop_loops, bool):
            _fail(path, where, "stop_loops must be true or false")
        models[name] = Model(
            name=name,
            endpoint=endpoint,
            model=model,
            system_prompt=_optional_string(path, where, body, "system_prompt"),
            params=_params(path, where, body.get("params"), kind),
            stop_loops=stop_loops,
        )
    return models


def _parse_judge(path: Path, value: Any, models: Mapping[str, Model]) -> Judge:
    where = "judge"
    body = _mapping(path, where, value)
    if "params" in body:
        _fail(path, where, "params moved to the judge model's entry in models (its params)")
    _check_fields(path, where, body, required=("model",), optional=("samples",))
    model = _string(path, where, body, "model")
    if model not in models:
        _fail(path, where, f"model {model!r} is not defined in models")
    return Judge(
        model=model,
        samples=_integer(path, where, body, "samples", default=DEFAULT_JUDGE_SAMPLES, minimum=1),
    )


def _parse_scoring(path: Path, value: Any) -> Scoring:
    where = "scoring"
    if value is None:
        return Scoring()
    body = _mapping(path, where, value)
    _check_fields(path, where, body, required=(), optional=("failure_threshold",))
    threshold = body.get("failure_threshold", 0.3)
    if not _is_number(threshold) or not 0 < threshold < 1:
        _fail(path, where, "failure_threshold must be a number strictly between 0 and 1")
    return Scoring(failure_threshold=float(threshold))


def _parse_retry(path: Path, value: Any) -> Retry:
    where = "retry"
    if value is None:
        return Retry()
    body = _mapping(path, where, value)
    _check_fields(
        path,
        where,
        body,
        required=(),
        optional=("attempts", "initial_delay_s", "max_delay_s", "timeout_s"),
    )
    defaults = Retry()
    retry = Retry(
        attempts=_integer(path, where, body, "attempts", defaults.attempts, minimum=1),
        initial_delay_s=_number(
            path, where, body, "initial_delay_s", defaults.initial_delay_s, minimum=0
        ),
        max_delay_s=_number(path, where, body, "max_delay_s", defaults.max_delay_s, minimum=0),
        timeout_s=_number(
            path, where, body, "timeout_s", defaults.timeout_s, minimum=0, exclusive=True
        ),
    )
    if retry.max_delay_s < retry.initial_delay_s:
        _fail(path, where, "max_delay_s must not be less than initial_delay_s")
    return retry


def _parse_parallelism(path: Path, value: Any) -> Parallelism:
    where = "parallelism"
    if value is None:
        return Parallelism()
    body = _mapping(path, where, value)
    _check_fields(path, where, body, required=(), optional=("model", "judge"))
    defaults = Parallelism()
    return Parallelism(
        model=_integer(path, where, body, "model", defaults.model, minimum=1),
        judge=_integer(path, where, body, "judge", defaults.judge, minimum=1),
    )


def _params(path: Path, where: str, value: Any, kind: str = "openai") -> dict[str, Any]:
    """Validate a `params` mapping. Unknown parameter names pass through to the API.

    Names the client's SDK does not take as keywords are sent in the request body
    (via ``extra_body``), so server-specific settings such as llama.cpp's ``top_k``
    work. ``effort`` is only for endpoints of kind ``anthropic``.
    """
    if value is None:
        return {}
    body = _mapping(path, f"{where}.params", value)
    reserved = sorted(key for key in ("model", "messages") if key in body)
    if reserved:
        _fail(path, f"{where}.params", f"must not set {', '.join(reserved)}")
    if "extra_body" in body and not isinstance(body["extra_body"], dict):
        _fail(path, f"{where}.params", "extra_body must be a mapping")
    if "temperature" in body:
        temperature = body["temperature"]
        if not _is_number(temperature) or temperature < 0:
            _fail(path, f"{where}.params", "temperature must be a number >= 0")
    if "max_tokens" in body and (
        isinstance(body["max_tokens"], bool)
        or not isinstance(body["max_tokens"], int)
        or body["max_tokens"] < 1
    ):
        _fail(path, f"{where}.params", "max_tokens must be an integer >= 1")
    if "effort" in body:
        if kind != "anthropic":
            _fail(
                path,
                f"{where}.params",
                "effort is for anthropic endpoints; use reasoning_effort for OpenAI-style ones",
            )
        if body["effort"] not in EFFORT_LEVELS:
            _fail(path, f"{where}.params", f"effort must be one of {', '.join(EFFORT_LEVELS)}")
    return dict(body)


# --- helpers -----------------------------------------------------------------


def _fail(path: Path, where: str, message: str) -> None:
    raise ConfigError(f"{path}: {where}: {message}")


def _check_fields(
    path: Path,
    where: str,
    mapping: Mapping[Any, Any],
    required: tuple[str, ...],
    optional: tuple[str, ...],
) -> None:
    unknown = sorted(str(key) for key in mapping if key not in required and key not in optional)
    if unknown:
        _fail(path, where, f"unknown key(s): {', '.join(unknown)}")
    missing = [key for key in required if key not in mapping]
    if missing:
        _fail(path, where, f"missing required key(s): {', '.join(missing)}")


def _mapping(path: Path, where: str, value: Any) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        _fail(path, where, "expected a mapping")
    return value


def _named_mapping(
    path: Path, where: str, value: Any, *, path_safe: bool = False
) -> Mapping[str, Any]:
    """A non-empty mapping keyed by names. ``path_safe`` names become directory names
    (run directories, judge labels), so they must not hold a path separator or be
    ``.`` or ``..``."""
    body = _mapping(path, where, value)
    if not body:
        _fail(path, where, "must define at least one entry")
    for name in body:
        if not isinstance(name, str) or not name.strip():
            _fail(path, where, f"names must be non-empty strings, got {name!r}")
        if path_safe and ("/" in name or "\\" in name or name in (".", "..")):
            _fail(
                path,
                where,
                f"name {name!r} cannot be used as a directory name "
                "(no '/' or '\\', not '.' or '..')",
            )
    return body


def _string(path: Path, where: str, body: Mapping[str, Any], key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip():
        _fail(path, where, f"{key} must be a non-empty string")
    return value


def _optional_string(path: Path, where: str, body: Mapping[str, Any], key: str) -> str | None:
    if body.get(key) is None:
        return None
    return _string(path, where, body, key)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _integer(
    path: Path,
    where: str,
    body: Mapping[str, Any],
    key: str,
    default: int | None = None,
    minimum: int = 0,
) -> int:
    value = body.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _fail(path, where, f"{key} must be an integer >= {minimum}")
    return value


def _number(
    path: Path,
    where: str,
    body: Mapping[str, Any],
    key: str,
    default: float,
    minimum: float,
    exclusive: bool = False,
) -> float:
    value = body.get(key, default)
    if not _is_number(value) or (value <= minimum if exclusive else value < minimum):
        bound = f"> {minimum}" if exclusive else f">= {minimum}"
        _fail(path, where, f"{key} must be a number {bound}")
    return float(value)


# --- overrides and environment ----------------------------------------------


def apply_overrides(
    config: Config,
    model: str | None = None,
    judge: str | None = None,
    samples: int | None = None,
    concurrency: int | None = None,
    tag: str | None = None,
    limit: int | None = None,
    model_parallelism: int | None = None,
    judge_parallelism: int | None = None,
) -> Config:
    """Return a new config with CLI overrides applied. The input is not changed.

    - `model`: the model under test, stored in `config.run.model`.
    - `judge`: replaces `config.judge.model`; must name a model in `models`.
    - `samples`: replaces `config.judge.samples`.
    - `concurrency`: replaces `concurrency` of *every* endpoint. Choice: the
      flag is a per-invocation cap for the whole run, so it is not limited to
      the endpoint of one model.
    - `tag`, `limit`: stored in `config.run` for the question selection.
    - `model_parallelism`, `judge_parallelism`: replace `config.parallelism`.

    Raises ConfigError for unknown names or out-of-range values.
    """
    if model is not None and model not in config.models:
        raise ConfigError(f"--model: {model!r} is not defined in models")
    if judge is not None and judge not in config.models:
        raise ConfigError(f"--judge: {judge!r} is not defined in models")
    if samples is not None and (isinstance(samples, bool) or samples < 1):
        raise ConfigError("--samples must be an integer >= 1")
    if concurrency is not None and (isinstance(concurrency, bool) or concurrency < 1):
        raise ConfigError("--concurrency must be an integer >= 1")
    for flag, value in (
        ("--model-parallelism", model_parallelism),
        ("--judge-parallelism", judge_parallelism),
    ):
        if value is not None and (isinstance(value, bool) or value < 1):
            raise ConfigError(f"{flag} must be an integer >= 1")
    if tag is not None and not tag.strip():
        raise ConfigError("--tag must not be empty")
    if limit is not None and (isinstance(limit, bool) or limit < 1):
        raise ConfigError("--limit must be an integer >= 1")

    endpoints = config.endpoints
    if concurrency is not None:
        endpoints = {
            name: replace(endpoint, concurrency=concurrency)
            for name, endpoint in config.endpoints.items()
        }

    judge_config = config.judge
    if judge is not None:
        judge_config = replace(judge_config, model=judge)
    if samples is not None:
        judge_config = replace(judge_config, samples=samples)

    parallelism = replace(
        config.parallelism,
        model=config.parallelism.model if model_parallelism is None else model_parallelism,
        judge=config.parallelism.judge if judge_parallelism is None else judge_parallelism,
    )

    run = replace(
        config.run,
        model=config.run.model if model is None else model,
        tag=config.run.tag if tag is None else tag,
        limit=config.run.limit if limit is None else limit,
    )
    return replace(
        config, endpoints=endpoints, judge=judge_config, parallelism=parallelism, run=run
    )


def load_dotenv_file(path: str | os.PathLike = DEFAULT_DOTENV_PATH) -> bool:
    """Load `path` into the environment if it exists. Returns whether it was found.

    Variables already set in the environment are not overridden.
    """
    path = Path(path)
    if not path.is_file():
        return False
    load_dotenv(path, override=False)
    return True


def api_key_for(endpoint: Endpoint) -> str | None:
    """The API key named by the endpoint's `api_key_env`, or None if unset."""
    if endpoint.api_key_env is None:
        return None
    return os.environ.get(endpoint.api_key_env) or None
