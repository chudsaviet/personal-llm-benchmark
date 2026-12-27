import dataclasses
import os

import pytest

from personal_llm_benchmark.config import (
    DEFAULT_OPENAI_MODEL,
    Config,
    ConfigError,
    Endpoint,
    api_key_for,
    apply_overrides,
    load_config,
    load_dotenv_file,
)

VALID = """\
schema_version: 1

endpoints:
  local:
    base_url: http://localhost:8080/v1
    api_key_env: null
    concurrency: 1
  provider-a:
    base_url: https://api.provider-a.example/v1
    api_key_env: PROVIDER_A_API_KEY
    concurrency: 8

models:
  qwen-local:
    endpoint: local
    model: qwen3-32b-q4
    system_prompt: null
    params: {temperature: 0.7, max_tokens: 4096}
  big-hosted:
    endpoint: provider-a
    model: provider-a-large
    params: {max_tokens: 4096}

judge:
  model: big-hosted
  samples: 3

scoring:
  failure_threshold: 0.3

retry:
  attempts: 5
  initial_delay_s: 2
  max_delay_s: 60
  timeout_s: 600
"""

MINIMAL = """\
schema_version: 1
endpoints:
  local:
    base_url: http://localhost:8080/v1
models:
  qwen-local:
    endpoint: local
    model: qwen3
judge:
  model: qwen-local
"""


def write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def edit(old, new, text=VALID):
    assert old in text, old
    return text.replace(old, new, 1)


def test_loads_valid_config(tmp_path):
    config = load_config(write(tmp_path, VALID))

    assert isinstance(config, Config)
    assert config.endpoints["local"] == Endpoint(
        name="local", base_url="http://localhost:8080/v1", api_key_env=None, concurrency=1
    )
    assert config.endpoints["provider-a"].api_key_env == "PROVIDER_A_API_KEY"
    assert config.endpoints["provider-a"].concurrency == 8
    assert config.models["qwen-local"].endpoint == "local"
    assert config.models["qwen-local"].model == "qwen3-32b-q4"
    assert config.models["qwen-local"].system_prompt is None
    assert dict(config.models["qwen-local"].params) == {"temperature": 0.7, "max_tokens": 4096}
    assert config.models["big-hosted"].params == {"max_tokens": 4096}
    assert config.judge.model == "big-hosted"
    assert config.judge.samples == 3
    assert config.scoring.failure_threshold == 0.3
    assert config.retry.attempts == 5
    assert config.retry.initial_delay_s == 2
    assert config.retry.max_delay_s == 60
    assert config.retry.timeout_s == 600
    assert config.run.model is None


def test_minimal_config_uses_defaults(tmp_path):
    config = load_config(write(tmp_path, MINIMAL))

    assert config.judge.samples == 3
    assert config.endpoints["local"].concurrency == 1
    assert config.endpoints["local"].api_key_env is None
    assert config.models["qwen-local"].params == {}
    assert config.scoring.failure_threshold == 0.3
    assert config.parallelism.model == 1
    assert config.parallelism.judge == 4
    assert config.retry.attempts == 5


def test_config_is_frozen(tmp_path):
    config = load_config(write(tmp_path, VALID))
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.judge = None


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="config.yaml"):
        load_config(tmp_path / "config.yaml")


def test_invalid_yaml(tmp_path):
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(write(tmp_path, "schema_version: [1\n"))


def test_top_level_must_be_mapping(tmp_path):
    with pytest.raises(ConfigError, match="expected a mapping at the top level"):
        load_config(write(tmp_path, "- a\n- b\n"))


@pytest.mark.parametrize("version", ["2", "'1'", "1.0", "true"])
def test_wrong_schema_version(tmp_path, version):
    text = edit("schema_version: 1", f"schema_version: {version}")
    with pytest.raises(ConfigError, match="schema_version must be 1"):
        load_config(write(tmp_path, text))


def test_missing_required_top_level_key(tmp_path):
    text = edit("judge:\n  model: big-hosted\n  samples: 3\n", "")
    with pytest.raises(ConfigError, match="missing required key.*judge"):
        load_config(write(tmp_path, text))


def test_unknown_top_level_key(tmp_path):
    with pytest.raises(ConfigError, match="unknown key.*sampels") as info:
        load_config(write(tmp_path, edit("scoring:", "sampels: 2\nscoring:")))
    assert "config.yaml" in str(info.value)


def test_unknown_endpoint_key(tmp_path):
    text = edit("concurrency: 8", "concurrency: 8\n    api_key: sk-secret")
    with pytest.raises(ConfigError, match="endpoints.provider-a: unknown key.*api_key"):
        load_config(write(tmp_path, text))


def test_unknown_model_key(tmp_path):
    text = edit("model: provider-a-large", "model: provider-a-large\n    temprature: 0.1")
    with pytest.raises(ConfigError, match="models.big-hosted: unknown key.*temprature"):
        load_config(write(tmp_path, text))


def test_unknown_judge_and_retry_keys(tmp_path):
    with pytest.raises(ConfigError, match="judge: unknown key.*extra"):
        load_config(write(tmp_path, edit("samples: 3", "samples: 3\n  extra: 1")))
    with pytest.raises(ConfigError, match="retry: unknown key.*jitter"):
        load_config(write(tmp_path, edit("attempts: 5", "attempts: 5\n  jitter: 1")))


def test_endpoints_must_not_be_empty(tmp_path):
    text = """\
schema_version: 1
endpoints: {}
models: {}
judge: {model: x}
"""
    with pytest.raises(ConfigError, match="endpoints: must define at least one entry"):
        load_config(write(tmp_path, text))


def test_endpoint_base_url_must_be_http(tmp_path):
    text = edit("http://localhost:8080/v1", "localhost:8080/v1")
    with pytest.raises(ConfigError, match="endpoints.local: base_url must start with http"):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "'four'"])
def test_endpoint_concurrency_must_be_positive_integer(tmp_path, value):
    text = edit("concurrency: 8", f"concurrency: {value}")
    with pytest.raises(ConfigError, match="endpoints.provider-a: concurrency must be an integer"):
        load_config(write(tmp_path, text))


def test_model_endpoint_must_exist(tmp_path):
    text = edit("endpoint: provider-a", "endpoint: nowhere")
    with pytest.raises(ConfigError, match="models.big-hosted: endpoint 'nowhere' is not defined"):
        load_config(write(tmp_path, text))


def test_model_name_must_be_string(tmp_path):
    text = edit("model: provider-a-large", "model: 42")
    with pytest.raises(ConfigError, match="models.big-hosted: model must be a non-empty string"):
        load_config(write(tmp_path, text))


def test_model_params_types_checked(tmp_path):
    text = edit("params: {temperature: 0.7, max_tokens: 4096}", "params: {temperature: hot}")
    with pytest.raises(ConfigError, match="temperature must be a number >= 0"):
        load_config(write(tmp_path, text))

    text = edit("params: {temperature: 0.7, max_tokens: 4096}", "params: {max_tokens: 0}")
    with pytest.raises(ConfigError, match="max_tokens must be an integer >= 1"):
        load_config(write(tmp_path, text))


def test_unknown_param_names_pass_through(tmp_path):
    text = edit("params: {max_tokens: 4096}", "params: {max_tokens: 4096, top_p: 0.9}")
    config = load_config(write(tmp_path, text))
    assert config.models["big-hosted"].params == {"max_tokens": 4096, "top_p": 0.9}


@pytest.mark.parametrize("name", ["org/qwen", "org\\qwen", ".", ".."])
def test_model_names_must_be_usable_as_directory_names(tmp_path, name):
    text = edit("  big-hosted:\n", f"  '{name}':\n")
    text = edit("model: big-hosted\n  samples", f"model: '{name}'\n  samples", text)
    with pytest.raises(ConfigError, match="models: name .* cannot be used as a directory name"):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("key", ["model", "messages"])
def test_params_must_not_set_model_or_messages(tmp_path, key):
    text = edit("params: {max_tokens: 4096}", f"params: {{max_tokens: 4096, {key}: x}}")
    with pytest.raises(ConfigError, match=f"models.big-hosted.params: must not set {key}"):
        load_config(write(tmp_path, text))


def test_params_extra_body_must_be_mapping(tmp_path):
    text = edit("params: {max_tokens: 4096}", "params: {extra_body: [1]}")
    with pytest.raises(ConfigError, match="extra_body must be a mapping"):
        load_config(write(tmp_path, text))


def test_model_name_with_dots_inside_is_accepted(tmp_path):
    text = edit("  big-hosted:\n", "  qwen-3.5:\n")
    text = edit("model: big-hosted\n  samples", "model: qwen-3.5\n  samples", text)
    assert "qwen-3.5" in load_config(write(tmp_path, text)).models


def test_judge_model_must_exist_in_models(tmp_path):
    text = edit("model: big-hosted\n  samples", "model: ghost\n  samples")
    with pytest.raises(ConfigError, match="judge: model 'ghost' is not defined in models"):
        load_config(write(tmp_path, text))


def test_judge_model_is_required(tmp_path):
    text = edit("  model: big-hosted\n", "")
    with pytest.raises(ConfigError, match="judge: missing required key.*model"):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("value", ["0", "-2", "2.5", "true"])
def test_judge_samples_must_be_at_least_one(tmp_path, value):
    text = edit("samples: 3", f"samples: {value}")
    with pytest.raises(ConfigError, match="judge: samples must be an integer >= 1"):
        load_config(write(tmp_path, text))


def test_judge_params_are_refused_with_a_pointer_to_the_model(tmp_path):
    text = edit("  samples: 3\n", "  samples: 3\n  params: {temperature: 1.0}\n")
    with pytest.raises(ConfigError, match="judge: params moved to the judge model's entry"):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("value", ["0", "1", "1.2", "-0.1", "'0.3'"])
def test_failure_threshold_must_be_strictly_between_zero_and_one(tmp_path, value):
    text = edit("failure_threshold: 0.3", f"failure_threshold: {value}")
    with pytest.raises(ConfigError, match="failure_threshold must be a number strictly"):
        load_config(write(tmp_path, text))


def test_retry_values_are_checked(tmp_path):
    text = edit("attempts: 5", "attempts: 0")
    with pytest.raises(ConfigError, match="retry: attempts must be an integer >= 1"):
        load_config(write(tmp_path, text))

    text = edit("timeout_s: 600", "timeout_s: 0")
    with pytest.raises(ConfigError, match="retry: timeout_s must be a number > 0"):
        load_config(write(tmp_path, text))

    text = edit("max_delay_s: 60", "max_delay_s: 1")
    with pytest.raises(ConfigError, match="max_delay_s must not be less than initial_delay_s"):
        load_config(write(tmp_path, text))


def test_secrets_are_not_stored_in_config(monkeypatch, tmp_path):
    monkeypatch.setenv("PROVIDER_A_API_KEY", "made-up-secret-value")
    config = load_config(write(tmp_path, VALID))
    assert "made-up-secret-value" not in repr(config)


# --- overrides ---------------------------------------------------------------


@pytest.fixture
def config(tmp_path):
    return load_config(write(tmp_path, VALID))


def test_parallelism_section_is_read(tmp_path):
    config = load_config(write(tmp_path, MINIMAL + "parallelism:\n  model: 2\n  judge: 8\n"))
    assert (config.parallelism.model, config.parallelism.judge) == (2, 8)


def test_parallelism_defaults_fill_missing_keys(tmp_path):
    config = load_config(write(tmp_path, MINIMAL + "parallelism:\n  judge: 2\n"))
    assert (config.parallelism.model, config.parallelism.judge) == (1, 2)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("model: 0", "parallelism: model must be an integer >= 1"),
        ("judge: true", "parallelism: judge must be an integer >= 1"),
        ("answer: 2", "parallelism: unknown key"),
    ],
)
def test_bad_parallelism_is_rejected(tmp_path, body, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, MINIMAL + f"parallelism:\n  {body}\n"))


def test_parallelism_overrides(config):
    updated = apply_overrides(config, model_parallelism=3, judge_parallelism=6)
    assert (updated.parallelism.model, updated.parallelism.judge) == (3, 6)
    assert (config.parallelism.model, config.parallelism.judge) == (1, 4)
    only_judge = apply_overrides(config, judge_parallelism=2)
    assert (only_judge.parallelism.model, only_judge.parallelism.judge) == (1, 2)


def test_no_overrides_returns_equal_config(config):
    assert apply_overrides(config) == config


def test_overrides_return_new_config_and_leave_original_alone(config):
    updated = apply_overrides(
        config,
        model="big-hosted",
        judge="qwen-local",
        samples=1,
        concurrency=4,
        tag="coding",
        limit=20,
    )

    assert updated is not config
    assert updated.run.model == "big-hosted"
    assert updated.run.tag == "coding"
    assert updated.run.limit == 20
    assert updated.judge.model == "qwen-local"
    assert updated.judge.samples == 1
    assert all(endpoint.concurrency == 4 for endpoint in updated.endpoints.values())

    assert config.run.model is None
    assert config.judge.model == "big-hosted"
    assert config.judge.samples == 3
    assert config.endpoints["provider-a"].concurrency == 8


def test_override_keeps_other_fields(config):
    updated = apply_overrides(config, samples=2)
    assert updated.models == config.models
    assert updated.scoring == config.scoring
    assert updated.retry == config.retry
    assert updated.judge.model == config.judge.model


def test_run_options_are_kept_when_not_overridden(config):
    once = apply_overrides(config, model="qwen-local", tag="coding")
    twice = apply_overrides(once, limit=5)
    assert twice.run.model == "qwen-local"
    assert twice.run.tag == "coding"
    assert twice.run.limit == 5


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"model": "ghost"}, "--model: 'ghost' is not defined"),
        ({"judge": "ghost"}, "--judge: 'ghost' is not defined"),
        ({"samples": 0}, "--samples must be an integer >= 1"),
        ({"concurrency": 0}, "--concurrency must be an integer >= 1"),
        ({"tag": "  "}, "--tag must not be empty"),
        ({"limit": 0}, "--limit must be an integer >= 1"),
        ({"model_parallelism": 0}, "--model-parallelism must be an integer >= 1"),
        ({"judge_parallelism": 0}, "--judge-parallelism must be an integer >= 1"),
    ],
)
def test_bad_overrides_are_rejected(config, kwargs, message):
    with pytest.raises(ConfigError, match=message):
        apply_overrides(config, **kwargs)


# --- environment -------------------------------------------------------------


def test_api_key_is_read_from_named_variable(monkeypatch, config):
    monkeypatch.setenv("PROVIDER_A_API_KEY", "test-key-123")
    assert api_key_for(config.endpoints["provider-a"]) == "test-key-123"


def test_api_key_is_none_when_variable_unset(monkeypatch, config):
    monkeypatch.delenv("PROVIDER_A_API_KEY", raising=False)
    assert api_key_for(config.endpoints["provider-a"]) is None


def test_api_key_is_none_when_variable_empty(monkeypatch, config):
    monkeypatch.setenv("PROVIDER_A_API_KEY", "")
    assert api_key_for(config.endpoints["provider-a"]) is None


def test_api_key_is_none_without_api_key_env(config):
    assert api_key_for(config.endpoints["local"]) is None


def test_load_dotenv_file_sets_missing_variables_and_keeps_existing(monkeypatch, tmp_path):
    monkeypatch.delenv("PLB_TEST_FROM_DOTENV", raising=False)
    monkeypatch.setenv("PLB_TEST_ALREADY_SET", "from-environment")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "PLB_TEST_FROM_DOTENV=made-up-value\nPLB_TEST_ALREADY_SET=from-file\n",
        encoding="utf-8",
    )

    assert load_dotenv_file(env_file) is True
    assert os.environ["PLB_TEST_FROM_DOTENV"] == "made-up-value"
    assert os.environ["PLB_TEST_ALREADY_SET"] == "from-environment"
    monkeypatch.delenv("PLB_TEST_FROM_DOTENV")


def test_load_dotenv_file_missing_is_not_an_error(tmp_path):
    assert load_dotenv_file(tmp_path / "missing.env") is False


@pytest.mark.parametrize("value", ["'600'", "null", "[1]"])
def test_retry_number_of_wrong_type_is_a_config_error(tmp_path, value):
    text = edit("timeout_s: 600", f"timeout_s: {value}")
    with pytest.raises(ConfigError, match="retry: timeout_s must be a number > 0"):
        load_config(write(tmp_path, text))


def test_config_that_is_not_utf8_is_a_config_error(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_bytes(b"schema_version: 1\n# \xff\xfe\n")
    with pytest.raises(ConfigError, match="config.yaml"):
        load_config(path)


ANTHROPIC = VALID.replace(
    """  provider-a:
    base_url: https://api.provider-a.example/v1
""",
    """  provider-a:
    kind: anthropic
""",
)


def test_endpoint_kind_defaults_to_openai(tmp_path):
    config = load_config(write(tmp_path, VALID))
    assert config.endpoints["local"].kind == "openai"


def test_anthropic_endpoint_needs_no_base_url(tmp_path):
    config = load_config(write(tmp_path, ANTHROPIC))
    endpoint = config.endpoints["provider-a"]
    assert endpoint.kind == "anthropic"
    assert endpoint.base_url is None


def test_anthropic_base_url_must_not_end_in_v1(tmp_path):
    text = ANTHROPIC.replace(
        "    kind: anthropic\n", "    kind: anthropic\n    base_url: https://api.anthropic.com/v1\n"
    )
    with pytest.raises(ConfigError, match="must not end in /v1"):
        load_config(write(tmp_path, text))


def test_unknown_endpoint_kind_is_refused(tmp_path):
    text = ANTHROPIC.replace("kind: anthropic", "kind: gemini")
    with pytest.raises(ConfigError, match="kind must be one of openai, anthropic"):
        load_config(write(tmp_path, text))


def test_anthropic_params_may_set_effort_and_temperature(tmp_path):
    text = ANTHROPIC.replace(
        "params: {max_tokens: 4096}", "params: {effort: low, temperature: 0.5}"
    )
    params = dict(load_config(write(tmp_path, text)).models["big-hosted"].params)
    assert params == {"effort": "low", "temperature": 0.5}


def test_effort_must_be_a_known_level(tmp_path):
    text = ANTHROPIC.replace("params: {max_tokens: 4096}", "params: {effort: extreme}")
    with pytest.raises(ConfigError, match="effort must be one of low, medium, high, xhigh, max"):
        load_config(write(tmp_path, text))


def test_effort_is_refused_on_openai_endpoints(tmp_path):
    text = VALID.replace("params: {max_tokens: 4096}", "params: {effort: low}")
    with pytest.raises(ConfigError, match="use reasoning_effort"):
        load_config(write(tmp_path, text))


def test_model_name_is_optional_for_openai_endpoints(tmp_path):
    text = MINIMAL.replace("    model: qwen3\n", "")
    config = load_config(write(tmp_path, text))
    assert config.models["qwen-local"].model == DEFAULT_OPENAI_MODEL


def test_model_name_is_required_for_anthropic_endpoints(tmp_path):
    text = ANTHROPIC.replace("    model: provider-a-large\n", "")
    with pytest.raises(ConfigError, match="models.big-hosted: model is required for anthropic"):
        load_config(write(tmp_path, text))


def test_empty_model_name_is_still_refused(tmp_path):
    text = MINIMAL.replace("model: qwen3", "model: ''")
    with pytest.raises(ConfigError, match="model must be a non-empty string"):
        load_config(write(tmp_path, text))


def test_stop_loops_is_on_by_default_and_can_be_switched_off(tmp_path):
    old = "params: {temperature: 0.7, max_tokens: 4096}"
    config = load_config(write(tmp_path, edit(old, f"{old}\n    stop_loops: false")))
    assert config.models["qwen-local"].stop_loops is False
    assert config.models["big-hosted"].stop_loops is True

    with pytest.raises(ConfigError, match="stop_loops must be true or false"):
        load_config(write(tmp_path, edit(old, f"{old}\n    stop_loops: 1")))
