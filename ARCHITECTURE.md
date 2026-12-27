# Architecture

This document describes how the benchmark is built. [DESCRIPTION.md](DESCRIPTION.md)
says what it does, and [FORMAT.md](FORMAT.md) defines the question files.

## Decisions at a glance

| Topic          | Decision                                                                        |
|----------------|---------------------------------------------------------------------------------|
| Language       | Python 3, latest stable release (`requires-python` in `pyproject.toml`).        |
| Scores         | Python `float` (IEEE 754 double, `f64`), strictly between 0.0 and 1.0.          |
| Model APIs     | Chat Completions over OpenAI-compatible APIs: mainly llama.cpp, others too.     |
| Configuration  | One YAML file, `personal/config.yaml`, with CLI flags to override it.           |
| Secrets        | API keys come from environment variables, optionally loaded from `.env`.        |
| Pipeline       | Separate stages: `answer`, `judge`, `report`. `run` does all three.             |
| Results        | One directory per run under `personal/runs/`, holding JSONL files.              |
| Resume         | Each stage skips items it has already finished in that run directory.          |
| Judge output   | Structured JSON (`reasoning`, `score`) via a JSON schema.                       |
| Judge samples  | 3 judgments per answer by default, averaged. Configurable.                      |
| Prompting      | Plain chat: one user message, no system prompt unless a profile sets one.       |
| Concurrency    | `asyncio` with a semaphore per endpoint, plus retries with backoff.             |
| Reports        | Terminal summary, Markdown, HTML, and a cross-run `compare` command.            |
| Tooling        | uv, ruff, pytest. `src/` layout, `personal-llm-benchmark` command.              |

## Data flow

```
personal/questions/*.yaml
        │  load + validate (questions.py)
        ▼
   ┌──────────┐   model under test    personal/runs/<run>/answers.jsonl
   │  answer  │ ───────────────────▶
   └──────────┘
        │
        ▼
   ┌──────────┐   judge model × N     personal/runs/<run>/judgments/<judge>/verdicts.jsonl
   │  judge   │ ───────────────────▶
   └──────────┘
        │
        ▼
   ┌──────────┐                       terminal, report.md, report.html, summary.json, CSVs
   │  report  │ ───────────────────▶
   └──────────┘
```

Each stage reads only files: the question files and the output of the stage
before it. A stage can therefore be re-run on its own: the same answers can be
judged by a different judge, or the same verdicts reported again, without
calling the model under test.

## Repository layout

```
src/personal_llm_benchmark/
  __init__.py
  cli.py            argparse entry point: answer, judge, report, run, compare, fill-ids
  config.py         load and validate config.yaml, apply CLI overrides
  questions.py      load and validate question files (FORMAT.md)
  client.py         async OpenAI-compatible client: semaphore, retries, timeouts
  loops.py          detect a reply stuck in a loop while it is streamed
  answer.py         answer stage
  judge.py          judge stage: prompt, schema, validation, sampling
  scoring.py        pure functions: per-item score, overall score, failure rate, breakdowns
  store.py          run directories, JSONL append/read, manifests, resume bookkeeping
  report/
    terminal.py     console summary
    markdown.py     report.md
    html.py         self-contained report.html
    csv_export.py   items.csv and groups.csv
    compare.py      several runs side by side
  prompts/
    judge.md        judge instructions (user message), versioned with the code
    judge_system.md judge score scale (system message)
tests/
prompts/extract.md  extraction instructions for people (not loaded at runtime)
scripts/fill_ids.py kept as is; the `fill-ids` command calls the same code
```

The judge prompt ships inside the package, so it is found however the
package is installed. `prompts/extract.md` stays at the top level, because
people paste it into an LLM app by hand.

## Configuration

`personal/config.yaml` lives in `personal/`, so git ignores it with the rest of
the personal data. It holds named endpoints and models, and the defaults for
each stage:

```yaml
schema_version: 1

endpoints:
  local:
    base_url: http://localhost:8080/v1
    api_key_env: null          # llama.cpp needs no key
    concurrency: 1
  provider-a:
    base_url: https://api.provider-a.example/v1
    api_key_env: PROVIDER_A_API_KEY
    concurrency: 8
  anthropic:
    kind: anthropic            # Anthropic's Messages API; default kind: openai
    api_key_env: ANTHROPIC_API_KEY   # optional: the SDK also finds the key itself
    concurrency: 8             # base_url optional: the SDK's default

models:
  qwen-local:
    endpoint: local
    model: qwen3-32b-q4        # name sent in the request; optional for openai endpoints
    system_prompt: null        # plain chat by default
    params: {temperature: 0.7, max_tokens: 4096}
    stop_loops: true           # default: stop a reply that repeats itself without end
  big-hosted:
    endpoint: provider-a
    model: provider-a-large
    params: {temperature: 0.0, max_tokens: 4096}
  claude-judge:
    endpoint: anthropic
    model: claude-haiku-5-5
    params: {effort: low}

judge:
  model: big-hosted            # any entry from `models`; calls send that model's params
  samples: 3                   # default 3: verdicts per answer, averaged into its score

scoring:
  failure_threshold: 0.3

parallelism:
  model: 1                     # in-flight calls to the model under test
  judge: 4                     # in-flight calls to the judge

retry:
  attempts: 5
  initial_delay_s: 2
  max_delay_s: 60
  timeout_s: 4800
```

- The file is parsed with `yaml.safe_load` and validated strictly, as the
  question files are: unknown keys are an error.
- API keys are never written to the config. `api_key_env` names the
  environment variable that holds the key. At startup, `.env` in the working
  directory is loaded if present (it is already in `.gitignore`).
- CLI flags override config values for one invocation, for example
  `--model qwen-local`, `--judge big-hosted`, `--samples 5`,
  `--concurrency 4`, `--model-parallelism 2`, `--judge-parallelism 8`,
  `--tag coding`, `--limit 20`.
- The effective configuration of a run, without secrets, is saved in the run
  directory, so every result can be traced back to its settings.
- An endpoint's `kind` is `openai` (the default: OpenAI-compatible Chat
  Completions, such as llama.cpp) or `anthropic` (Anthropic's Messages API).
  An `anthropic` endpoint's `base_url` is optional and must not end in `/v1`.
  For its models, `params` work like this:
  - `effort`: `low`, `medium`, `high`, `xhigh` or `max`, sent as
    `output_config.effort`. Only `anthropic` endpoints accept it; for
    OpenAI-style servers use `reasoning_effort`.
  - `temperature`, `top_p`, `top_k` are accepted but not sent: API version
    2026-10-21, the one the SDK sends, rejects them on every model.
  - `max_tokens` defaults to 16000, as the Messages API requires one.
- A model's `model` (the name sent in the request) may be left out when its
  endpoint is of kind `openai`; the request then names `default`. A
  llama-server with one model loaded serves it whatever name a request gives,
  and the run directory still gets the served model's real name (Run
  directories). In router mode, with several models loaded, give the model's
  id or alias. `anthropic` endpoints always need `model`.
- The judge has no `params` of its own: judge calls send the `params` of the
  model `judge.model` names, with no defaults added.

## Model client

`client.py` wraps the `openai` Python SDK's `AsyncOpenAI`, pointed at each
endpoint's `base_url`. For `anthropic` endpoints, `anthropic_client.py` wraps
the `anthropic` SDK's `AsyncAnthropic` instead. It turns the same messages and
params into a Messages request: system messages become `system`, `effort` and
the judge's JSON schema go in `output_config`, and `max_tokens` defaults to
16000. A stop at `max_tokens` is reported as `length`, like Chat Completions.
Messages requests are streamed and collected into the final message, so
`retry.timeout_s` bounds each wait for data, not the whole reply. An
`overloaded_error`, `api_error` or `rate_limit_error` event inside the stream,
or a connection that breaks while reading it, is retried like a 5xx.
These two modules are the only ones that do network I/O.

- **One semaphore per endpoint**, sized by `concurrency`. A local llama.cpp
  server usually gets 1; hosted APIs get more. The answer and judge stages
  share the limit if they use the same endpoint.
- **One limit per stage** on top of that: `parallelism.model` (default 1)
  caps the answer stage's calls in flight, `parallelism.judge` (default 4)
  the judge stage's. A stage runs at most the smaller of its own limit and
  its endpoint's `concurrency`.
- **Retries** with exponential backoff and jitter on timeouts, connection
  errors, HTTP 429 and 5xx. Other 4xx errors fail at once.
- **Timeouts:** `retry.timeout_s` bounds reads, writes and the wait for a
  pooled connection. Opening a connection gets at most 10 seconds, so a
  server that is down or unreachable fails fast even with a long timeout.
- **Loops:** answers of the model under test are streamed from `openai`
  endpoints, so that a reply stuck in a loop can be stopped before it reaches
  `max_tokens`. `loops.py` checks the reasoning and the answer text, each on
  its own, every 2000 characters: a loop is one block repeated exactly, back
  to back, at least 10 times over at least 56000 characters, within the last
  64000. That is roughly 14000 tokens of prose, and more for loops of short
  tokens, so with a small `max_tokens` many loops simply run to the limit. The
  bar is deliberately high: stopping a good answer (a large zero matrix, say)
  is much worse than missing a loop. On a loop the client
  closes the connection, which makes llama-server stop generating. Loops whose
  text keeps changing (such as a rising counter) are not found. `stop_loops: false`
  on a model switches this off and asks for the whole reply at once,
  which also suits a server that cannot stream. Judge calls and `anthropic`
  endpoints are not checked. A stream that ends without a finish reason is
  retried like a broken connection.
- **Reasoning output:** when a server returns thinking text separately (such
  as llama.cpp's `reasoning_content`) or inline in `<think>` tags, the client
  splits it from the final answer. Both are stored; only the final answer is
  judged.
- Every call returns the text, the token usage, the latency and the model name
  the server echoed back. The usage is what the server reported, except for a
  reply stopped in a loop, where it is a count of streamed chunks (see answer).

## Stages

### answer

For each question, in a new random order each run (`ask_order`):

1. Build the messages: an optional system prompt from the model profile, then
   one user message holding `context` (if present), a blank line, and
   `question`.
2. Call the model under test.
3. Append one record to `answers.jsonl`.

```json
{"id": "…", "question_sha256": "…", "status": "ok", "answer": "…",
 "reasoning": "…", "usage": {"prompt_tokens": 120, "completion_tokens": 512},
 "latency_s": 14.2, "served_model": "…", "finished_at": "2026-12-19T21:15:03+01:00"}
```

`question_sha256` is a hash of the text the model was given. On error, the
record has `"status": "error"` and an error message instead of the answer.

A reply that stops because `max_tokens` ran out (`finish_reason` is `"length"`,
often with an empty answer after long reasoning) is saved as an ok record with
`"truncated": true`, as it was cut. An answer that does not fit in the token
limit is a non-answer: it is never sent to the judge, and its item score is
always 0.01. Any verdicts it already has are ignored.

A reply the client stopped because it was looping (Model client) is treated the
same way. Its record has `"looped": true` as well as `"truncated": true`. The
server never got to report its token usage, so `completion_tokens` is the number
of streamed chunks, about one per token, and `prompt_tokens` is missing. Such
replies are shorter than they would have been, so mean latency and token totals
are not comparable with runs made before loops were stopped.

### judge

For each successful, untruncated answer to the current question text, the judge is called
`samples` times. (Answers to an older question text are skipped and counted, as
`report` would not use their verdicts.) Each call sends two messages:

- a system message (`prompts/judge_system.md`) that explains the score scale,
  anchored at both ends: 1.0 is the quality of the biggest, best frontier
  model, 0.0 is random gibberish;
- a user message, the judge prompt (`prompts/judge.md`) filled in with
  `context`, `question`, the reference `answer`, `judge_notes` and the
  candidate's answer, as FORMAT.md describes. The reference is a strong guide,
  not ground truth.

The response must match this schema, requested through
`response_format: {"type": "json_schema", ...}`:

```json
{"reasoning": "string", "score": "number"}
```

- `score` must be a finite number with `0.0 < score < 1.0`. Anything else,
  or output that isn't valid JSON for the schema, counts as a failed attempt
  and is retried within the retry budget.
- If an endpoint refuses a request (HTTP 400 or 422), it may not take
  `json_schema` or the system message. The item is tried again in plainer
  forms, in this order: without the schema (asking for the same JSON in plain
  text and parsing the first JSON object in the reply), then with the scale
  at the top of the user message instead of a system message, then both. The
  first form the endpoint takes is used for the rest of the run. If every
  form is refused, the 400 had another cause (say, a too-long prompt), and the
  first error is recorded. How the scale is sent does not change
  `judge_input_sha256`.
- Each sample is one line in `verdicts.jsonl`, keyed by `(id, sample)`:

```json
{"id": "…", "sample": 0, "answer_sha256": "…", "judge_input_sha256": "…",
 "status": "ok", "score": 0.72, "reasoning": "…", "usage": {…}, "finished_at": "…"}
```

`judge_input_sha256` is a hash of the system message and the filled-in judge
prompt, so it changes when the candidate answer, `question`, `context`, the
reference `answer`, `judge_notes`, `prompts/judge.md` or
`prompts/judge_system.md` change. A verdict counts as current only
if both hashes match what they would be now. Verdicts written before
`judge_input_sha256` existed lack it and are checked on `answer_sha256` alone.

Verdicts go under `judgments/<judge-label>/`, where the label is the judge
model's config name. Judging one run with two judges keeps both sets of
verdicts side by side. `judge.json` records the judge's API model and params
(the judge model's `params`) when the run is first judged; judging
it later with another API model or other params is refused (exit 1), so one
set of verdicts never mixes two settings. Restore the settings, or delete that
`judgments/<judge-label>/` directory to judge the run again.

### report

`report` reads the answers and one set of verdicts and computes:

- **Item score:** the mean of that item's sample scores. Every sample is in
  (0, 1), so the mean is too. Only samples `0` to `samples - 1` are used,
  where `samples` is `--samples` if given, else the count the run was last
  judged with (`judge.json`), else the config's. An item counts as judged
  only when all of them have a current `ok` verdict; any other item is not
  judged. The exception is a truncated answer, which counts as judged with a
  score of 0.01 and no sample scores.
- **Score:** the mean of item scores (DESCRIPTION.md).
- **Score standard deviation:** the population standard deviation of the item
  scores, in the terminal, `report.md`, `report.html` and `summary.json`.
- **Failure rate:** the share of items whose item score is below
  `failure_threshold`.
- The same two numbers per tag and per source, plus item count, total
  tokens and latency.
- The spread between an item's samples, to show where the judge is unsure.

All scoring lives in `scoring.py` as pure functions, so it is easy to test.

Outputs:

- **Terminal:** the overall numbers, a per-tag and per-source table, and the
  lowest-scoring items by `name`.
- **`report.md`:** the same, plus each low-scoring item with its question,
  the reference, the candidate's answer and the judge's reasoning.
- **`report.html`:** one self-contained file (inline CSS and JS, no network
  requests) with a sortable, filterable table of every item that expands to
  show the full texts.
- **`summary.json`:** the numbers in machine-readable form, used by
  `compare`.
- **`items.csv`:** one row per judged item (run, model, served model,
  quantization, id, name, source, tags,
  score, sample scores, spread, tokens, latency, `truncated`: `true`
  when the answer hit the token limit or was stopped in a loop, and `looped`:
  `true` only when the client stopped the reply in a loop, so `false` in runs
  made before that existed or with `stop_loops: false`), for spreadsheets and
  plotting. `report --run DIR` rewrites an old run's file with the new column. Tags
  and sample scores are joined with `;`; an unknown latency is an empty
  cell. Like `summary.json`, it holds no question or answer text.
- **`groups.csv`:** one row for the whole run (`kind` = `all`, left out
  when nothing is judged), then one per tag (`kind` = `tag`) and per source
  (`kind` = `source`), with item count, score, failure rate, tokens and mean
  latency. Every row of both files carries the run name, the model's config
  name and the served model and quantization (empty when the server did not
  report them), so the CSVs of several runs can be concatenated.

### run

`run` does `answer`, `judge` and `report` with the same settings, one question at a
time, in a new random order each run. For each question it answers, then judges that
answer's samples, then prints one progress line: the question's score, the running average and standard
deviation over every judged item so far, the number of judged items, and the time left
for the whole run. The summary behind those running numbers is built with the same code
as `report`, so the last line matches the report. Each question reads only the records
appended since the previous one (`LatestRecords` in `store.py`), not the whole run.

Only one question is answered at a time, so answers are not in parallel across questions;
only a question's judge samples run in parallel. The time-left estimate covers the whole
run (answer and judge speeds are measured as time spent calling the model). Questions
already answered or judged leave the plan. The per-call log lines show the question's
number in the run.

### compare

`personal-llm-benchmark compare RUN [RUN ...]` reads each run's
`summary.json` and prints (and optionally writes as Markdown or HTML) the
runs side by side: overall score, failure rate, and per-tag scores. It compares only the items all runs share,
and says how many that is, so runs over different question sets aren't
compared unfairly.

## Run directories

```
personal/runs/2026-12-19T211500+0100_qwen3.8-27b_Q5_K_M/
  run.json                     manifest: config snapshot, program version, judge prompt hash,
                               question file hashes, item ids, start time, served model
  answers.jsonl
  judgments/
    big-hosted/
      judge.json               judge config snapshot, prompt hash, latest samples
      verdicts.jsonl
  summary.json
  items.csv
  groups.csv
  report.md
  report.html
```

- A new run gets a new directory named
  `<local timestamp with UTC offset>_<served model>_<quantization>`, e.g.
  `2026-12-19T211500+0100_qwen3.8-27b_Q5_K_M`. Before creating it, the program
  asks the model's endpoint `GET /v1/models` once. llama-server lists the
  loaded model there with its `id` (the `--alias` or the GGUF path) and
  `meta.ftype` (such as `Q5_K - Medium`). The served model is the file name
  without directory, `.gguf`, shard suffix (`-00001-of-00003`) and trailing
  quantization; the quantization is `meta.ftype` as GGUF file names spell it
  (`Q5_K_M`). With one model loaded, it is used whatever name the config
  sends; with several (router mode), the one whose id or alias is the config's
  `model`. `run.json` keeps them as
  `"served_model": {"id", "name", "quantization", "ftype"}`. When the endpoint
  answers but names no llama.cpp model (another kind of server), or cannot be
  asked (a warning is logged then), `served_model` is `null` and the directory
  is named `<timestamp>_<model config name>`. The name is cut to 100
  characters of ASCII letters, digits and `._+-`. `answer --run DIR` asks again
  and refuses (exit 2) when the server now serves another model name or
  quantization than the run was started with, so a run never mixes two models;
  the file's path may change. Speeds for the time-left estimate are kept in
  `timings.json` beside the config; the answer stage's under
  `answer:<model config name>@<served model>_<quantization>` when the server
  reported its model, so each model loaded has its own. All recorded times are local ISO 8601 with their UTC
  offset.
  `--run DIR` points a stage at an existing run instead.
- JSONL files are only ever appended to, one complete line per write and
  flushed at once, so a crash loses at most the request in flight.

## Resume

Running a stage again on the same run directory continues where it stopped:

- `answer` skips items that already have an `ok` record. Items whose last
  record is an `error` are tried again.
- `judge` skips `(id, sample)` pairs that already have a current `ok` verdict
  (see judge). Raising `samples` later only adds the missing samples. A stale
  verdict is judged again.
- When reading, the last record for a key wins.
- If a question's text changed since it was answered (its hash no longer
  matches), the stage stops and says so, rather than mixing old and new
  versions. `--reanswer-changed` answers those items again.
- Truncated answers, stopped loops included, are `ok` records, so `answer` skips
  them. `--reanswer-truncated` asks for them again, say after raising
  `max_tokens` or setting `stop_loops: false`. If the question changed too,
  `--reanswer-changed` is still needed. `judge` then judges the new answers.
  `run.json` keeps the settings the run was started with.
- `report` works on incomplete runs too, but shows the coverage (for example
  "182 of 200 items judged") and marks the result as incomplete. An item with
  fewer than `samples` current verdicts is not judged. If its verdicts judged
  an older judge input (question, reference, `judge_notes` or judge prompt
  changed), the terminal summary says so: judging again fixes it.

## Privacy

- Every file the program writes goes under `personal/`, which git ignores.
- Nothing is sent anywhere except the configured endpoints.
- Logs go to stderr and contain item ids, never names or question text. Names
  appear only at DEBUG, and answer and reasoning text only at DEBUG too, so they
  show only with `--verbose`. At DEBUG, answer and reasoning text is cut to its
  first 1024 characters, with a `...` line when it is longer.
- The HTML report loads nothing from the network.
- Tests use made-up data only.

## Dependencies

- `pyyaml`: question and config files.
- `openai`: the async OpenAI-compatible client.
- `anthropic`: the async Messages API client, for `anthropic` endpoints.
- `python-dotenv`: loading `.env`.

Everything else uses the standard library: `argparse`, `asyncio`, `json`,
`hashlib`, `string.Template` and `html` for the reports.

## Development and testing

- **uv** manages the environment and the lockfile (`uv.lock`, committed).
- **ruff** for linting and formatting.
- **pytest** for tests, with `pytest-asyncio`.
- Network calls are tested without a real server: the `openai` and `anthropic`
  clients get an `httpx.MockTransport` that plays the part of the endpoint,
  including slow responses, 429s, invalid judge JSON and out-of-range scores.
- `scoring.py`, `questions.py` and `config.py` get plain unit tests.
- An end-to-end test runs `personal-llm-benchmark run` against the mock endpoint on a temporary
  directory and checks the run directory it produces.

## Out of scope for now

- Multi-turn conversations: only the last question of a chat, with `context`
  summarising what came before.
- Questions with images or files.
- Native provider APIs beyond the OpenAI-compatible one.
- A cache of answers shared across runs.
