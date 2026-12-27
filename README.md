# Personal LLM Benchmark

Benchmark LLMs on your own questions, taken from your past LLM app chats.

Public benchmarks tell you how a model does on someone else's questions. This
one tells you how it does on yours.

> [!NOTE]
> This is a **vibecoded** project: it was written mostly by an AI coding
> assistant, guided and reviewed by a human. Read the code before you rely
> on it.

## Status

Early stage. The pipeline runs end to end and is covered by tests against a
fake endpoint. It has been run on real questions: 256-question subsets
answered by a 27B reasoning model on llama.cpp, judged by Claude. What those
runs taught is in [Lessons from real runs](#lessons-from-real-runs).
The design is in [DESCRIPTION.md](DESCRIPTION.md) and
[ARCHITECTURE.md](ARCHITECTURE.md); the build plan is in [PLAN.md](PLAN.md).

## Install

The project uses [uv](https://docs.astral.sh/uv/). Python 3.15 or newer is
required.

```sh
uv sync                 # create .venv and install the dependencies
uv run pytest           # run the tests
uv run ruff check .     # lint
```

## Configure

Copy your question files into `personal/questions/` (see
[FORMAT.md](FORMAT.md)). Items written with the placeholder `id: GENERATE`
(as the extraction prompt asks) get random UUIDv4 ids with:

```sh
uv run personal-llm-benchmark fill-ids
```

Describe your endpoints and models in `personal/config.yaml`. The
[architecture document](ARCHITECTURE.md#configuration) has a full example.
API keys are never written to the file: `api_key_env` names an environment
variable, and a `.env` file in the working directory is loaded if present.

## Walkthrough with llama.cpp

llama.cpp is the main target. Its server speaks the OpenAI-compatible Chat
Completions API, so the benchmark talks to it directly.

1. Start a model under test, with a context window that holds the longest
   question plus `max_tokens`:

   ```sh
   llama-server -m /path/to/model.gguf --port 8080 --ctx-size 40960
   ```

2. Point `personal/config.yaml` at it, with a hosted judge:

   ```yaml
   schema_version: 1
   endpoints:
     local:
       base_url: http://localhost:8080/v1
       api_key_env: null
       concurrency: 1
     judge-provider:
       base_url: https://api.provider-a.example/v1
       api_key_env: PROVIDER_A_API_KEY
       concurrency: 8
   models:
     qwen-local:
       endpoint: local
       params: {temperature: 0.7, max_tokens: 32768} # reasoning models think long
     big-hosted:
       endpoint: judge-provider
       model: provider-a-large
       params: {temperature: 0.0} # judge calls send the judge model's params
   judge:
     model: big-hosted
     samples: 3                   # the default: three verdicts per answer, averaged
   ```

   `qwen-local` names no `model`: a llama-server with one model loaded
   serves it whatever name a request gives. When it runs several models
   (router mode), add `model:` with the id or alias of the one to test.

   For a Claude judge, use Anthropic's Messages API (`kind: anthropic`), which
   takes an effort level:

   ```yaml
   endpoints:
     anthropic:
       kind: anthropic                  # base_url not needed
       api_key_env: ANTHROPIC_API_KEY
       concurrency: 8
   models:
     claude-judge:
       endpoint: anthropic
       model: claude-haiku-5-5
       params: {effort: high}           # low, medium, high, xhigh, max
   judge:
     model: claude-judge
   ```

   Anthropic ignores temperature: the Messages API rejects `temperature`,
   `top_p` and `top_k`, so the benchmark accepts them for an `anthropic`
   model but never sends them. Setting `temperature: 0.0` does not make a
   Claude judge deterministic; several samples are averaged instead
   (ARCHITECTURE.md, Configuration). The judge needs no `max_tokens`: it
   defaults to 16000 for `anthropic` models.

3. Run the benchmark:

   ```sh
   uv run personal-llm-benchmark run --model qwen-local
   ```

   This answers every question, judges each answer, and writes the report to
   a new directory under `personal/runs/`, named after the model and
   quantization llama-server reports (such as
   `2026-12-20T115405-0800_qwen3.8-27b_Q5_K_M`). The terminal summary shows the score
   and failure rate. `report.md` and `report.html` in that directory have the
   details. `items.csv` (one row per question) and `groups.csv` (one row per
   tag and per source) hold the numbers for spreadsheets and graphs.

4. Compare runs over the questions they share:

   ```sh
   uv run personal-llm-benchmark compare personal/runs/<run-a> personal/runs/<run-b>
   ```

Useful options: `--tag coding` to limit questions by tag, `--limit 20` to try
a few first, `--model-parallelism N` and `--judge-parallelism N` for how many
requests the model under test (default 1) and the judge (default 4) get at once
(also `parallelism: {model: 1, judge: 4}` in the config; each endpoint's
`concurrency` still caps them), and `--samples N` for how many judge verdicts
are averaged per answer (default 3, or `judge.samples` in the config; `report`
then expects as many verdicts per item as the run was last judged with).
Each stage can also run
alone (`answer`, `judge`, `report`), on a new run or on an existing one with
`--run DIR`; see `--help`. A stage on an existing run covers only that run's
items. After you edit a question, `answer --run DIR --reanswer-changed`
answers it again in that run. `answer --run DIR --reanswer-truncated` asks again
for the answers that were cut off at `max_tokens` or stopped in a loop. Run
`judge` and `report` on that run afterwards.

## Lessons from real runs

**Give the model under test enough tokens.** An answer cut off at
`max_tokens` is a non-answer. It is not sent to the judge and scores 0.01,
so it also counts as a failure. Reasoning models often spend the whole
budget thinking and return nothing. With `max_tokens: 16384`, a 27B
reasoning model ran out on 14 to 17% of 256 questions. Among the answers
that did fit, a tenth used more than 13,000 tokens. Start at 32768 or
more. After a run, count the rows of `items.csv` with `truncated` true and
`looped` false: those answers ran out of tokens. If there are more than a few,
raise `max_tokens`, raise llama-server's `--ctx-size` to match, and answer them
again with `answer --run DIR --reanswer-truncated`, then `judge` and `report`.
The score then measures the model, not the budget. `run.json` keeps the
settings the run was started with.

**Loops are stopped early.** Heavily quantized models can get stuck repeating
the same text until `max_tokens`. The benchmark watches each answer as it
is streamed and stops it once it has repeated one block at least 10 times over
at least 56000 characters. That is roughly 14000 tokens of prose, and more for
loops of short tokens, so with a small `max_tokens` many loops simply run to the
limit. The bar is deliberately high: stopping a good answer is much worse than
missing a loop. Only exact repetition is caught. A stopped answer scores 0.01,
like one that ran out of tokens, and is marked in the `looped` column of
`items.csv` (and in `truncated`): raising `max_tokens` does not help those.

- Only models on `openai` endpoints are checked. Set `stop_loops: false` on a
  model to switch this off, or if its server cannot stream.
- `looped` is true only when the benchmark stopped the reply. Runs made before
  this existed, or with `stop_loops: false`, show false even for loops, and so
  does a loop that reached `max_tokens` before it was stopped.
  `report --run DIR` rewrites an old run's `items.csv` with the new column.
- Stopping loops lowers mean latency and token totals, so do not compare those
  with runs made before it.

**Expect slow answers.** On a local GPU, a long reasoning answer can take
many minutes (3 to 4 minutes on average in these runs, more with a low
power limit). `retry.timeout_s` defaults to 4800 s per wait for data, so
slow replies are not cut off; connecting is still limited to 10 s, so a
server that is down fails fast.

**Judge with Claude through the Messages API.** Use `kind: anthropic` and set
`effort`. Anthropic ignores temperature: a `temperature`, `top_p` or `top_k`
in the judge's params is silently dropped, so it neither steadies the judge
nor changes its verdicts. Averaging samples is what steadies it. Claude
Haiku 5.5 at `effort: high` with 3 samples judges consistently: the mean spread
between an answer's 3 samples was about 0.05 on the 0 to 1 scale. It is far
cheaper than a larger judge. Judge every run you compare with the same judge
model and params. Scores from different judges are not comparable, and the
benchmark refuses to add verdicts to a run when the judge's model or params
differ from what that run's `judge.json` records.

## How it works

1. You extract questions from your LLM app histories, each with the answer
   you got there. That answer is the reference.
2. The benchmark asks each question to the model under test: a local model
   served by [llama.cpp](https://github.com/ggml-org/llama.cpp) through its
   OpenAI-compatible API, or a hosted model through its provider's API.
3. A strong frontier model acts as the judge. It compares each new answer with
   the reference and gives it a score between 0.0 (random gibberish) and 1.0
   (the quality of the biggest, best frontier model), never exactly either.
4. The run reports two numbers:
   - **Score:** the average of all per-question scores.
   - **Failure rate:** the share of questions that scored below 0.3.

See [DESCRIPTION.md](DESCRIPTION.md) for the full design.

## Bring your own questions

No questions are included. Your questions and answers go in YAML files in
the `personal/` directory, which git ignores. Keep it that way: never commit
personal data, model outputs, judge verdicts or logs to this repository, or
to a fork of it.

[FORMAT.md](FORMAT.md) describes the file format, with an example.

## Requirements

- Python 3, latest stable release.
- For local models: a running llama.cpp server.
- For hosted models and the judge: API keys for their providers.

## License

[MIT](LICENSE)
