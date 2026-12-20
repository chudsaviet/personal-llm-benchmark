# Implementation plan

Builds what ARCHITECTURE.md describes, in small steps. Each step ends with passing tests and its own commit.

## 1. Project skeleton
- Switch to uv: lockfile, `src/personal_llm_benchmark/`, `personal-llm-benchmark` console command.
- Add ruff and pytest (with pytest-asyncio) and their config in `pyproject.toml`.
- Add the `openai` and `python-dotenv` dependencies.

## 2. Inputs
- `questions.py`: load and strictly validate question files per FORMAT.md (unknown fields, duplicate or bad ids).
- `config.py`: load and validate `personal/config.yaml`, read `.env`, apply CLI overrides.
- Move the `fill_ids.py` logic into the package as the `fill-ids` command; keep the script as a thin wrapper.

## 3. Client and storage
- `client.py`: AsyncOpenAI per endpoint, a semaphore for each, retries with backoff, splitting out reasoning text.
- `store.py`: run directories, `run.json` manifest, append-only JSONL, last-record-wins reading for resume.
- Test helper: a mock OpenAI-compatible endpoint built on `httpx.MockTransport`.

## 4. answer stage
- Build messages, call the model, write `answers.jsonl`, skip finished items, retry errors.
- Detect changed questions by hash; add `--reanswer-changed`.

## 5. judge stage
- Write `prompts/judge.md` and the JSON schema; check every score is in (0, 1).
- Fall back to parsing plain-text JSON; take N samples; write `judgments/<judge>/verdicts.jsonl`.

## 6. Scoring and reports
- `scoring.py`: item mean, overall score, failure rate, per-tag and per-source numbers, sample spread, coverage.
- Terminal summary, `summary.json`, `report.md`, a self-contained `report.html`.

## 7. run and compare
- `run` does all three stages; `compare` puts runs side by side over the items they share.
- End-to-end test of `run` against the mock endpoint in a temporary directory.

## 8. Docs
- Update README: install, configure, a walkthrough with llama.cpp, remove "no code yet".
- Try it once on real questions in `personal/` with a local model.
