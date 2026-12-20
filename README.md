# Personal LLM Benchmark

Benchmark LLMs on your own questions, taken from your past LLM app chats.

Public benchmarks tell you how a model does on someone else's questions. This
one tells you how it does on yours.

> [!NOTE]
> This is a **vibecoded** project: it was written mostly by an AI coding
> assistant, guided and reviewed by a human. Read the code before you rely
> on it.

## Status

Early stage. There's no code yet, only the design in
[DESCRIPTION.md](DESCRIPTION.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

## How it works

1. You extract questions from your LLM app histories, each with the answer
   you got there. That answer is the reference.
2. The benchmark asks each question to the model under test: a local model
   served by [llama.cpp](https://github.com/ggml-org/llama.cpp) through its
   OpenAI-compatible API, or a hosted model through its provider's API.
3. A strong frontier model acts as the judge. It compares each new answer with
   the reference and gives it a score between 0.0 and 1.0, never exactly
   either.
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
