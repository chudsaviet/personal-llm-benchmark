# Personal LLM Benchmark

A benchmark that measures how well an LLM answers *your* questions: real
questions taken from your own conversations in LLM apps, not a public dataset.

## Overview

- **Language:** Python 3 (latest stable release).
- **Input data:** questions extracted from your LLM app histories, each paired
  with the answer that was given there. The answer is the reference for that
  question. The file format is described in [FORMAT.md](FORMAT.md).
- **Models under test:**
  - A local model served by **llama.cpp** through its OpenAI-compatible API.
  - Hosted models, called through their providers' APIs.
- **Judge:** any strong frontier model, called through its provider's API,
  scores each answer against its reference.

## Privacy

Personal data lives only in the `personal/` directory.
**Nothing personal or sensitive may ever be committed to this repository.**
That covers the extracted questions and answers, model outputs, judge
verdicts, logs, and any other file that could hold personal content.
`personal/` and all generated results must stay out of version control.

## How it works

1. Load the extracted question and reference-answer pairs from `personal/`.
2. Send each question to the model under test (local or hosted).
3. Give the judge the question, the reference answer and the candidate's
   answer.
4. The judge scores the candidate's answer with a floating-point (`f64`)
   number in the interval **(0.0, 1.0)**: higher is better, and neither 0.0
   nor 1.0 is ever given.
5. Combine the per-question scores into an overall score and a failure rate.

## Scoring

Each question gets a score `s_i` in `(0.0, 1.0)`.

A run reports two numbers:

- **Score:** the simple (arithmetic) average of all per-question scores. This
  is the main result.

  ```
  score = (1/N) * Σ s_i
  ```

- **Failure rate:** the share of questions that scored below the failure
  threshold `T`. The default is `T = 0.3`.

  ```
  failure_rate = |{ i : s_i < T }| / N
  ```

`N` is the number of questions.

The score shows a model's typical answer quality. The failure rate shows how
often it gets an answer badly wrong. Reporting them separately keeps a few
very low judge scores from distorting the main result.
