# Question file format

The questions and reference answers extracted from LLM app chats are stored
as YAML files. This file describes that format. The example below is made
up; real question files live only in `personal/` and are never committed.

## Files

- One YAML file per source (an LLM app, or one export from it):
  `personal/questions/<source>.yaml`, for example
  `personal/questions/example-app.yaml`.
- The benchmark loads every `*.yaml` file in `personal/questions/`.
- Files are read with a safe YAML loader (`yaml.safe_load`).

## Structure

Each file is a mapping with these top-level fields:

| Field            | Required | Type    | Meaning                                              |
|------------------|----------|---------|------------------------------------------------------|
| `schema_version` | yes      | integer | Format version. Currently `1`.                       |
| `source`         | yes      | string  | Name of the LLM app the items came from.             |
| `items`          | yes      | list    | The questions, each a mapping as described below.    |

Each entry in `items` has these fields:

| Field          | Required | Type            | Meaning                                                                                  |
|----------------|----------|-----------------|------------------------------------------------------------------------------------------|
| `id`           | yes      | string          | UUIDv4 in lowercase canonical form. Unique across all files.                             |
| `name`         | yes      | string          | Short human-readable name, so people can find their way around results.                  |
| `question`     | yes      | string          | The question exactly as the model under test will get it.                                |
| `answer`       | yes      | string          | The reference answer from the original chat.                                             |
| `context`      | no       | string          | Free-text summary of what came before the question in the original chat.                 |
| `date`         | no       | string          | Date of the original chat, ISO 8601 (`YYYY-MM-DD`). Quote it, so YAML keeps it a string. |
| `tags`         | no       | list of strings | Categories, such as `cooking` or `coding`. Lowercase. Used for per-tag scores.           |
| `answer_model` | no       | string          | The model that produced the reference answer, if the app showed it.                      |
| `judge_notes`  | no       | string          | Guidance for the judge on this item, such as what matters most in a good answer.         |

Unknown fields are an error, so typos are caught instead of silently ignored.

Use YAML block scalars (`|`) for multi-line text, so it stays readable.

## Example

```yaml
schema_version: 1
source: example-app
items:
  - id: 9b1c6f4e-2d7a-4c3e-8f51-0a6d2e7b4c19
    name: Runny sourdough starter
    date: "2025-03-14"
    tags: [cooking]
    answer_model: example-model-large
    context: |
      The user started a sourdough starter a week ago with whole wheat flour,
      feeding it once a day.
    question: |
      My starter is very runny and smells like acetone. What am I doing wrong?
    answer: |
      An acetone smell usually means the starter is hungry. Feed it twice a
      day, and use a little less water so it gets thicker...
    judge_notes: |
      A good answer explains that the smell means underfeeding and suggests
      feeding more often. Exact ratios don't matter.

  - id: 4e8a2b7d-91c3-4f0a-b6d5-3c2e1f9a7b80
    name: Python list deduplication
    tags: [coding, python]
    question: |
      How do I remove duplicates from a Python list but keep the order?
    answer: |
      Use dict.fromkeys: list(dict.fromkeys(items)). Dicts keep insertion
      order, so the first occurrence of each value wins.
```

## How the fields are used

- **Model under test** gets `context` (if present) followed by `question`.
  It never sees `answer`, `judge_notes` or the other metadata.
- **Judge** gets `context`, `question`, the reference `answer`, the model's
  answer and `judge_notes`. The reference is a strong guide, not ground
  truth: an answer that differs from it but is also correct and helpful can
  still score high.
- **Reports** use `id` to identify items, `name` to show them to people, and
  `tags` and `source` to break scores down.
