# Instructions: extract benchmark questions from LLM app exports

You are given chat history exported from an LLM app. Turn it into benchmark
items: questions the user asked, each with the answer the app gave. Write the
items as a YAML file in the format described below.

The user will tell you the name of the source app. If they don't, ask.

## Input

The export can be in any format: JSON, HTML, Markdown or plain text. Work out
from its structure which messages are from the user, which are from the
assistant, which conversation each belongs to, and when it was sent. Ignore
system messages, tool calls and app metadata, except to fill in the fields
below.

If the export is too large to process at once, work through it one
conversation at a time and append the items to the same `items` list.

## Which questions to take

Take a user message as an item when all of these hold:

- It asks for something: an answer, an explanation, advice, code, a piece of
  writing or a decision.
- The assistant's reply actually answers it.
- It can be answered from text alone. Skip messages that depend on an
  attached file, image, audio or web page whose content isn't in the export.
- The answer doesn't depend on fresh information, such as today's news,
  prices or weather. If it partly does, take it only if the rest of the
  question still makes a fair test, and say so in `judge_notes`.

Skip:

- Greetings, thanks, "continue", "shorter please" and other messages that
  don't ask a new question on their own.
- Replies where the assistant refused, failed, or asked a clarifying question
  instead of answering.
- Exact or near-exact duplicates. Keep the one with the best answer.

When the user later says the answer was wrong and the assistant corrects it,
use the corrected answer as `answer` and the original question as
`question`. If the conversation never reached a good answer, skip the item.

## Follow-up questions

Many questions depend on what was said earlier in the conversation. Keep the
question as it was asked, and put what the model needs to know in `context`:
a short, factual summary of the earlier conversation, written in the third
person ("The user is planning...", "Earlier, the assistant suggested...").
Include only what's needed to understand and answer the question. If the
question can't be made understandable this way, skip it.

## Sensitive data

These questions will later be sent to hosted model APIs and to a judge model.

- Remove secrets everywhere: passwords, API keys, tokens, private keys,
  card and bank numbers, ID document numbers. Replace each one with a
  placeholder such as `<API_KEY>`.
- Where a personal detail isn't needed to answer the question, such as a full
  name, street address, phone number or email address, replace it with a
  generic placeholder like `<NAME>` or `<ADDRESS>`. Keep details the question
  depends on, in generalized form where possible ("a city in Germany"
  instead of the street address).
- Apply the same replacements in `question`, `answer`, `context` and
  `judge_notes`, so they stay consistent.

Make no other changes to the question or the answer.

## Fields

Fill in each item as follows.

- `id`: a random UUIDv4 in lowercase canonical form. Generate it with a real
  UUID generator, such as Python's `uuid.uuid4()`, if you can run code. Never
  make one up. If you can't run code, write `id: GENERATE` and the IDs will
  be filled in afterwards.
- `name`: a short name for the question, at most six words, so a person can
  recognize it in a list. For example "Runny sourdough starter".
- `question`: the user's message, verbatim apart from the sensitive-data
  replacements.
- `answer`: the assistant's reply, verbatim apart from the sensitive-data
  replacements. Keep its Markdown formatting and code blocks.
- `context`: only for follow-up questions, as described above. Omit it
  otherwise.
- `date`: the date the question was asked, as `"YYYY-MM-DD"` in quotes. Omit
  it if the export doesn't show it.
- `tags`: one to three lowercase tags describing the topic, such as `cooking`,
  `coding`, `python`, `health`, `travel`, `writing`. Reuse the same tags
  across items instead of inventing near-synonyms.
- `answer_model`: the name of the model that wrote the answer, exactly as the
  export shows it. Omit it if the export doesn't show it.
- `judge_notes`: guidance for a judge that will compare a new answer with the
  reference. Write it when it's clear what makes an answer good or bad, such
  as "the exact dosage matters" or "any working approach is fine; style
  doesn't matter". Omit it when there's nothing useful to say.

## Output

Output one YAML document and nothing else:

```yaml
schema_version: 1
source: <source app name>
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
```

Rules for the YAML:

- Use block scalars (`|`) for `question`, `answer`, `context` and
  `judge_notes`, indented consistently, so multi-line text and code survive
  unchanged.
- Use only the fields listed above.
- Make sure the result parses as valid YAML.

After the YAML, nothing else: no summary or commentary.
