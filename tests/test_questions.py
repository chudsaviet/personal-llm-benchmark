import pytest

from personal_llm_benchmark.questions import Question, QuestionError, load_questions

ID_A = "9b1c6f4e-2d7a-4c3e-8f51-0a6d2e7b4c19"
ID_B = "4e8a2b7d-91c3-4f0a-b6d5-3c2e1f9a7b80"

VALID = f"""\
schema_version: 1
source: example-app
items:
  - id: {ID_A}
    name: Runny starter
    date: "2025-03-14"
    tags: [cooking]
    answer_model: example-model-large
    context: |
      The user started a starter a week ago.
    question: |
      My starter is runny. What is wrong?
    answer: |
      It is probably underfed.
    judge_notes: Feeding more often matters most.
  - id: {ID_B}
    name: List dedup
    tags: [coding, python]
    question: How do I dedupe a list?
    answer: Use dict.fromkeys.
"""


def write(directory, text, name="example-app.yaml"):
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def with_item_field(extra):
    """VALID with `extra` lines added under the first item."""
    return VALID.replace("    name: Runny starter\n", f"    name: Runny starter\n{extra}")


def test_loads_valid_directory(tmp_path):
    write(tmp_path, VALID)
    questions = load_questions(tmp_path)

    assert len(questions) == 2
    first, second = questions
    assert isinstance(first, Question)
    assert first.source == "example-app"
    assert first.file == tmp_path / "example-app.yaml"
    assert first.id == ID_A
    assert first.name == "Runny starter"
    assert first.date == "2025-03-14"
    assert first.tags == ("cooking",)
    assert first.answer_model == "example-model-large"
    assert first.context == "The user started a starter a week ago.\n"
    assert first.judge_notes == "Feeding more often matters most."
    assert second.id == ID_B
    assert second.context is None
    assert second.date is None
    assert second.tags == ("coding", "python")
    assert second.answer_model is None
    assert second.judge_notes is None


def test_question_is_frozen(tmp_path):
    write(tmp_path, VALID)
    question = load_questions(tmp_path)[0]
    with pytest.raises(AttributeError):
        question.name = "changed"


def test_loads_every_yaml_file_in_directory_sorted_and_ignores_others(tmp_path):
    write(tmp_path, VALID, name="b-app.yaml")
    write(
        tmp_path,
        VALID.replace(ID_A, "1c2d3e4f-0000-4000-8000-000000000001").replace(
            ID_B, "1c2d3e4f-0000-4000-8000-000000000002"
        ),
        name="a-app.yaml",
    )
    (tmp_path / "notes.txt").write_text("not yaml", encoding="utf-8")

    questions = load_questions(tmp_path)
    assert [q.file.name for q in questions] == ["a-app.yaml"] * 2 + ["b-app.yaml"] * 2


def test_accepts_explicit_file_list(tmp_path):
    path = write(tmp_path, VALID)
    assert len(load_questions([path])) == 2
    assert len(load_questions(str(path))) == 2


def test_missing_path_is_an_error(tmp_path):
    with pytest.raises(QuestionError, match="no such file or directory"):
        load_questions(tmp_path / "missing")


def test_empty_items_list_is_valid(tmp_path):
    write(tmp_path, "schema_version: 1\nsource: x\nitems: []\n")
    assert load_questions(tmp_path) == []


def test_invalid_yaml_names_file(tmp_path):
    write(tmp_path, "schema_version: [1\n")
    with pytest.raises(QuestionError, match="invalid YAML") as info:
        load_questions(tmp_path)
    assert "example-app.yaml" in str(info.value)


def test_top_level_must_be_mapping(tmp_path):
    write(tmp_path, "- just\n- a list\n")
    with pytest.raises(QuestionError, match="expected a mapping at the top level"):
        load_questions(tmp_path)


@pytest.mark.parametrize("version", ["2", "1.0", "'1'", "true"])
def test_wrong_schema_version(tmp_path, version):
    write(tmp_path, VALID.replace("schema_version: 1", f"schema_version: {version}"))
    with pytest.raises(QuestionError, match="schema_version must be 1"):
        load_questions(tmp_path)


def test_unknown_top_level_field(tmp_path):
    write(tmp_path, VALID.replace("source:", "sorce:"))
    with pytest.raises(QuestionError, match="unknown field"):
        load_questions(tmp_path)


def test_missing_top_level_field(tmp_path):
    write(tmp_path, "schema_version: 1\nsource: x\n")
    with pytest.raises(QuestionError, match="missing required field.*items"):
        load_questions(tmp_path)


def test_items_must_be_list(tmp_path):
    write(tmp_path, "schema_version: 1\nsource: x\nitems: {}\n")
    with pytest.raises(QuestionError, match="items must be a list"):
        load_questions(tmp_path)


def test_unknown_item_field_names_file_and_item(tmp_path):
    write(tmp_path, with_item_field("    anwser: typo\n"))
    with pytest.raises(QuestionError) as info:
        load_questions(tmp_path)
    message = str(info.value)
    assert "example-app.yaml" in message
    assert f"item 1 (id {ID_A})" in message
    assert "unknown field(s): anwser" in message


@pytest.mark.parametrize(
    ("old", "field"),
    [
        (f"  - id: {ID_A}\n    name:", "id"),
        ("    name: Runny starter\n", "name"),
        ("    question: |\n      My starter is runny. What is wrong?\n", "question"),
        ("    answer: |\n      It is probably underfed.\n", "answer"),
    ],
)
def test_missing_required_item_field(tmp_path, old, field):
    replacement = "  - name:" if field == "id" else ""
    text = VALID.replace(old, replacement)
    assert old not in text
    write(tmp_path, text)
    with pytest.raises(QuestionError, match=f"missing required field.*{field}"):
        load_questions(tmp_path)


def test_item_must_be_mapping(tmp_path):
    write(tmp_path, "schema_version: 1\nsource: x\nitems:\n  - just text\n")
    with pytest.raises(QuestionError, match="item 1: expected a mapping"):
        load_questions(tmp_path)


def test_duplicate_id_in_one_file(tmp_path):
    text = VALID.replace(ID_B, ID_A)
    write(tmp_path, text)
    with pytest.raises(QuestionError, match="duplicate id") as info:
        load_questions(tmp_path)
    assert "item 2" in str(info.value)
    assert "example-app.yaml" in str(info.value)


def test_duplicate_id_across_files(tmp_path):
    write(tmp_path, VALID, name="a-app.yaml")
    write(tmp_path, VALID, name="b-app.yaml")
    with pytest.raises(QuestionError, match="duplicate id") as info:
        load_questions(tmp_path)
    assert "b-app.yaml" in str(info.value)
    assert "a-app.yaml" in str(info.value)


@pytest.mark.parametrize(
    "bad_id",
    [
        "9B1C6F4E-2D7A-4C3E-8F51-0A6D2E7B4C19",  # uppercase
        "9b1c6f4e2d7a4c3e8f510a6d2e7b4c19",  # no hyphens
        "9b1c6f4e-2d7a-1c3e-8f51-0a6d2e7b4c19",  # version 1
        "9b1c6f4e-2d7a-4c3e-7f51-0a6d2e7b4c19",  # variant not RFC 4122
        "urn:uuid:9b1c6f4e-2d7a-4c3e-8f51-0a6d2e7b4c19",
        "not-a-uuid",
        "123",
        "",
    ],
)
def test_bad_uuid(tmp_path, bad_id):
    write(tmp_path, VALID.replace(ID_A, bad_id))
    with pytest.raises(QuestionError, match="lowercase UUIDv4") as info:
        load_questions(tmp_path)
    assert "example-app.yaml" in str(info.value)


def test_placeholder_id_gets_fill_ids_hint(tmp_path):
    write(tmp_path, VALID.replace(ID_A, "GENERATE"))
    with pytest.raises(QuestionError, match="fill-ids"):
        load_questions(tmp_path)


def test_bad_tag_uppercase(tmp_path):
    write(tmp_path, VALID.replace("tags: [coding, python]", "tags: [Coding]"))
    with pytest.raises(QuestionError, match="tag must be lowercase, got 'Coding'"):
        load_questions(tmp_path)


def test_bad_tag_not_string(tmp_path):
    write(tmp_path, VALID.replace("tags: [coding, python]", "tags: [42]"))
    with pytest.raises(QuestionError, match="tag must be a non-empty string"):
        load_questions(tmp_path)


def test_tags_must_be_list(tmp_path):
    write(tmp_path, VALID.replace("tags: [coding, python]", "tags: coding"))
    with pytest.raises(QuestionError, match="tags must be a list"):
        load_questions(tmp_path)


def test_unquoted_date_is_rejected(tmp_path):
    write(tmp_path, VALID.replace('date: "2025-03-14"', "date: 2025-03-14"))
    with pytest.raises(QuestionError, match="quoted string"):
        load_questions(tmp_path)


@pytest.mark.parametrize("value", ['"2025/03/14"', '"14-03-2025"', '"2025-02-30"', "'2025-3-4'"])
def test_bad_date_format(tmp_path, value):
    write(tmp_path, VALID.replace('date: "2025-03-14"', f"date: {value}"))
    with pytest.raises(QuestionError, match="date"):
        load_questions(tmp_path)


def test_empty_required_text_is_rejected(tmp_path):
    text = VALID.replace("    question: How do I dedupe a list?", "    question: '   '")
    write(tmp_path, text)
    with pytest.raises(QuestionError, match="question must not be empty"):
        load_questions(tmp_path)


def test_non_string_text_field_is_rejected(tmp_path):
    write(tmp_path, VALID.replace("    name: Runny starter", "    name: 42"))
    with pytest.raises(QuestionError, match="name must be a string"):
        load_questions(tmp_path)


def test_source_must_be_string(tmp_path):
    write(tmp_path, VALID.replace("source: example-app", "source: [a]"))
    with pytest.raises(QuestionError, match="source must be a string"):
        load_questions(tmp_path)


def test_file_that_is_not_utf8_names_file(tmp_path):
    (tmp_path / "latin1.yaml").write_bytes(b"schema_version: 1\nsource: caf\xe9\nitems: []\n")
    with pytest.raises(QuestionError, match="latin1.yaml"):
        load_questions(tmp_path)
