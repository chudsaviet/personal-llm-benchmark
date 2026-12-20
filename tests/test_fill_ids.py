import uuid

import pytest
import yaml

from personal_llm_benchmark import cli
from personal_llm_benchmark.fill_ids import FillError, collect, fill_file, main

KEEP_ID = "9b1c6f4e-2d7a-4c3e-8f51-0a6d2e7b4c19"

TEMPLATE = """\
# Hand-written comment that must survive.
schema_version: 1
source: example-app
items:
  - id: GENERATE
    name: Runny starter
    question: |
      My starter is runny.
    answer: |
      It is underfed.
  - id: {keep}
    name: Kept item
    question: Already has an id.
    answer: Keep me.
  - id: "GENERATE"  # placeholder with a comment
    name: Quoted placeholder
    question: Q
    answer: A
"""


def write(tmp_path, text, name="example-app.yaml"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_placeholders_are_replaced_and_others_untouched(tmp_path):
    path = write(tmp_path, TEMPLATE.format(keep=KEEP_ID))
    assert fill_file(path) == 2

    text = path.read_text(encoding="utf-8")
    assert "# Hand-written comment that must survive." in text
    assert "# placeholder with a comment" in text
    assert "GENERATE" not in text

    items = yaml.safe_load(text)["items"]
    assert items[1]["id"] == KEEP_ID
    for item in (items[0], items[2]):
        assert str(uuid.UUID(item["id"])) == item["id"]
        assert uuid.UUID(item["id"]).version == 4
    assert len({items[0]["id"], items[1]["id"], items[2]["id"]}) == 3


def test_file_without_placeholders_is_not_rewritten(tmp_path):
    original = (
        TEMPLATE.format(keep=KEEP_ID).replace("GENERATE", KEEP_ID).replace(f'"{KEEP_ID}"', KEEP_ID)
    )
    path = write(tmp_path, original)
    assert fill_file(path) == 0
    assert path.read_text(encoding="utf-8") == original


def test_placeholder_inside_text_leaves_file_unchanged(tmp_path):
    text = """\
schema_version: 1
source: example-app
items:
  - id: GENERATE
    name: Tricky
    question: |
      Here is a line:
        id: GENERATE
    answer: A
"""
    path = write(tmp_path, text)
    with pytest.raises(FillError, match="File left unchanged"):
        fill_file(path)
    assert path.read_text(encoding="utf-8") == text
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_structure_is_an_error(tmp_path):
    path = write(tmp_path, "schema_version: 1\nsource: x\n")
    with pytest.raises(FillError, match="expected a mapping with an `items` list"):
        fill_file(path)


def test_collect_directory_and_missing_path(tmp_path):
    write(tmp_path, "schema_version: 1\nsource: a\nitems: []\n", name="a.yaml")
    write(tmp_path, "schema_version: 1\nsource: b\nitems: []\n", name="b.yaml")
    write(tmp_path, "ignored", name="notes.txt")
    assert [p.name for p in collect([tmp_path])] == ["a.yaml", "b.yaml"]
    with pytest.raises(FillError, match="no such file or directory"):
        collect([tmp_path / "missing.yaml"])


def test_main_fills_files_and_reports(tmp_path, capsys):
    path = write(tmp_path, TEMPLATE.format(keep=KEEP_ID))
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "filled 2 ID(s)" in out
    assert "Filled 2 ID(s) in 1 file(s)." in out


def test_main_returns_error_code_on_failure(tmp_path, capsys):
    bad = write(tmp_path, "schema_version: 1\nsource: x\n", name="bad.yaml")
    assert main([str(bad)]) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_fill_ids_subcommand(tmp_path, capsys):
    path = write(tmp_path, TEMPLATE.format(keep=KEEP_ID))
    assert cli.main(["fill-ids", str(path)]) == 0
    assert "GENERATE" not in path.read_text(encoding="utf-8")


def test_main_reports_file_that_is_not_utf8_and_continues(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_bytes(b"schema_version: 1\nsource: caf\xe9\nitems: []\n")
    good = write(tmp_path, TEMPLATE.format(keep=KEEP_ID))
    assert main([str(bad), str(good)]) == 1
    assert "bad.yaml" in capsys.readouterr().err
    assert "GENERATE" not in good.read_text(encoding="utf-8")
