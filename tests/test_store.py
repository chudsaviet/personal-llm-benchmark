import json
import re
import time
from datetime import UTC, datetime, timedelta, timezone

import pytest

from personal_llm_benchmark.store import (
    LatestRecords,
    RunDir,
    append_jsonl,
    now_iso,
    read_jsonl_latest,
    run_name,
    sha256_text,
)


def test_sha256_text_is_hex_digest_of_utf8():
    assert sha256_text("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert sha256_text("café") == sha256_text("café")
    assert sha256_text("café") != sha256_text("cafe")


def test_run_dir_create_open_and_manifest_roundtrip(tmp_path):
    manifest = {"schema_version": 1, "model": "qwen-local", "item_ids": ["a", "b"]}
    run = RunDir.create(tmp_path / "runs", "2026-12-19T211500+0100_qwen-local", manifest)

    assert run.path == tmp_path / "runs" / "2026-12-19T211500+0100_qwen-local"
    reopened = RunDir.open(run.path)
    assert reopened.read_manifest() == manifest

    updated = {**manifest, "item_ids": ["a", "b", "c"]}
    reopened.write_manifest(updated)
    assert RunDir.open(run.path).read_manifest() == updated
    assert not (run.path / "run.json.tmp").exists()  # the temp file was renamed away


def test_run_dir_paths(tmp_path):
    run = RunDir.create(tmp_path, "run", {})

    assert run.answers_path == tmp_path / "run" / "answers.jsonl"
    assert run.judgments_path("big-hosted") == (
        tmp_path / "run" / "judgments" / "big-hosted" / "verdicts.jsonl"
    )
    with pytest.raises(ValueError):
        run.judgments_path("../escape")


def test_create_refuses_existing_run(tmp_path):
    RunDir.create(tmp_path, "run", {"a": 1})

    with pytest.raises(FileExistsError):
        RunDir.create(tmp_path, "run", {"a": 2})
    assert RunDir.open(tmp_path / "run").read_manifest() == {"a": 1}


def test_open_requires_manifest(tmp_path):
    (tmp_path / "empty").mkdir()

    with pytest.raises(FileNotFoundError):
        RunDir.open(tmp_path / "empty")


def test_append_writes_one_line_per_record_and_keeps_unicode(tmp_path):
    path = tmp_path / "nested" / "answers.jsonl"
    append_jsonl(path, {"id": "a", "answer": "Zürich ☕"})
    append_jsonl(path, {"id": "b", "answer": "two\nlines"})

    raw = path.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert raw.count("\n") == 2
    assert "Zürich ☕" in raw  # ensure_ascii=False
    assert [json.loads(line)["id"] for line in raw.splitlines()] == ["a", "b"]


def test_read_latest_wins_per_key(tmp_path):
    path = tmp_path / "answers.jsonl"
    append_jsonl(path, {"id": "a", "status": "error"})
    append_jsonl(path, {"id": "b", "status": "ok"})
    append_jsonl(path, {"id": "a", "status": "ok"})

    latest = read_jsonl_latest(path, "id")

    assert set(latest) == {"a", "b"}
    assert latest["a"]["status"] == "ok"
    assert latest["b"]["status"] == "ok"


def test_read_latest_with_compound_key(tmp_path):
    path = tmp_path / "verdicts.jsonl"
    append_jsonl(path, {"id": "a", "sample": 0, "score": 0.2})
    append_jsonl(path, {"id": "a", "sample": 1, "score": 0.4})
    append_jsonl(path, {"id": "a", "sample": 0, "score": 0.6})

    latest = read_jsonl_latest(path, ("id", "sample"))

    assert latest[("a", 0)]["score"] == 0.6
    assert latest[("a", 1)]["score"] == 0.4


def test_read_missing_file_gives_empty_dict(tmp_path):
    assert read_jsonl_latest(tmp_path / "missing.jsonl", "id") == {}


def test_partial_last_line_is_skipped_and_repaired_on_append(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"id": "a", "v": 1}\n{"id": "b", "v": 1}\n{"id": "c", "v', encoding="utf-8")

    assert set(read_jsonl_latest(path, "id")) == {"a", "b"}

    append_jsonl(path, {"id": "d", "v": 1})

    assert set(read_jsonl_latest(path, "id")) == {"a", "b", "d"}
    assert path.read_text(encoding="utf-8").count("\n") == 3


def test_complete_last_line_without_newline_is_treated_as_partial(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"id": "a"}\n{"id": "b"}', encoding="utf-8")

    assert set(read_jsonl_latest(path, "id")) == {"a"}


def test_corrupted_middle_line_raises(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"id": "a"}\nnot json at all\n{"id": "b"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 2") as excinfo:
        read_jsonl_latest(path, "id")
    assert "not json" not in str(excinfo.value)  # no record content in errors


@pytest.fixture
def local_zone(monkeypatch):
    """Make the process's local timezone Berlin (UTC+1 in winter, UTC+2 in summer)."""
    monkeypatch.setenv("TZ", "Europe/Berlin")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_run_name_uses_local_timestamp_with_offset(local_zone):
    moment = datetime(2026, 12, 19, 20, 15, 0, tzinfo=UTC)

    assert run_name("qwen-local", moment) == "2026-12-19T211500+0100_qwen-local"


def test_run_name_follows_daylight_saving(local_zone):
    moment = datetime(2026, 7, 1, 20, 15, 0, tzinfo=UTC)

    assert run_name("qwen-local", moment) == "2026-07-01T221500+0200_qwen-local"


def test_run_name_converts_other_offsets_to_local(local_zone):
    elsewhere = datetime(2026, 12, 19, 22, 15, 0, tzinfo=timezone(timedelta(hours=-5)))

    assert run_name("qwen-local", elsewhere) == "2026-12-20T041500+0100_qwen-local"


def test_run_name_defaults_to_now(local_zone):
    name = run_name("m")

    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d{6}\+0[12]00_m", name)


def test_now_iso_is_local_with_offset(local_zone):
    stamp = now_iso()

    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+0[12]:00", stamp)
    parsed = datetime.fromisoformat(stamp)
    assert abs(datetime.now(UTC) - parsed) < timedelta(minutes=1)


def test_run_name_rejects_path_separators():
    with pytest.raises(ValueError):
        run_name("org/model")


def test_partial_tail_with_cut_multibyte_character_is_skipped(tmp_path):
    path = tmp_path / "answers.jsonl"
    whole = '{"id": "b", "text": "чай"}'.encode()
    # A crash cut the last record in the middle of a two-byte UTF-8 character.
    path.write_bytes(b'{"id": "a"}\n' + whole[: whole.index("ч".encode()) + 1])

    assert set(read_jsonl_latest(path, "id")) == {"a"}

    append_jsonl(path, {"id": "c", "text": "чай"})

    assert set(read_jsonl_latest(path, "id")) == {"a", "c"}


def test_invalid_utf8_in_middle_line_raises_value_error(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_bytes(b'{"id": "a"}\n{"id": "\xff"}\n{"id": "b"}\n')

    with pytest.raises(ValueError, match="line 2"):
        read_jsonl_latest(path, "id")


def test_latest_records_matches_full_read_after_each_append(tmp_path):
    path = tmp_path / "answers.jsonl"
    reader = LatestRecords(path, "id")
    assert reader.refresh() == {}  # no file yet
    for index in range(6):
        append_jsonl(path, {"id": f"x{index % 3}", "v": index})
        assert reader.refresh() == read_jsonl_latest(path, "id")


def test_latest_records_compound_key_and_partial_line(tmp_path):
    path = tmp_path / "verdicts.jsonl"
    append_jsonl(path, {"id": "a", "sample": 0, "v": 1})
    reader = LatestRecords(path, ("id", "sample"))
    assert reader.refresh() == read_jsonl_latest(path, ("id", "sample"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"id": "a", "sample": 0, "v"')  # a write in progress
    assert reader.refresh() == read_jsonl_latest(path, ("id", "sample"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(": 2}\n")
    assert reader.refresh()[("a", 0)]["v"] == 2


def test_latest_records_raises_on_corruption_before_a_record(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"id": "a", "v": 1}\n{broken\n', encoding="utf-8")
    reader = LatestRecords(path, "id")
    assert reader.refresh() == {"a": {"id": "a", "v": 1}}  # a broken last line is skipped
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"id": "b", "v": 2}\n')
    with pytest.raises(ValueError, match="corrupted record on line 2"):
        reader.refresh()


def test_run_name_separates_a_negative_offset_from_the_model(monkeypatch):
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        name = run_name("qwen-local", datetime(2026, 12, 19, 20, 15, 0, tzinfo=UTC))
    finally:
        monkeypatch.undo()
        time.tzset()

    assert name == "2026-12-19T121500-0800_qwen-local"
    assert name.split("_", 1) == ["2026-12-19T121500-0800", "qwen-local"]
