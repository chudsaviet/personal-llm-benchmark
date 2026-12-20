"""Load and strictly validate question files (FORMAT.md)."""

import datetime
import os
import re
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = 1
DEFAULT_QUESTIONS_DIR = Path("personal/questions")
PLACEHOLDER_ID = "GENERATE"

TOP_LEVEL_FIELDS = ("schema_version", "source", "items")
ITEM_REQUIRED_FIELDS = ("id", "name", "question", "answer")
ITEM_OPTIONAL_FIELDS = ("context", "date", "tags", "answer_model", "judge_notes")

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


class QuestionError(Exception):
    """A question file is invalid. The message names the file and the item."""


@dataclass(frozen=True)
class Question:
    source: str
    file: Path
    id: str
    name: str
    question: str
    answer: str
    context: str | None = None
    date: str | None = None
    tags: tuple[str, ...] = ()
    answer_model: str | None = None
    judge_notes: str | None = None


def is_canonical_uuid4(value: object) -> bool:
    """True for a UUIDv4 in lowercase canonical form (8-4-4-4-12 with hyphens)."""
    if not isinstance(value, str):
        return False
    try:
        parsed = uuid.UUID(value)
    except ValueError:
        return False
    return parsed.version == 4 and str(parsed) == value


def load_questions(paths_or_dir: Any = DEFAULT_QUESTIONS_DIR) -> list[Question]:
    """Load and validate question files.

    `paths_or_dir` is a directory (every `*.yaml` in it is loaded), a file, or
    an iterable of directories and files. Ids must be unique across all files.
    Questions come back in file order, then item order.
    """
    seen: dict[str, str] = {}
    questions: list[Question] = []
    for path in _question_files(paths_or_dir):
        questions.extend(_load_file(path, seen))
    return questions


def _question_files(paths_or_dir: Any) -> list[Path]:
    if isinstance(paths_or_dir, str | os.PathLike):
        candidates = [Path(paths_or_dir)]
    else:
        candidates = [Path(p) for p in paths_or_dir]

    files: list[Path] = []
    for path in candidates:
        if path.is_dir():
            files.extend(sorted(path.glob("*.yaml")))
        elif path.is_file():
            files.append(path)
        else:
            raise QuestionError(f"{path}: no such file or directory")
    return files


def _fail(path: Path, where: str, message: str) -> None:
    raise QuestionError(f"{path}: {where}: {message}")


def _load_file(path: Path, seen: dict[str, str]) -> list[Question]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        raise QuestionError(f"{path}: {e}") from e
    except yaml.YAMLError as e:
        raise QuestionError(f"{path}: invalid YAML: {e}") from e

    if not isinstance(document, dict):
        raise QuestionError(f"{path}: expected a mapping at the top level")
    _check_fields(path, "top level", document, TOP_LEVEL_FIELDS, TOP_LEVEL_FIELDS)

    if type(document["schema_version"]) is not int or document["schema_version"] != SCHEMA_VERSION:
        _fail(
            path,
            "top level",
            f"schema_version must be {SCHEMA_VERSION}, got {document['schema_version']!r}",
        )
    source = _text(path, "top level", document, "source", required=True)

    items = document["items"]
    if not isinstance(items, list):
        _fail(path, "top level", "items must be a list")

    return [_parse_item(path, index, raw, source, seen) for index, raw in enumerate(items)]


def _parse_item(path: Path, index: int, raw: Any, source: str, seen: dict[str, str]) -> Question:
    where = f"item {index + 1}"
    if isinstance(raw, dict) and isinstance(raw.get("id"), str):
        where += f" (id {raw['id']})"
    if not isinstance(raw, dict):
        _fail(path, where, "expected a mapping")
    _check_fields(
        path, where, raw, ITEM_REQUIRED_FIELDS, ITEM_REQUIRED_FIELDS + ITEM_OPTIONAL_FIELDS
    )

    item_id = raw["id"]
    if not is_canonical_uuid4(item_id):
        hint = (
            " (run `personal-llm-benchmark fill-ids` to generate ids)"
            if (item_id == PLACEHOLDER_ID)
            else ""
        )
        _fail(
            path,
            where,
            f"id must be a lowercase UUIDv4 in canonical form, got {item_id!r}{hint}",
        )
    if item_id in seen:
        _fail(path, where, f"duplicate id, already used by {seen[item_id]}")
    seen[item_id] = f"{path} {where}"

    return Question(
        source=source,
        file=path,
        id=item_id,
        name=_text(path, where, raw, "name", required=True),
        question=_text(path, where, raw, "question", required=True),
        answer=_text(path, where, raw, "answer", required=True),
        context=_text(path, where, raw, "context"),
        date=_date(path, where, raw.get("date")),
        tags=_tags(path, where, raw.get("tags")),
        answer_model=_text(path, where, raw, "answer_model"),
        judge_notes=_text(path, where, raw, "judge_notes"),
    )


def _check_fields(
    path: Path,
    where: str,
    mapping: dict[Any, Any],
    required: Iterable[str],
    allowed: Iterable[str],
) -> None:
    allowed = tuple(allowed)
    unknown = sorted(str(key) for key in mapping if key not in allowed)
    if unknown:
        _fail(path, where, f"unknown field(s): {', '.join(unknown)}")
    missing = [key for key in required if key not in mapping]
    if missing:
        _fail(path, where, f"missing required field(s): {', '.join(missing)}")


def _text(
    path: Path, where: str, mapping: dict[str, Any], key: str, required: bool = False
) -> str | None:
    value = mapping.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str):
        _fail(path, where, f"{key} must be a string")
    if not value.strip():
        _fail(path, where, f"{key} must not be empty")
    return value


def _date(path: Path, where: str, value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime.date):
        _fail(path, where, "date must be a quoted string YYYY-MM-DD, not a bare YAML date")
    if not isinstance(value, str) or not _DATE_RE.fullmatch(value):
        _fail(path, where, f"date must be a string YYYY-MM-DD, got {value!r}")
    try:
        datetime.date.fromisoformat(value)
    except ValueError as e:
        raise QuestionError(f"{path}: {where}: invalid date {value!r}: {e}") from e
    return value


def _tags(path: Path, where: str, value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        _fail(path, where, "tags must be a list of strings")
    for tag in value:
        if not isinstance(tag, str) or not tag.strip():
            _fail(path, where, f"tag must be a non-empty string, got {tag!r}")
        if tag != tag.lower():
            _fail(path, where, f"tag must be lowercase, got {tag!r}")
    return tuple(value)
