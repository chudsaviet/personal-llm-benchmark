"""Run directories, the run.json manifest, append-only JSONL files and resume reads."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

MANIFEST_NAME = "run.json"
_TAIL_CHUNK = 4096


def sha256_text(text: str) -> str:
    """Hex SHA-256 digest of the UTF-8 encoding of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json_once(path: Path, data: dict[str, Any]) -> bool:
    """Write ``data`` as JSON to ``path`` unless it already exists. Returns whether written."""
    if Path(path).exists():
        return False
    _atomic_write_text(Path(path), json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return True


def update_json(path: Path, defaults: dict[str, Any], updates: dict[str, Any]) -> None:
    """Write ``defaults`` to ``path`` if it does not exist yet, then set ``updates`` in it."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(defaults)
    data.update(updates)
    _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict[str, Any] | None:
    """The JSON object in ``path``, or None if the file does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def now_iso() -> str:
    """The current local time as ISO 8601 with its UTC offset, e.g.
    ``2026-12-19T21:15:03+01:00``."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run_name(model_name: str, now: datetime | None = None) -> str:
    """Name of a new run directory: ``<local timestamp YYYY-MM-DDTHHMMSS±HHMM>_<model name>``.

    The timestamp has a fixed length, so the name splits at its first ``_`` even when
    the offset is negative or the model name holds ``-`` or ``_``."""
    if not model_name or "/" in model_name or "\\" in model_name or model_name in (".", ".."):
        raise ValueError(f"unusable model name for a run directory: {model_name!r}")
    moment = (datetime.now() if now is None else now).astimezone()
    return f"{moment.strftime('%Y-%m-%dT%H%M%S%z')}_{model_name}"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to a temporary file beside ``path``, then rename it over ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


class RunDir:
    """One run directory under ``personal/runs/``."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def answers_path(self) -> Path:
        return self._path / "answers.jsonl"

    def judgments_path(self, label: str) -> Path:
        """Verdicts of the judge configured as ``label``."""
        if not label or "/" in label or "\\" in label or label in (".", ".."):
            raise ValueError(f"unusable judge label: {label!r}")
        return self._path / "judgments" / label / "verdicts.jsonl"

    @classmethod
    def create(cls, root: Path, name: str, manifest: dict[str, Any]) -> RunDir:
        """Create ``root/name`` with its manifest. Refuses if the directory already exists."""
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()  # raises FileExistsError if the run is already there
        run = cls(path)
        run.write_manifest(manifest)
        return run

    @classmethod
    def open(cls, path: Path) -> RunDir:
        """Open an existing run directory. Raises FileNotFoundError without ``run.json``."""
        path = Path(path)
        if not (path / MANIFEST_NAME).is_file():
            raise FileNotFoundError(f"not a run directory (no {MANIFEST_NAME}): {path}")
        return cls(path)

    def read_manifest(self) -> dict[str, Any]:
        return json.loads((self._path / MANIFEST_NAME).read_text(encoding="utf-8"))

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        _atomic_write_text(self._path / MANIFEST_NAME, text)


def _drop_partial_tail(handle: Any) -> None:
    """Truncate an unterminated last line, left by a crash mid-write, before appending.

    Reads never see that line as a record, but appending after it would glue the new
    record onto the broken one and turn it into corruption in the middle of the file.
    """
    handle.seek(0, os.SEEK_END)
    size = handle.tell()
    if size == 0:
        return
    handle.seek(-1, os.SEEK_END)
    if handle.read(1) == b"\n":
        return
    end = size
    while True:
        start = max(0, end - _TAIL_CHUNK)
        handle.seek(start)
        chunk = handle.read(end - start)
        newline = chunk.rfind(b"\n")
        if newline != -1:
            cut = start + newline + 1
            break
        if start == 0:
            cut = 0
            break
        end = start
    handle.truncate(cut)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one record as one complete line, then flush it to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    with open(path, "a+b") as handle:
        _drop_partial_tail(handle)
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl_latest(path: Path, key: str | tuple[str, ...]) -> dict[Any, dict[str, Any]]:
    """Map each key to its last record in ``path``.

    ``key`` names one field, or a tuple of fields for a compound key. A missing file
    gives ``{}``. A broken last line (a crash mid-write) is skipped; a broken line
    anywhere else raises ValueError. Error messages carry line numbers, never content.
    """
    path = Path(path)
    if not path.exists():
        return {}
    keys = (key,) if isinstance(key, str) else key
    # Read bytes and decode per line: a crash mid-write can cut a multi-byte UTF-8
    # character in the partial tail, which must not make the whole file unreadable.
    data = path.read_bytes()
    # Every record is written with its newline, so text after the last newline is partial.
    lines = data.split(b"\n")[:-1]
    last_index = max((i for i, line in enumerate(lines) if line.strip()), default=-1)

    latest: dict[Any, dict[str, Any]] = {}
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line.decode("utf-8"))
        except UnicodeDecodeError, json.JSONDecodeError:
            if index == last_index:
                break
            raise ValueError(f"{path}: corrupted record on line {index + 1}") from None
        if not isinstance(record, dict) or any(name not in record for name in keys):
            raise ValueError(f"{path}: record on line {index + 1} lacks key {keys!r}")
        value = record[keys[0]] if isinstance(key, str) else tuple(record[k] for k in keys)
        latest[value] = record
    return latest


class LatestRecords:
    """The last record per key of an append-only JSONL file, read incrementally.

    ``refresh()`` reads only the bytes appended since the last call, so a caller that
    refreshes after every append does not re-read the whole file. The result is the
    same as ``read_jsonl_latest`` on the file at that moment. A partial last line (a
    write in progress) waits for its newline; a broken last line is skipped like
    ``read_jsonl_latest`` does, and raises once a record follows it.
    """

    def __init__(self, path: Path, key: str | tuple[str, ...]) -> None:
        self._path = Path(path)
        self._key = key
        self._keys = (key,) if isinstance(key, str) else key
        self._offset = 0  # bytes consumed
        self._lines = 0  # complete lines consumed, for error messages
        self._latest: dict[Any, dict[str, Any]] = {}

    def refresh(self) -> dict[Any, dict[str, Any]]:
        if not self._path.exists():
            return self._latest
        with self._path.open("rb") as handle:
            handle.seek(self._offset)
            chunk = handle.read()
        # Only complete lines (ending in a newline) are read.
        lines = chunk.split(b"\n")[:-1]
        broken_at: int | None = None  # line number of a broken line not yet followed by any
        for line in lines:
            number = self._lines + 1
            if broken_at is not None:
                raise ValueError(f"{self._path}: corrupted record on line {broken_at}")
            if not line.strip():
                self._consume(len(line) + 1)
                continue
            try:
                record = json.loads(line.decode("utf-8"))
            except UnicodeDecodeError, json.JSONDecodeError:
                broken_at = number  # stays unconsumed: it may still be the last line
                continue
            if not isinstance(record, dict) or any(k not in record for k in self._keys):
                raise ValueError(f"{self._path}: record on line {number} lacks key {self._keys!r}")
            value = (
                record[self._keys[0]]
                if isinstance(self._key, str)
                else tuple(record[k] for k in self._keys)
            )
            self._latest[value] = record
            self._consume(len(line) + 1)
        return self._latest

    def _consume(self, size: int) -> None:
        self._offset += size
        self._lines += 1
