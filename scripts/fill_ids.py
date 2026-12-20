"""Replace `id: GENERATE` placeholders in question files with random UUIDv4s.

The extraction prompt (prompts/extract.md) tells an LLM that can't run code to
write `id: GENERATE` instead of an ID. This script fills those in.

It edits the files as text, so comments, block scalars and the rest of the
layout stay exactly as they were. Before writing, it parses the result as YAML
and checks that exactly the placeholder items got new IDs. If anything
doesn't add up, it leaves the file unchanged and reports an error.

Usage:
    python scripts/fill_ids.py [PATH ...]

Each PATH is a YAML file or a directory whose *.yaml files are processed.
The default is personal/questions.
"""

import argparse
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path

import yaml

PLACEHOLDER = "GENERATE"
DEFAULT_PATH = Path("personal/questions")

# An item's `id:` line with the placeholder as its value, optionally quoted and
# optionally followed by a comment. The line may start the item (`- id: ...`).
PLACEHOLDER_LINE = re.compile(
    r"^(?P<prefix>[ \t]*(?:-[ \t]+)?id:[ \t]*)"
    r"(?P<quote>[\"']?)" + PLACEHOLDER + r"(?P=quote)"
    r"(?P<suffix>[ \t]*(?:#.*)?)$",
    re.MULTILINE,
)


class FillError(Exception):
    pass


def items_of(document, path):
    if not isinstance(document, dict) or not isinstance(document.get("items"), list):
        raise FillError(f"{path}: expected a mapping with an `items` list")
    return document["items"]


def is_uuid4(value):
    if not isinstance(value, str):
        return False
    try:
        parsed = uuid.UUID(value)
    except ValueError:
        return False
    return parsed.version == 4 and str(parsed) == value


def fill(path):
    """Fill placeholders in one file. Returns the number of IDs written."""
    text = path.read_text(encoding="utf-8")
    before = items_of(yaml.safe_load(text), path)
    targets = [
        i
        for i, item in enumerate(before)
        if isinstance(item, dict) and item.get("id") == PLACEHOLDER
    ]
    if not targets:
        return 0

    new_ids = []

    def replace(match):
        new_id = str(uuid.uuid4())
        new_ids.append(new_id)
        return match["prefix"] + new_id + match["suffix"]

    new_text = PLACEHOLDER_LINE.sub(replace, text)
    if len(new_ids) != len(targets):
        raise FillError(
            f"{path}: found {len(targets)} items with id {PLACEHOLDER} but "
            f"{len(new_ids)} matching lines; is `id: {PLACEHOLDER}` also "
            "written inside some text? File left unchanged."
        )

    after = items_of(yaml.safe_load(new_text), path)
    if len(after) != len(before):
        raise FillError(f"{path}: item count changed. File left unchanged.")
    for i, (old, new) in enumerate(zip(before, after, strict=True)):
        if i in targets:
            expected = {**old, "id": new_ids[targets.index(i)]}
            if new != expected or not is_uuid4(new["id"]):
                raise FillError(f"{path}: item {i + 1} changed unexpectedly. File left unchanged.")
        elif new != old:
            raise FillError(f"{path}: item {i + 1} changed unexpectedly. File left unchanged.")

    write_atomically(path, new_text)
    return len(new_ids)


def write_atomically(path, text):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, path.stat().st_mode)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def collect(paths):
    files = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.glob("*.yaml")))
        elif p.is_file():
            files.append(p)
        else:
            raise FillError(f"{p}: no such file or directory")
    return files


def main():
    parser = argparse.ArgumentParser(
        description=f"Replace `id: {PLACEHOLDER}` in question files with random UUIDv4s."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[DEFAULT_PATH],
        help=f"YAML files or directories (default: {DEFAULT_PATH})",
    )
    args = parser.parse_args()

    try:
        files = collect(args.paths)
    except FillError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    failed = False
    total = 0
    for path in files:
        try:
            count = fill(path)
        except (FillError, yaml.YAMLError, OSError) as e:
            print(
                f"error: {e}" if isinstance(e, FillError) else f"error: {path}: {e}",
                file=sys.stderr,
            )
            failed = True
            continue
        if count:
            print(f"{path}: filled {count} ID(s)")
        total += count

    print(f"Filled {total} ID(s) in {len(files)} file(s).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
