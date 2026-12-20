"""Which model a llama.cpp server has loaded, and its quantization.

llama-server lists the loaded model at ``GET /v1/models``: its ``id`` is the alias or
the GGUF path, and ``meta.ftype`` names the quantization as llama.cpp prints it, such
as ``"Q5_K - Medium"``. Other servers lack ``meta.ftype``, and none is reported for them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

_SIZES = {"Small": "S", "Medium": "M", "Large": "L"}
# llama.cpp's own names for types whose file-name form is not derived by the rules below.
_SPECIAL = {"IQ3_S mix": "IQ3_M", "MXFP4 MoE": "MXFP4_MOE"}
_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}$")
_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._+-]+")
# Keeps a run directory name well under the usual 255-byte file name limit.
_MAX_NAME_LENGTH = 100


def short_quantization(ftype: str) -> str | None:
    """The quantization as GGUF file names spell it: ``"Q5_K - Medium"`` is ``Q5_K_M``,
    ``"IQ2_XS - 2.3125 bpw"`` is ``IQ2_XS``. None when llama.cpp does not know it."""
    text = ftype.removesuffix(" (guessed)").strip()
    if not text or text.startswith("unknown"):
        return None
    text = text.removeprefix("all ")
    head, _, tail = text.partition(" - ")
    if head in _SPECIAL:
        return _SPECIAL[head]
    if tail in _SIZES:
        head = f"{head}_{_SIZES[tail]}"
    return head.replace(" ", "_")


def _model_name(model_id: str, quantization: str | None) -> str:
    """``/srv/models/qwen3-27b-Q5_K_M.gguf`` with quantization ``Q5_K_M`` is ``qwen3-27b``."""
    name = PurePosixPath(model_id.replace("\\", "/")).name or model_id
    if name.lower().endswith(".gguf"):
        name = name[: -len(".gguf")]
    name = _SHARD_RE.sub("", name)
    if quantization:
        suffix = quantization.lower()
        lowered = name.lower()
        if lowered.endswith(suffix) and len(name) > len(suffix):
            if name[-len(suffix) - 1] in "-_.":
                name = name[: -len(suffix) - 1]
    return name


def _safe_part(text: str) -> str:
    cleaned = _UNSAFE_RE.sub("-", text)[:_MAX_NAME_LENGTH].strip("-.")
    return cleaned or "model"


@dataclass(frozen=True)
class ServedModel:
    """The model a llama.cpp server reported. ``id`` and ``ftype`` are as it sent them."""

    id: str
    ftype: str | None

    @property
    def quantization(self) -> str | None:
        return short_quantization(self.ftype) if self.ftype else None

    @property
    def name(self) -> str:
        return _model_name(self.id, self.quantization)

    @property
    def label(self) -> str:
        """``<name>_<quantization>``, safe as part of a directory name: only ASCII
        letters, digits and ``._+-``, no leading or trailing dot or dash, and short."""
        parts = [self.name, self.quantization] if self.quantization else [self.name]
        return "_".join(_safe_part(part) for part in parts)

    def manifest(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "quantization": self.quantization,
            "ftype": self.ftype,
        }


def pick_served_model(entries: Sequence[Any], requested: str) -> ServedModel | None:
    """The llama.cpp model in a ``/v1/models`` listing that answers to ``requested``.

    A server with one model loaded serves it whatever name a request gives, so a lone
    entry counts. With several (router mode), the entry whose id or alias is
    ``requested`` does. None when there is no such entry or it has no ``meta.ftype``,
    as a server that is not llama.cpp would. Entries of another shape are skipped.
    """
    usable = [
        entry
        for entry in entries
        if isinstance(entry, Mapping) and isinstance(entry.get("id"), str)
    ]
    matches = [
        entry for entry in usable if entry["id"] == requested or requested in _aliases(entry)
    ]
    if not matches and len(usable) == 1:
        matches = usable
    if len(matches) != 1:
        return None
    entry = matches[0]
    meta = entry.get("meta")
    ftype = meta.get("ftype") if isinstance(meta, Mapping) else None
    if not isinstance(ftype, str):
        return None
    return ServedModel(id=entry["id"], ftype=ftype)


def _aliases(entry: Mapping[str, Any]) -> list[str]:
    """The entry's aliases; a value that is not a list of names counts as none."""
    aliases = entry.get("aliases")
    if not isinstance(aliases, list):
        return []
    return [alias for alias in aliases if isinstance(alias, str)]
