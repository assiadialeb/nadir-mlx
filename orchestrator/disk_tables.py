"""The very large tables of some models, that can stay on the disk (MLX-298).

Qwen3.8 Flash Next and DeepSeek V4.1 look up groups of words in them: each word reads a few lines only.
This file tells where they are and their size. ``tables_on_disk`` reads their lines for the engine.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ENV = "NADIR_TABLES_ON_DISK"
_QWEN, _DEEPSEEK = ".ngram_embedding.", ".engram.embed."
_INDEX = "model.safetensors.index.json"
_COMPRESSED = {"weight": "U32", "scales": "BF16", "biases": "BF16"}
_PLAIN = ("BF16", "F16", "F32")


@dataclass(frozen=True)
class Tensor:
    path: Path
    start: int
    size: int
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class Tables:
    """``can_move``: Nadir chooses where they are. ``always_on_disk``: mlx-vlm never loads them."""

    can_move: int = 0
    always_on_disk: int = 0


def tables_of(folder: Path) -> Tables:
    index = folder / _INDEX
    try:
        return _tables(folder, (index if index.exists() else folder).stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, struct.error):
        return Tables()


@lru_cache(maxsize=256)
def _tables(folder: Path, _changed: int) -> Tables:
    found = tensors_of(folder)
    qwen = {key: tensor for key, tensor in found.items() if _QWEN in key}
    always = sum(tensor.size for key, tensor in found.items() if _DEEPSEEK in key)
    if any(key.endswith(".scales") for key in qwen):
        fits = all(_COMPRESSED.get(key.rpartition(".")[2]) == tensor.dtype for key, tensor in qwen.items())
        return Tables(can_move=sum(tensor.size for tensor in qwen.values()) if fits else 0, always_on_disk=always)
    return Tables(always_on_disk=always + sum(tensor.size for tensor in qwen.values() if tensor.dtype in _PLAIN))


def tensors_of(folder: Path) -> dict[str, Tensor]:
    """Where each part of the tables is, by its name in the files of the model."""
    index = folder / _INDEX
    if index.exists():
        names = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        files = {folder / file for name, file in names.items() if _is_table(name)}
    else:
        files = set(folder.glob("*.safetensors"))
    return {name: tensor for file in sorted(files) for name, tensor in _read_header(file).items()}


def _read_header(file: Path) -> dict[str, Tensor]:
    with file.open("rb") as opened:
        length = struct.unpack("<Q", opened.read(8))[0]
        header = json.loads(opened.read(length))
    return {
        name: Tensor(file, 8 + length + (at := facts["data_offsets"])[0], at[1] - at[0], tuple(facts["shape"]), facts["dtype"])
        for name, facts in header.items() if _is_table(name)
    }


def _is_table(name: str) -> bool:
    return _QWEN in name or _DEEPSEEK in name
