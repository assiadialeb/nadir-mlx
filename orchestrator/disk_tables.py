"""What can stay on the disk: the very large tables of some models (MLX-298), and a part of the experts (MLX-299).

Qwen3.8 Flash Next and DeepSeek V4.1 look up groups of words in their tables: each word reads a few lines only.
In the same way, each word asks a few experts of each layer. This file tells where they are and their size.
``tables_on_disk`` and ``experts_on_disk`` read them for the engine.
"""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ENV, EXPERTS_ENV = "NADIR_TABLES_ON_DISK", "NADIR_EXPERTS_ON_DISK"  # The second one is in bytes.
_QWEN, _DEEPSEEK = ".ngram_embedding.", ".engram.embed."
_INDEX = "model.safetensors.index.json"
_COMPRESSED = {"weight": "U32", "scales": "BF16", "biases": "BF16"}
_PLAIN = ("BF16", "F16", "F32")
_EXPERT = re.compile(r"\blayers\.(\d+)\.(?:\w+\.)*switch_mlp\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases|bias)$")
_OWN_BLOCK = ("deepseek_v41", "inkling", "lfm2", "lfm2_moe")  # mlx-vlm reads their experts in another way.
_MOST_EXPERTS_ON_DISK = 0.5  # With less than half of them in memory, a model is too slow to talk with (ADR 012).


@dataclass(frozen=True)
class Tensor:
    path: Path
    start: int
    size: int
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class Tables:
    """``can_move``: Nadir chooses where they are. ``always_on_disk``: mlx-vlm never loads them.

    ``experts``: how much of the experts can stay on the disk, when the tables are not enough.
    """

    can_move: int = 0
    always_on_disk: int = 0
    experts: int = 0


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
    experts = int(_MOST_EXPERTS_ON_DISK * sum(tensor.size for layer in experts_of(folder).values() for tensor in layer.values()))
    if any(key.endswith(".scales") for key in qwen):
        fits = all(_COMPRESSED.get(key.rpartition(".")[2]) == tensor.dtype for key, tensor in qwen.items())
        return Tables(sum(tensor.size for tensor in qwen.values()) if fits else 0, always, experts)
    return Tables(0, always + sum(tensor.size for tensor in qwen.values() if tensor.dtype in _PLAIN), experts)


def experts_of(folder: Path) -> dict[int, dict[tuple[str, str], Tensor]]:
    """Layer -> (part of the block, kind of numbers) -> where it is. Empty when they are not in the usual form."""
    layers: dict[int, dict[tuple[str, str], Tensor]] = {}
    for name, tensor in tensors_of(folder, _is_expert).items():
        layer, *part = _EXPERT.search(name).groups()
        layers.setdefault(int(layer), {})[tuple(part)] = tensor
    is_usual = all(
        {part for part, kind in layer if kind == "weight"} == {"gate_proj", "up_proj", "down_proj"}
        and len({tensor.shape[0] for tensor in layer.values()}) == 1
        for layer in layers.values()
    )
    return layers if is_usual and _model_type(folder) not in _OWN_BLOCK else {}


def _model_type(folder: Path) -> str:
    config = folder / "config.json"
    return str(json.loads(config.read_text(encoding="utf-8")).get("model_type")) if config.exists() else ""


def _is_expert(name: str) -> bool:
    return "mtp" not in name.split(".") and _EXPERT.search(name) is not None


def _is_table(name: str) -> bool:
    return _QWEN in name or _DEEPSEEK in name


def tensors_of(folder: Path, is_wanted: Callable[[str], bool] = _is_table) -> dict[str, Tensor]:
    """Where these tensors are, by their name in the files of the model."""
    index = folder / _INDEX
    if index.exists():
        names = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        files = {folder / file for name, file in names.items() if is_wanted(name)}
    else:
        files = set(folder.glob("*.safetensors"))
    return {name: tensor for file in sorted(files) for name, tensor in _read_header(file, is_wanted).items()}


def _read_header(file: Path, is_wanted: Callable[[str], bool]) -> dict[str, Tensor]:
    with file.open("rb") as opened:
        length = struct.unpack("<Q", opened.read(8))[0]
        header = json.loads(opened.read(length))
    return {
        name: Tensor(file, 8 + length + (at := facts["data_offsets"])[0], at[1] - at[0], tuple(facts["shape"]), facts["dtype"])
        for name, facts in header.items() if name != "__metadata__" and is_wanted(name)
    }
