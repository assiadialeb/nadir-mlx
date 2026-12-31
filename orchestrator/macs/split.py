"""Cut a model that is too big for one Mac: which layers each Mac keeps (MLX-270).

The Macs work one after the other for each word, so the time of a word is the sum of their times. The fastest Macs
take as much as their memory allows, and a Mac that is not needed is left out.
"""

from __future__ import annotations

import contextlib
import json
import re
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

# No path, and none of the signs that Hugging Face reads as a pattern.
_FILE = re.compile(r"[\w-][\w.-]*\.safetensors")
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")
# Left out by the engine when a model is shared: the accelerator and the image part.
_EXPERT = re.compile(r"\.(?:switch_mlp|experts)\.")
_NOT_LOADED = re.compile(r"(?:^|\.)(?:mtp|vision_tower|visual|vision_model|audio_tower)\.")

# In each layer, two Macs that work together exchange what they found. Measured with RDMA: 70 to 100 microseconds.
_SECONDS_TO_AGREE = 80e-6


@dataclass(frozen=True)
class Mac:
    name: str
    room: int  # Bytes that a model can take.
    speed: float  # Bytes read from memory in one second.


@dataclass(frozen=True)
class Weights:
    layers: tuple[int, ...]  # Bytes of each layer.
    shared: int  # What every Mac keeps: the words, the last normalization.
    experts: int = 0  # Bytes of the layers that are only read in part for each word.


@dataclass(frozen=True)
class Part:
    mac: Mac
    layers: int


def can_be_cut(config: dict[str, Any]) -> bool:
    """The engine can load some layers only: each architecture of mlx-lm says it, by the layers that it gives."""
    if not config.get("model_type") or config.get("model_file"):
        return False
    with contextlib.suppress(AttributeError):
        return "pipeline_layers" in _architecture(config).layers.fget.__code__.co_names
    return False


def can_work_together(config: dict[str, Any]) -> bool:
    """The engine can also cut inside each layer (MLX-297)."""
    return can_be_cut(config) and hasattr(_architecture(config), "shard")


def _architecture(config: dict[str, Any]) -> Any:
    # No engine, or an architecture that it does not know. OLMo ends the program when its own package is not there.
    with contextlib.suppress(Exception, SystemExit):
        from mlx_lm.utils import _get_classes

        return _get_classes(config)[0]
    return None


def read_weights(folder: Path) -> Weights:
    """The size of each layer, from the first lines of the files: no weight is loaded. A layer whose file is absent has 0."""
    layers: dict[int, int] = {}
    shared = experts = 0
    for name, size in [*((name, 0) for name in _index(folder)), *_sizes(folder)]:
        if _NOT_LOADED.search(name):
            continue
        if found := _LAYER.search(name):
            layers[int(found[1])] = layers.get(int(found[1]), 0) + size
            experts += size if _EXPERT.search(name) else 0
        else:
            shared += size
    return Weights(tuple(size for _, size in sorted(layers.items())), shared, experts)


def says_where_layers_are(folder: Path) -> bool:
    """The engine needs it to load a part."""
    return bool(_index(folder))


def files_of_part(folder: Path, parts: Sequence[int], rank: int, direct: bool = False) -> set[str]:
    """The files that hold the layers of this Mac, and what every Mac keeps. ``direct``: it has a piece of every layer.

    Raises:
        ValueError: the model does not say which file holds what.
    """
    end = sum(parts[rank:])
    mine = range(sum(parts)) if direct else range(end - parts[rank], end)
    files = {
        file for name, file in _index(folder).items()
        if not _NOT_LOADED.search(name) and (not (found := _LAYER.search(name)) or int(found[1]) in mine)
    }
    if not files or not all(_FILE.fullmatch(file) for file in files):
        raise ValueError("This model does not say which file holds each layer.")
    return files


def _index(folder: Path) -> dict[str, str]:
    """The file of each weight."""
    file = folder / "model.safetensors.index.json"
    try:
        return _read_index(file, file.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


@lru_cache(maxsize=16)
def _read_index(file: Path, _changed: int) -> dict[str, str]:
    return {str(name): str(there) for name, there in json.loads(file.read_text(encoding="utf-8"))["weight_map"].items()}


def _sizes(folder: Path) -> Iterator[tuple[str, int]]:
    for file in folder.glob("*.safetensors"):
        yield from _tensors(file)


def _tensors(file: Path) -> list[tuple[str, int]]:
    with file.open("rb") as stream:
        (length,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(length))
    return [
        (name, tensor["data_offsets"][1] - tensor["data_offsets"][0])
        for name, tensor in header.items() if name != "__metadata__"
    ]


def part_bytes(weights: Weights, parts: Sequence[int], rank: int) -> int:
    """What the Mac of this rank keeps. The engine gives the first layers to the last Mac."""
    end = len(weights.layers) - sum(parts[:rank])
    return weights.shared + sum(weights.layers[end - parts[rank]:end])


def seconds_apart(weights: Weights, speeds: Sequence[float], parts: Sequence[int], read: float) -> float:
    """For one word, one Mac after the other. ``read``: how much of the model a word needs, from 0 to 1."""
    return sum(part_bytes(weights, parts, rank) * read / speed for rank, speed in enumerate(speeds))


def seconds_together(weights: Weights, speeds: Sequence[float], read: float) -> float:
    """For one word, when the Macs work at the same time on equal pieces: the slowest one decides."""
    each = (sum(weights.layers) + weights.shared) * read / len(speeds)
    return each / min(speeds) + len(weights.layers) * _SECONDS_TO_AGREE


def share(weights: Weights, conversations: int, macs: Sequence[Mac]) -> list[Part]:
    """The parts, the first Mac of the list first: it answers the requests, and always has one.

    ``conversations``: bytes that the texts in progress take, for the whole model.

    Raises:
        ValueError: these Macs are too small, even together.
    """
    main, *helpers = macs
    for count in range(len(helpers) + 1):
        chosen = [_fastest(weights, conversations, (main, *others)) for others in combinations(helpers, count)]
        if possible := [plan for plan in chosen if plan]:
            return min(possible, key=lambda plan: plan[0])[1]
    needed = sum(weights.layers) + weights.shared + conversations
    raise ValueError(
        f"This model needs {needed / 1024**3:.0f} GB, and the linked Macs have "
        f"{sum(mac.room for mac in macs) / 1024**3:.0f} GB for it.",
    )


def _fastest(weights: Weights, conversations: int, macs: Sequence[Mac]) -> tuple[float, list[Part]] | None:
    """The best cut for these Macs. The engine gives the first layers to the last Mac."""
    text = conversations / max(1, len(weights.layers))
    best: dict[int, tuple[float, list[Part]]] = {0: (0.0, [])}
    for mac in reversed(macs):
        longer: dict[int, tuple[float, list[Part]]] = {}
        for start, (seconds, parts) in best.items():
            read = weights.shared
            for end in range(start + 1, len(weights.layers) + 1):
                read += weights.layers[end - 1]
                if read + text * (end - start) > mac.room:
                    break
                total = seconds + read / mac.speed
                if end not in longer or total < longer[end][0]:
                    longer[end] = total, [Part(mac, end - start), *parts]
        best = longer
    return best.get(len(weights.layers))
