"""The compressed tables of Qwen4 and Qwen3.8 stay on the disk: only the lines of each word are read (MLX-298).

mlx-vlm does it for the tables that are not compressed. The numbers are the same as with the tables in memory.
"""

from __future__ import annotations

import fcntl
import importlib
import logging
import os
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from orchestrator.disk_tables import ENV, Tensor, tensors_of

logger = logging.getLogger(__name__)

# A disk answers many small reads at once much faster than one by one: 10 ms for a word, then 1.5 ms.
_READS_AT_ONCE = 64
_NAMES = ("weight", "scales", "biases")
_TYPES = {"U32": np.dtype("<u4"), "BF16": np.dtype("<u2")}


class LinesOnDisk:
    """In place of a ``ShardedEmbedding``. ``shards``: the three tensors of each part of the table."""

    def __init__(self, shards: list[tuple[Tensor, ...]], dims: int) -> None:
        self.dims = dims
        self._shards = shards
        self._starts = np.cumsum([0, *(shard[0].shape[0] for shard in shards)]).tolist()
        weight, scales, _biases = shards[0]
        self._format = {"bits": 32 * weight.shape[1] // dims, "group_size": dims // scales.shape[1]}
        self._widths = [tensor.size // tensor.shape[0] for tensor in shards[0]]
        self._files = {tensor.path: _open(tensor) for shard in shards for tensor in shard}
        self._readers = ThreadPoolExecutor(_READS_AT_ONCE, thread_name_prefix="nadir-tables")

    def __call__(self, indices: mx.array) -> mx.array:
        lines, back = np.unique(np.asarray(indices).reshape(-1), return_inverse=True)
        if lines.size and (lines[0] < 0 or lines[-1] >= self._starts[-1]):
            raise IndexError("embedding index is outside the sharded vocabulary")
        parts = [
            mx.array(np.frombuffer(read, dtype=_TYPES[tensor.dtype]).reshape(lines.size, -1))
            for tensor, read in zip(self._shards[0], self._read(lines.tolist()), strict=True)
        ]
        weight, scales, biases = parts[0], *(part.view(mx.bfloat16) for part in parts[1:])
        found = mx.dequantize(weight, scales, biases, **self._format)
        return found[mx.array(back.astype(np.int32))].reshape(*indices.shape, self.dims)

    def _read(self, lines: list[int]) -> list[bytearray]:
        """The bytes of these lines, for each of the three tensors."""
        found = [bytearray(width * len(lines)) for width in self._widths]
        views = [memoryview(bytes_) for bytes_ in found]

        def read(at: int, name: int) -> None:
            width = self._widths[name]
            for place in range(at, len(lines), step):
                part = bisect_right(self._starts, lines[place]) - 1
                tensor = self._shards[part][name]
                where = tensor.start + (lines[place] - self._starts[part]) * width
                if os.preadv(self._files[tensor.path], [views[name][place * width : (place + 1) * width]], where) != width:
                    raise OSError(f"{tensor.path.name} is shorter than expected.")

        step = _READS_AT_ONCE
        work = [self._readers.submit(read, at, name) for at in range(min(step, len(lines))) for name in range(len(_NAMES))]
        for one in work:
            one.result()
        return found


def _open(tensor: Tensor) -> int:
    file = os.open(tensor.path, os.O_RDONLY)
    if hasattr(fcntl, "F_RDAHEAD"):
        fcntl.fcntl(file, fcntl.F_RDAHEAD, 0)  # The next lines are for other words.
    return file


def install_in_mlx_vlm() -> None:
    """When Nadir starts the model in economy."""
    if os.environ.get(ENV) != "1":
        return
    storage = importlib.import_module("mlx_vlm.models.qwen4_exp.ple_storage")
    ordinary = storage.offload_ngram_embeddings

    def _offload(model: Any, weights: dict[str, mx.array], sources: dict[str, tuple[str, int]]) -> None:
        ordinary(model, weights, sources)
        _leave_on_disk(model, weights, sources)

    storage.offload_ngram_embeddings = _offload


def _leave_on_disk(model: Any, weights: dict[str, mx.array], sources: dict[str, tuple[str, int]]) -> None:
    found = None
    for number, layer in enumerate(model.language_model.layers):
        words = getattr(getattr(layer, "ple", None), "ple_embedding", None)
        table = getattr(words, "ngram_embedding", None)
        prefix = f"language_model.model.layers.{number}.ple.ple_embedding.ngram_embedding.shards."
        if f"{prefix}0.scales" not in weights:
            continue
        found = tensors_of(Path(model.config.model_path)) if found is None else found
        names = [f"{prefix}{part}" for part in range(len(table.shards))]
        words.ngram_embedding = LinesOnDisk(
            [tuple(found[sources[f"{name}.weight"][0].removesuffix("weight") + kind] for kind in _NAMES) for name in names], table.dims,
        )
        for name in names:
            for kind in _NAMES:
                del weights[f"{name}.{kind}"]
        logger.info("The tables of layer %s stay on the disk.", number)
