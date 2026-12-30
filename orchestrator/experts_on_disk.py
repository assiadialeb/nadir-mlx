"""A model larger than the memory: a part of its experts stays on the disk (MLX-299, ADR 012).

Each word asks a few experts of each layer. A fixed number of them are in memory, the last ones used; the others
are read from the files of the model when a word asks them. The numbers are those of the experts all in memory.
"""

from __future__ import annotations

import fcntl
import importlib
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from orchestrator.disk_tables import EXPERTS_ENV, Tensor, experts_of

logger = logging.getLogger(__name__)

_READS_AT_ONCE = 32
_OLD = 1  # Before the first call.
_MOST_SPARE_MEMORY = 4 * 1024**3  # mlx keeps what it freed: many GB after a long text.
_NO_CACHE = getattr(fcntl, "F_NOCACHE", None)  # macOS must not keep a second copy of what is read. Not on Linux.


class ExpertsOnDisk:
    """In place of a ``SwitchGLU``. It keeps this block, with ``places`` experts in it instead of all."""

    def __init__(self, block: Any, tensors: dict[tuple[str, str], Tensor], places: int, disk: Disk) -> None:
        count = block.gate_proj.weight.shape[0]
        self.kept = block
        self._parts = [(tensor, _with_places(block[layer], kind, tensor, places)) for (layer, kind), tensor in tensors.items()]
        block.num_experts = places
        self._disk, self._places, self._calls, self._last = disk, places, _OLD, mx.array(0)
        self._place_of = np.full(count, -1, np.int32)
        self._expert_in = np.full(places, -1, np.int32)
        self._used = np.zeros(places, np.int64)  # The call that used each place the last time: 0 when it is empty.

    def __call__(self, x: mx.array, indices: mx.array, *more: Any, **named: Any) -> mx.array:
        mx.eval(indices, self._last)  # The answer before this one may still read the places that change.
        asked = np.array(indices)
        needed, times = np.unique(asked, return_counts=True)
        if needed.size <= self._places:
            self._bring(needed)
            y = self.kept(x, mx.array(self._place_of[asked]))
        else:
            y = self._in_turns(x, asked, needed, times)
        self._last = y
        return self.kept._combine(y, *more, **named) if more or named else y

    def _in_turns(self, x: mx.array, asked: np.ndarray, needed: np.ndarray, times: np.ndarray) -> mx.array:
        """A long text asks more experts than there are places: those in memory answer first, then the others, some at a time."""
        is_here = self._place_of[needed] >= 0
        others = needed[~is_here][np.argsort(times[~is_here], kind="stable")]
        turns = np.array_split(others, -(-others.size // max(self._places // 4, 1)))
        words, flat, found, where = x.reshape(-1, x.shape[-1]), asked.reshape(-1), [], []
        for turn in [needed[is_here], *turns] if is_here.any() else turns:
            self._bring(turn)
            at = np.flatnonzero(np.isin(flat, turn))
            answers = self.kept(words[mx.array(at // asked.shape[-1])], mx.array(self._place_of[flat[at]])[:, None])[:, 0]
            mx.eval(answers)
            found.append(answers)
            where.append(at)
            if turn is not turns[-1] and turn[0] in others:
                self._used[self._place_of[turn]] = _OLD  # The next turn takes these places: the usual experts keep theirs.
        return mx.concatenate(found)[mx.array(np.argsort(np.concatenate(where)))].reshape(*asked.shape, -1)

    def _bring(self, needed: np.ndarray) -> None:
        """Read the missing experts, in the places of those not used for the longest time."""
        self._calls += 1
        is_here = self._place_of[needed] >= 0
        self._used[self._place_of[needed[is_here]]] = self._calls
        missing = needed[~is_here]
        if not missing.size:
            return
        places = np.argpartition(self._used, missing.size - 1)[: missing.size]
        gone = self._expert_in[places]
        self._place_of[gone[gone >= 0]] = -1
        self._disk.read([
            (tensor, expert, memory[place * len(memory) // self._places : (place + 1) * len(memory) // self._places])
            for expert, place in zip(missing.tolist(), places.tolist(), strict=True) for tensor, memory in self._parts
        ])
        self._expert_in[places], self._place_of[missing], self._used[places] = missing, places, self._calls


class Disk:
    """The files of the model, read by several readers at once."""

    def __init__(self) -> None:
        self._files: dict[Path, int] = {}
        self._readers = ThreadPoolExecutor(_READS_AT_ONCE, thread_name_prefix="nadir-experts")

    def read(self, wanted: list[tuple[Tensor, int, memoryview]]) -> None:
        """Each one: a tensor, the number of the expert in it, and where its bytes go."""
        work = [
            self._readers.submit(_read, self._file(tensor.path), memory, tensor.start + expert * len(memory))
            for tensor, expert, memory in wanted
        ]
        for one in work:
            one.result()

    def _file(self, path: Path) -> int:
        if path not in self._files:
            self._files[path] = os.open(path, os.O_RDONLY)
            if _NO_CACHE is not None:
                fcntl.fcntl(self._files[path], _NO_CACHE, 1)
        return self._files[path]


def _read(file: int, memory: memoryview, start: int) -> None:
    done = 0
    while done < len(memory):  # A read can stop before the end.
        got = os.preadv(file, [memory[done:]], start + done)
        if not got:
            raise OSError("A file of the model is shorter than expected.")
        done += got


def _with_places(layer: Any, kind: str, tensor: Tensor, places: int) -> memoryview:
    """Give the layer room for ``places`` experts, and say where their bytes are."""
    whole = layer[kind]
    if whole.shape != tensor.shape or whole.nbytes != tensor.size:
        raise ValueError(f"The experts of this model cannot stay on the disk: {kind} changes when it is loaded.")
    room = mx.zeros((places, *whole.shape[1:]), getattr(mx, f"uint{8 * whole.itemsize}"))  # numpy does not know bfloat16.
    layer[kind] = room.view(whole.dtype)  # The same memory.
    mx.eval(room, layer[kind])
    return memoryview(np.array(room, copy=False).reshape(-1).view(np.uint8))


def install_in_mlx_vlm(folder: Path) -> None:
    """When Nadir starts a model that is larger than the free memory."""
    on_disk = int(os.environ.get(EXPERTS_ENV) or 0)
    if not on_disk:
        return
    utils = importlib.import_module("mlx_vlm.utils")
    ordinary = utils.evaluate_model

    def _evaluate(model: Any, *given: Any, **named: Any) -> Any:
        leave_on_disk(model, folder, on_disk)
        return ordinary(model, *given, **named)

    utils.evaluate_model = _evaluate  # The weights are known at this moment, and not read yet.


def leave_on_disk(model: Any, folder: Path, on_disk: int) -> None:
    mx.set_cache_limit(_MOST_SPARE_MEMORY)
    experts, disk = experts_of(folder), Disk()
    total = sum(tensor.size for tensors in experts.values() for tensor in tensors.values())
    owners = {
        path: owner for path, owner in model.named_modules() if "switch_mlp" in owner and "mtp" not in path.split(".")
    }
    for path, owner in owners.items():
        tensors = experts[int(path.split("layers.")[1].split(".")[0])]
        count = tensors["gate_proj", "weight"].shape[0]
        owner.switch_mlp = ExpertsOnDisk(owner.switch_mlp, tensors, count * (total - on_disk) // total, disk)
    logger.info("%.0f of %.0f GB of experts stay on the disk.", on_disk / 1024**3, total / 1024**3)
