"""A model shared by several Macs, in mlx-lm: its server only cuts it into equal parts (MLX-270)."""

from __future__ import annotations

import importlib
from typing import Any


def install_in_mlx_lm(server: Any, parts: str) -> None:
    """``parts``: the layers of each Mac, the one that answers first, as ``46,18``."""
    layers = [int(part) for part in parts.split(",")]
    mixin = importlib.import_module("mlx_lm.models.pipeline").PipelineMixin
    pipeline = mixin.pipeline

    def _pipeline(self: Any, group: Any, split: list[int] | None = None) -> None:
        pipeline(self, group, split or layers)

    mixin.pipeline = _pipeline
    server.sharded_load = _ready_together(server.sharded_load)


def _ready_together(load: Any) -> Any:
    """macOS stops a GPU program after a few seconds, even when it only waits for another Mac (MLX-296).

    The first use of the GPU prepares all the weights: 18 seconds for 180 GB. So each Mac does it alone, then they wait
    for each other without the GPU.
    """
    mx = importlib.import_module("mlx.core")

    def _load(*args: Any, **options: Any) -> Any:
        loaded = load(*args, **options)
        mx.eval(mx.random.state[0] + 1)
        mx.eval(mx.distributed.all_sum(mx.array(1.0), stream=mx.cpu))
        return loaded

    return _load
