"""Give each Mac its own number of layers, in mlx-lm: its server only cuts a model into equal parts (MLX-270)."""

from __future__ import annotations

import importlib
from typing import Any


def install_in_mlx_lm(parts: str) -> None:
    """``parts``: the layers of each Mac, the one that answers first, as ``46,18``."""
    layers = [int(part) for part in parts.split(",")]
    mixin = importlib.import_module("mlx_lm.models.pipeline").PipelineMixin
    pipeline = mixin.pipeline

    def _pipeline(self: Any, group: Any, split: list[int] | None = None) -> None:
        pipeline(self, group, split or layers)

    mixin.pipeline = _pipeline
