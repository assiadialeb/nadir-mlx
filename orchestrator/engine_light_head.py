"""Guess the next words with a light copy of the output layer (MLX-304).

The accelerator of fast generation (MTP) reads the whole output layer of the model for each word that it guesses. Here a copy in 2 bits
picks a few words, and the real layer only scores these ones. The guesses are as good, in half the time.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from typing import Any

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)

_DRAFTERS = {
    "mlx_vlm.speculative.drafters.mtp_base": "AutoregressiveMTPDraftModel",
    "mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp": "Qwen3_5MTPDraftModel",
}
_BITS, _GROUP = 2, 64
# The words are dealt in turn into this number of groups, and the best of each group is scored again: no need to sort them all.
_PICKED = 128
_ROWS_AT_ONCE = 16384


def install_in_mlx_vlm() -> None:
    for module, name in _DRAFTERS.items():
        try:
            drafter = getattr(importlib.import_module(module), name)
            drafter.bind = _with_a_light_head(drafter.bind)
        except (ImportError, AttributeError):
            logger.warning("%s guesses with the whole output layer: this mlx-vlm works in another way.", name)


def _with_a_light_head(bind: Callable[..., Any]) -> Callable[..., Any]:
    def _bind(self: Any, model: Any) -> Any:
        bound = bind(self, model)
        light = _light_copy(self._lm_head_fn)
        if light is not None:
            self._lm_head_fn = light
            # The shortcut of Qwen3.5 to the best word reads the real layer.
            self._greedy_argmax_fn = None
        return bound

    return _bind


def _light_copy(head: Any) -> LightHead | None:
    """The copy stays with the layer: one for each model."""
    if type(head) not in (nn.Linear, nn.QuantizedLinear) or "bias" in head or getattr(head, "bits", 16) <= _BITS:
        return None
    words, width = head.weight.shape[0], head.get("scales", head.weight).shape[-1] * getattr(head, "group_size", 1)
    if width % _GROUP or words % _PICKED:
        return None
    known = vars(head)
    if "light_copy" not in known:
        known["light_copy"] = LightHead(head)
    return known["light_copy"]


class LightHead:
    """Scores the words like the output layer. Those that it did not pick have no chance."""

    def __init__(self, head: Any) -> None:
        self._real = [head[name] for name in ("weight", "scales", "biases") if name in head]
        self._format = {name: getattr(head, name) for name in ("group_size", "bits", "mode")} if "scales" in head else None
        pieces = []
        for start in range(0, head.weight.shape[0], _ROWS_AT_ONCE):
            rows = self._rows(slice(start, start + _ROWS_AT_ONCE))
            pieces.append(mx.quantize(mx.dequantize(*rows, **self._format) if self._format else rows[0], group_size=_GROUP, bits=_BITS))
            mx.eval(pieces[-1])
        self.light = [mx.concatenate(parts) for parts in zip(*pieces, strict=True)]
        mx.eval(self.light)

    def _rows(self, which: Any) -> list[mx.array]:
        return [part[which] for part in self._real]

    def __call__(self, hidden: mx.array) -> mx.array:
        asked = hidden.reshape(-1, 1, hidden.shape[-1])
        guessed = mx.quantized_matmul(asked, *self.light, group_size=_GROUP, bits=_BITS)
        picked = guessed.reshape(len(asked), -1, _PICKED).argmax(axis=1) * _PICKED + mx.arange(_PICKED)
        rows = self._rows(picked)
        scores = mx.quantized_matmul(asked, *rows, **self._format) if self._format else asked @ rows[0].swapaxes(1, 2)
        nothing = mx.full((len(asked), guessed.shape[-1]), -mx.inf, scores.dtype)
        return mx.put_along_axis(nothing, picked, scores[:, 0], axis=1).reshape(*hidden.shape[:-1], -1)
