"""Guess the next words with a light copy of the output layer (MLX-304).

The accelerator of fast generation (MTP) reads the whole output layer of the model for each word that it guesses. The model checks each
guess with the real layer: a copy in 3 bits guesses as well, and is read faster.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

_DRAFTERS = {
    "mlx_vlm.speculative.drafters.mtp_base": "AutoregressiveMTPDraftModel",
    "mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp": "Qwen3_5MTPDraftModel",
}
_BITS, _GROUP = 3, 64
# With 4 bits, the copy is not much smaller: no gain on Qwen3.8-Flash-Next.
_ALREADY_LIGHT = 4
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


def _light_copy(head: Any) -> Any | None:
    """The copy stays with the layer: one for each model."""
    import mlx.nn as nn

    if type(head) not in (nn.Linear, nn.QuantizedLinear) or "bias" in head or getattr(head, "bits", 16) <= _ALREADY_LIGHT:
        return None
    if head.get("scales", head.weight).shape[-1] * getattr(head, "group_size", 1) % _GROUP:
        return None
    known = vars(head)
    if "light_copy" not in known:
        known["light_copy"] = _compress(head)
    return known["light_copy"]


def _compress(head: Any) -> Any:
    import mlx.core as mx
    import mlx.nn as nn

    names, pieces = ("weight", "scales", "biases"), []
    for start in range(0, head.weight.shape[0], _ROWS_AT_ONCE):
        rows = [head[name][start : start + _ROWS_AT_ONCE] for name in names if name in head]
        if "scales" in head:
            rows = [mx.dequantize(*rows, group_size=head.group_size, bits=head.bits, mode=head.mode)]
        pieces.append(mx.quantize(rows[0], group_size=_GROUP, bits=_BITS))
        mx.eval(pieces[-1])
    light = nn.QuantizedLinear(_GROUP, 1, bias=False, group_size=_GROUP, bits=_BITS)
    light.update({name: mx.concatenate(parts) for name, parts in zip(names, zip(*pieces, strict=True), strict=True)})
    mx.eval(light.parameters())
    return light
