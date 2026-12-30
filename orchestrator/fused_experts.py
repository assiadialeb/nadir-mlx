"""The experts of a layer, in two GPU programs instead of four or more (MLX-283).

A model with experts sends each token to a few of them. For these, mlx-lm and mlx-vlm launch one program for
each of the three sets of weights ("gate", "up", "down") and one for the activation. Most families share this
block: what is here serves them all.
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from orchestrator.vendor.gpu_programs import experts as metal

logger = logging.getLogger(__name__)

# Above, the ordinary computation sorts the tokens by expert and wins.
MOST_TOKENS = 8
# How many results each half of a threadgroup computes, set by measuring on M5.
_GATE_ROWS, _DOWN_ROWS = 2, 4
_NOTES = "_nadir_experts"
_state = {"broken": False}
_proven: set[Any] = set()


class _Layout(NamedTuple):
    """What the programs must know of a block of experts."""

    dtype: mx.Dtype
    hidden: int
    inner: int
    gate_and_up: Any
    gate_and_up_weights: tuple[mx.array, ...]
    down: Any
    down_weights: tuple[mx.array, ...]


def fused(block: nn.Module, x: mx.array, indices: mx.array) -> Any:
    """What each chosen expert answers to each token, or None when mlx-vlm must compute it."""
    tokens = x.size // x.shape[-1]
    if _state["broken"] or block.training or indices.shape[:-1] != x.shape[:-1] or not 1 <= tokens <= MOST_TOKENS:
        return None
    layout = _layout_of(block)
    if layout is None or (x.dtype, x.shape[-1]) != (layout.dtype, layout.hidden):
        return None
    try:
        y = _run(layout, x.reshape(tokens, layout.hidden), indices)
        proof = (layout.dtype, layout.hidden, layout.inner, layout.gate_and_up, layout.down)
        if proof not in _proven:
            mx.eval(y)  # The first use compiles the programs: what Metal refuses must show here.
            _proven.add(proof)
    except Exception:  # The model must answer in any case.
        _state["broken"] = True
        logger.warning("The fused experts failed: this model answers at its ordinary speed.", exc_info=True)
        return None
    return y.reshape(*indices.shape, layout.hidden)


def _layout_of(block: nn.Module) -> _Layout | None:
    """Asked for each layer and each token: kept beside the block, as long as its weights are the same."""
    layers = [block.get(name) for name in ("gate_proj", "up_proj", "down_proj")]
    weights = [None if layer is None else layer.get("weight") for layer in layers]
    known = block.__dict__.get(_NOTES)
    if known is None or any(old is not new for old, new in zip(known[0], weights, strict=True)):
        known = block.__dict__[_NOTES] = (weights, _read_layout(block, *layers))
    return known[1]


def _read_layout(block: nn.Module, gate: Any, up: Any, down: Any) -> _Layout | None:
    # mlx-lm and mlx-vlm each have their own classes, with the same names. A class derived from them may differ.
    library = sys.modules[type(block).__module__]
    linear, activation = getattr(library, "QuantizedSwitchLinear", None), getattr(library, "SwiGLU", None)
    if not mx.metal.is_available() or type(block.get("activation")) is not activation:
        return None
    if not all(type(layer) is linear for layer in (gate, up, down)):
        return None
    dtype, inner, hidden = down.scales.dtype, gate.output_dims, down.output_dims
    if not all(_is_supported(layer, dtype) for layer in (gate, up, down)):
        return None
    if (gate.bits, gate.group_size, gate.weight.shape) != (up.bits, up.group_size, up.weight.shape):
        return None
    if gate.input_dims != hidden or down.input_dims != inner:
        return None
    return _Layout(
        dtype, hidden, inner,
        _program("gate_and_up", gate.bits, gate.group_size, hidden % _block(gate.bits) == 0), (*_first(gate), *_first(up)),
        _program("down", down.bits, down.group_size, inner % _block(down.bits) == 0), _first(down),
    )


def _is_supported(layer: Any, dtype: mx.Dtype) -> bool:
    return (
        layer.mode == "affine" and layer.bits in (3, 4, 5, 6, 8) and layer.group_size in (32, 64, 128)
        and "bias" not in layer and "global_scale" not in layer
        and dtype in (mx.bfloat16, mx.float16) and layer.scales.dtype == dtype and layer.biases.dtype == dtype
        and layer.output_dims % 8 == 0
    )


def _block(bits: int) -> int:
    """How many numbers mlx reads at once in its fast program."""
    return 64 * {3: 8, 5: 8, 6: 4}.get(bits, 32 // bits)


def _first(layer: nn.Module) -> tuple[mx.array, ...]:
    """The weights, shown to mlx as those of the first expert only.

    The programs find the other experts from there. mlx counts the size of what a program receives, and
    interrupts the GPU after some 50 MB: with all the experts, that is after each program.
    """
    return tuple(_first_of(array) for array in (layer.weight, layer.scales, layer.biases))


def _first_of(array: mx.array) -> mx.array:
    first = array[:1]
    mx.eval(array, first)
    whole, part = memoryview(array), memoryview(first)
    return first if whole.c_contiguous and part.c_contiguous and _address(whole) == _address(part) else array


def _address(view: memoryview) -> int:
    return np.frombuffer(view, dtype=np.uint8).ctypes.data


@lru_cache(maxsize=None)
def _program(name: str, bits: int, group: int, fast: bool) -> Any:
    header = metal.HEADER.replace("__BITS__", str(bits)).replace("__GS__", str(group)).replace("__FAST__", str(int(fast)))
    takes, source = {
        "gate_and_up": (["x", "experts", "gate_w", "gate_s", "gate_b", "up_w", "up_s", "up_b"], metal.GATE_AND_UP),
        "down": (["x", "experts", "w", "s", "b"], metal.DOWN),
    }[name]
    return mx.fast.metal_kernel(
        name=f"nadir_{name}_{bits}_{group}_{int(fast)}", input_names=takes, output_names=["y"], source=source, header=header,
    )


def _run(layout: _Layout, x: mx.array, indices: mx.array) -> mx.array:
    experts = indices.reshape(-1).astype(mx.uint32)
    routes = experts.size
    y = layout.gate_and_up(
        inputs=[x, experts, *layout.gate_and_up_weights],
        template=[("T", layout.dtype), ("K", layout.hidden), ("NI", layout.inner), ("ROUTES", indices.shape[-1]), ("RPS", _GATE_ROWS)],
        grid=(32, routes * layout.inner // _GATE_ROWS, 1), threadgroup=(32, 2, 1),
        output_shapes=[(routes, layout.inner)], output_dtypes=[layout.dtype],
    )[0]
    return layout.down(
        inputs=[y, experts, *layout.down_weights],
        template=[("T", layout.dtype), ("K", layout.inner), ("N", layout.hidden), ("RPS", _DOWN_ROWS)],
        grid=(32, routes * layout.hidden // _DOWN_ROWS, 1), threadgroup=(32, 2, 1),
        output_shapes=[(routes, layout.hidden)], output_dtypes=[layout.dtype],
    )[0]
