"""The experts of a layer, in two GPU programs instead of four or more (MLX-283).

A model with experts sends each token to a few of them. For these, mlx-lm and mlx-vlm launch one program for
each of the three sets of weights ("gate", "up", "down") and one for the activation. Most families share this
block: what is here serves them all.

The usual activation (SwiGLU) is inside the first program. A family with another one computes it itself, between
the two programs: that is one more, and any formula fits (MLX-286).
"""

from __future__ import annotations

import logging
import math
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
# How many numbers one set of weights of an expert may have (measured on M5 Ultra, MLX-286). In larger experts the
# computation itself takes the time, and the engine is as fast or faster.
MOST_NUMBERS = 5_000_000
# With constants the engine launches three programs more: larger experts still win, for a few of them at once.
_MOST_LARGE_EXPERTS = 16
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
    activation: Any  # None when it is inside the program.
    most_experts: float  # For all the tokens together.
    down: Any
    down_weights: tuple[mx.array, ...]


def fused(block: nn.Module, x: mx.array, indices: mx.array) -> Any:
    """What each chosen expert answers to each token, or None when mlx-vlm must compute it."""
    tokens = x.size // x.shape[-1]
    if _state["broken"] or block.training or indices.shape[:-1] != x.shape[:-1] or not 1 <= tokens <= MOST_TOKENS:
        return None
    layout = layout_of(block)
    if layout is None or (x.dtype, x.shape[-1]) != (layout.dtype, layout.hidden) or indices.size > layout.most_experts:
        return None
    try:
        y = _run(layout, x.reshape(tokens, layout.hidden), indices)
        if y is None:
            return None
        proof = (layout.dtype, layout.hidden, layout.inner, layout.gate_and_up, layout.down)
        if proof not in _proven:
            mx.eval(y)  # The first use compiles the programs: what Metal refuses must show here.
            _proven.add(proof)
    except Exception:  # The model must answer in any case.
        _state["broken"] = True
        logger.warning("The fused experts failed: this model answers at its ordinary speed.", exc_info=True)
        return None
    return y.reshape(*indices.shape, layout.hidden)


def layout_of(block: nn.Module) -> _Layout | None:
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
    linear, usual = getattr(library, "QuantizedSwitchLinear", None), getattr(library, "SwiGLU", None)
    activation = getattr(block, "activation", None)
    if not mx.metal.is_available() or not callable(activation):
        return None
    if not all(type(layer) is linear for layer in (gate, up, down)):
        return None
    constants = "bias" in gate
    if ("bias" in up, "bias" in down) != (constants, constants):
        return None
    inner, hidden = gate.output_dims, down.output_dims
    dtype = down.scales.dtype if down.mode == "affine" else mx.bfloat16
    if not all(_is_supported(layer, dtype) for layer in (gate, up, down)):
        return None
    if (gate.mode, gate.bits, gate.group_size, gate.weight.shape) != (up.mode, up.bits, up.group_size, up.weight.shape):
        return None
    if gate.input_dims != hidden or down.input_dims != inner:
        return None
    is_large = hidden * inner > MOST_NUMBERS
    if is_large and not constants:
        return None
    is_usual = type(activation) is usual
    first = "gate_and_up" if is_usual else "gate_then_up"
    return _Layout(
        dtype, hidden, inner,
        _program(first, format_of(gate, hidden), constants), (*_first(gate), *_first(up)),
        None if is_usual else activation, _MOST_LARGE_EXPERTS if is_large else math.inf,
        _program("down", format_of(down, inner), constants), _first(down),
    )


def _is_supported(layer: Any, dtype: mx.Dtype) -> bool:
    if "global_scale" in layer or ("bias" in layer and layer.bias.dtype != dtype) or layer.output_dims % 8:
        return False
    if layer.mode == "mxfp4":
        return dtype == mx.bfloat16
    return (
        layer.mode == "affine" and layer.bits in (3, 4, 5, 6, 8) and layer.group_size in (32, 64, 128)
        and dtype in (mx.bfloat16, mx.float16) and layer.scales.dtype == dtype and layer.biases.dtype == dtype
    )


def format_of(layer: Any, size: int) -> tuple[int, int, bool, bool]:
    """What a program must know of the weights: their bits, their groups, if all is read at once, if they are floats."""
    return layer.bits, layer.group_size, size % numbers_at_once(layer.bits) == 0, layer.mode == "mxfp4"


def numbers_at_once(bits: int) -> int:
    """How many numbers mlx reads at once in its fast program."""
    return 64 * {3: 8, 5: 8, 6: 4}.get(bits, 32 // bits)


def _first(layer: nn.Module) -> tuple[mx.array, ...]:
    """The weights, shown to mlx as those of the first expert only.

    The programs find the other experts from there. mlx counts the size of what a program receives, and
    interrupts the GPU after some 50 MB: with all the experts, that is after each program.
    """
    offsets = (layer.biases,) if layer.mode == "affine" else ()
    constants = (layer.bias,) if "bias" in layer else ()
    return tuple(_first_of(array) for array in (layer.weight, layer.scales, *offsets, *constants))


def _first_of(array: mx.array) -> mx.array:
    first = array[:1]
    mx.eval(array, first)
    whole, part = memoryview(array), memoryview(first)
    return first if whole.c_contiguous and part.c_contiguous and _address(whole) == _address(part) else array


def _address(view: memoryview) -> int:
    return np.frombuffer(view, dtype=np.uint8).ctypes.data


@lru_cache(maxsize=None)
def _program(name: str, weights: tuple[int, int, bool, bool], constants: bool) -> Any:
    parts, gives, source = {
        "gate_and_up": (("gate_", "up_"), ["y"], metal.GATE_AND_UP),
        "gate_then_up": (("gate_", "up_"), ["gate", "up"], metal.GATE_THEN_UP),
        "down": (("down_",), ["y"], metal.DOWN),
    }[name]
    bits, group, fast, is_float = weights
    takes = ["x", "experts", *(part + kind for part in parts for kind in kinds(is_float, constants))]
    return mx.fast.metal_kernel(
        name=f"nadir_{name}_{bits}_{group}_{int(fast)}" + "_f" * is_float + "_c" * constants, input_names=takes, output_names=gives,
        source=metal.with_constants(source, constants, is_float), header=metal.header(*weights),
    )


def kinds(is_float: bool, constants: bool) -> str:
    """The arrays of a layer: its weights, their scales, their offsets, and the constants that are added at the end."""
    return "ws" + "b" * (not is_float) + "c" * constants


def _activated(layout: _Layout, gate: mx.array, up: mx.array, indices: mx.array) -> Any:
    """The formula of the family, on what the engine would give it. None when the second program cannot take it."""
    shape = (*indices.shape, 1, layout.inner)
    y = layout.activation(up.reshape(*shape), gate.reshape(*shape))
    return y if y.dtype == layout.dtype and y.size == gate.size else None


def _run(layout: _Layout, x: mx.array, indices: mx.array) -> Any:
    experts = indices.reshape(-1).astype(mx.uint32)
    routes = experts.size
    outputs = 1 if layout.activation is None else 2
    values = layout.gate_and_up(
        inputs=[x, experts, *layout.gate_and_up_weights],
        template=[
            ("T", layout.dtype), ("K", layout.hidden), ("NI", layout.inner), ("ROUTES", indices.shape[-1]),
            ("RPS", _GATE_ROWS),
        ],
        grid=(32, routes * layout.inner // _GATE_ROWS, 1), threadgroup=(32, 2, 1),
        output_shapes=[(routes, layout.inner)] * outputs, output_dtypes=[layout.dtype] * outputs,
    )
    y = values[0] if layout.activation is None else _activated(layout, *values, indices)
    if y is None:
        return None
    return layout.down(
        inputs=[y, experts, *layout.down_weights],
        template=[("T", layout.dtype), ("K", layout.inner), ("N", layout.hidden), ("RPS", _DOWN_ROWS)],
        grid=(32, routes * layout.hidden // _DOWN_ROWS, 1), threadgroup=(32, 2, 1),
        output_shapes=[(routes, layout.hidden)], output_dtypes=[layout.dtype],
    )[0]
