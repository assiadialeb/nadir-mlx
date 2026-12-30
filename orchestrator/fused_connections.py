"""The hyper-connections of Qwen4 and Qwen3.8, in two GPU programs instead of about ten (MLX-278).

Between two layers the model keeps four streams of numbers. A hyper-connection normalizes them, reduces
them to a few numbers ("down"), and draws from these how to mix the streams for the next layer ("up") and
how much of its result goes back to each stream ("inject").
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn

from orchestrator.vendor.gpu_programs import hyper_connections as metal

logger = logging.getLogger(__name__)

# Above, the ordinary computation shares the weights between the tokens and wins.
MOST_TOKENS = 16
_STREAMS = 4
_THREADS = 256
_UP_THREADS = 320
_GROUP_MEMORY = 32 * 1024
_NOTES = "_nadir_fused"

_state = {"broken": False}
_proven: set[Any] = set()


class _Layout(NamedTuple):
    """What the programs must know of a connection. The layers are kept to see when one is replaced."""

    down: nn.Module
    up: nn.Module
    inject: nn.Module | None
    dtype: mx.Dtype
    hidden: int
    low: int
    eps: mx.array


def fused(module: nn.Module, streams: mx.array) -> Any:
    """The answer of ``Qwen4ExpGatedResidual``, or None when mlx-vlm must compute it."""
    if _state["broken"] or streams.ndim != 3 or not 1 <= streams.shape[0] * streams.shape[1] <= MOST_TOKENS:
        return None
    layout = _layout_of(module)
    if layout is None or streams.dtype != layout.dtype or streams.shape[2] != _STREAMS * layout.hidden:
        return None
    try:
        mixed, injection = _run(module, layout, streams.reshape(-1, streams.shape[2]))
        proof = (layout.dtype, module.hc_norm.weight.dtype, streams.shape[0] * streams.shape[1], layout.inject is None, layout.down.bits, layout.up.bits)
        if proof not in _proven:
            mx.eval(mixed, injection)  # Metal compiles at the first use: a failure must show here.
            _proven.add(proof)
    except Exception:  # Whatever Metal refuses, the model must still answer.
        _state["broken"] = True
        logger.warning("The fused hyper-connections failed: this model answers at its ordinary speed.", exc_info=True)
        return None
    mixed = mixed.reshape(*streams.shape[:2], layout.hidden)
    if layout.inject is None:
        return mixed
    return mixed, streams, injection.reshape(*streams.shape[:2], _STREAMS)


def _layout_of(module: nn.Module) -> _Layout | None:
    """Asked for each layer and each token: the answer is kept beside the module."""
    down, up = module.get("input_mix_weight_down"), module.get("input_mix_weight_up")
    inject = module.get("block_inject_weight")
    known = module.__dict__.get(_NOTES)
    if known is None or known[0] is not down or known[1] is not up or known[2] is not inject:
        known = module.__dict__[_NOTES] = (down, up, inject, _read_layout(module, down, up, inject))
    return known[3]


def _read_layout(module: nn.Module, down: Any, up: Any, inject: Any) -> _Layout | None:
    norm, hidden = module.hc_norm, module.hidden_size
    # mlx-vlm turns the weights of the norm of some models into 32-bit numbers: the other layers give the format.
    dtype = getattr(getattr(down, "scales", None), "dtype", None)
    layers = [down, up] if inject is None else [down, up, inject]
    if not mx.metal.is_available() or dtype not in (mx.bfloat16, mx.float16) or norm.weight.dtype not in (dtype, mx.float32):
        return None
    if module.hc_count != _STREAMS or norm.group_size != hidden or not all(_is_supported(layer, dtype) for layer in layers):
        return None
    low = down.scales.shape[0]
    chunks = _chunks(up.bits, low)
    fits = (
        hidden % 64 == 0 and low % 64 == 0 and chunks <= _UP_THREADS
        # Each threadgroup stores one strip of 256 numbers of its stream: there must be enough of them.
        and -(-hidden // _THREADS) <= min(low // (8 * rows) for rows in (1, 2, 4)) + (inject is not None)
        and hidden * 2 + 32 <= _GROUP_MEMORY and low * 2 + 128 * (chunks + 1) * 4 <= _GROUP_MEMORY
    )
    return _Layout(down, up, inject, dtype, hidden, low, mx.array([norm.eps], dtype=mx.float32)) if fits else None


def _is_supported(layer: Any, dtype: mx.Dtype) -> bool:
    return (
        type(layer) is nn.QuantizedLinear and layer.mode == "affine" and layer.bits in (4, 5, 6, 8)
        and layer.group_size in (32, 64) and "bias" not in layer and layer.scales.dtype == dtype
    )


def _chunks(bits: int, low: int) -> int:
    """In how many pieces a row of the "up" weights is read: two packs of numbers each."""
    return low // (2 * {5: 8, 6: 4}.get(bits, 32 // bits))


@lru_cache(maxsize=1)
def _is_max_chip() -> bool:
    return str(mx.device_info().get("architecture", "")).endswith("s")


def _shares(tokens: int) -> tuple[int, int]:
    """Rows of "down" for each simdgroup, and results of "up" for each threadgroup: set by measuring on M5."""
    if _is_max_chip():
        return (1, 32) if tokens == 1 else (2 if tokens < 4 else 4, 128)
    return 1 if tokens <= 2 else 2, 32


@lru_cache(maxsize=2)
def _program(name: str) -> Any:
    takes, gives, source = {
        "norm_and_down": (
            ["x", "w", "eps", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"], ["xn", "parts"], metal.NORM_AND_DOWN,
        ),
        "up_and_mix": (["xn", "parts", "up_w", "up_s", "up_b"], ["mixed", "inj"], metal.UP_AND_MIX),
    }[name]
    return mx.fast.metal_kernel(name=f"nadir_{name}", input_names=takes, output_names=gives, source=source, header=metal.HEADER)


def _run(module: nn.Module, layout: _Layout, x: mx.array) -> tuple[mx.array, mx.array]:
    down, up, inject, dtype, hidden, low, eps = layout
    # Without "inject" the program still wants weights: it does not read them.
    last = down if inject is None else inject
    tokens, width = x.shape
    rows, results = _shares(tokens)
    sizes = [("T", dtype), ("K", width), ("H", hidden), ("R", low), ("HC", _STREAMS), ("INJ", int(inject is not None))]
    normed, parts = _program("norm_and_down")(
        inputs=[x, module.hc_norm.weight, eps, *_weights(down), *_weights(last)],
        template=[
            *sizes, ("BITS_D", down.bits), ("GS_D", down.group_size), ("BITS_I", last.bits), ("GS_I", last.group_size), ("RPS", rows),
        ],
        grid=(_THREADS, _STREAMS * (low // (8 * rows) + int(inject is not None)), tokens), threadgroup=(_THREADS, 1, 1),
        output_shapes=[(tokens, width), (tokens, _STREAMS, low + _STREAMS)], output_dtypes=[dtype, mx.float32],
    )
    chunks = _chunks(up.bits, low)
    threads = _UP_THREADS // chunks * chunks
    mixed, injection = _program("up_and_mix")(
        inputs=[normed, parts, *_weights(up)],
        template=[*sizes, ("BITS_U", up.bits), ("GS_U", up.group_size), ("NO", results), ("TGS", threads)],
        grid=(threads, width // results, tokens), threadgroup=(threads, 1, 1),
        output_shapes=[(tokens, hidden), (tokens, _STREAMS)], output_dtypes=[dtype, dtype],
    )
    return mixed, injection


def _weights(layer: nn.Module) -> tuple[mx.array, mx.array, mx.array]:
    return layer.weight, layer.scales, layer.biases
