"""The whole block of experts of a layer, in three GPU programs instead of about fifteen (MLX-287).

Most families do the same: score each expert, keep the best ones, ask them, and add their answers, each with its
share. Some (Qwen) add one more expert that every token uses. ``fused_experts`` only computes the answers; here
the choice, the shares and the sum are in the programs too. What does not fit stays there, or with the engine.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn

from orchestrator import fused_experts, fused_long_texts
from orchestrator.vendor.gpu_programs import experts as metal

logger = logging.getLogger(__name__)

# One simdgroup of a threadgroup reads one expert.
_MOST_ROUTES = 16
_GATE_ROWS = 2
_NOTES = "_nadir_expert_block"
_state = {"broken": False}
_proven: set[Any] = set()


class Family(NamedTuple):
    """How a family names the parts of its block."""

    score: str = "gate"
    experts: str = "switch_mlp"
    routes: str = "top_k"
    # Do the shares of the chosen experts add up to 1? Or the name of the setting that says it.
    only_chosen: bool | str = "norm_topk_prob"
    activation: str = "activated"  # The function of ``vendor/gpu_programs/experts.py``.


_USUAL = Family()


class _Layout(NamedTuple):
    dtype: mx.Dtype
    hidden: int
    inner: int
    shared: int  # The size of the expert that every token uses, or 0.
    experts: int
    routes: int
    most_experts: float  # For all the tokens together.
    only_chosen: bool
    scores: mx.array | None  # The weights of the scores, when a program can read them.
    gate_and_up: Any
    gate_and_up_weights: tuple[mx.array, ...]
    down: Any
    down_weights: tuple[mx.array, ...]
    ready: dict[Any, Any]  # For each number of tokens, how to launch the programs.


def fused(block: nn.Module, x: mx.array, family: Family = _USUAL, linear: Any = None) -> Any:
    """The answer of the block, or None when the engine must compute it. ``linear`` computes a layer in its own way."""
    if _state["broken"] or block.training or getattr(block, "sharding_group", None) is not None:
        return None
    if family.experts not in block:  # A part of them is on the disk (MLX-299).
        return None
    tokens = x.size // x.shape[-1]
    if not 1 <= tokens <= fused_experts.MOST_TOKENS:
        return fused_long_texts.experts(block, x, family) if linear is None else None
    layout = _layout_of(block, family)
    if layout is None or (x.dtype, x.shape[-1]) != (layout.dtype, layout.hidden) or tokens * layout.routes > layout.most_experts:
        return None
    try:
        ready = layout.ready.get(x.shape)
        if ready is not None:
            return _run(block, layout, x, family, linear, ready)
        ready = _prepare(layout, x.shape, tokens)
        y = _run(block, layout, x, family, linear, ready)
        proof = (layout.dtype, layout.gate_and_up, layout.down, layout.scores is None, tokens)
        if proof not in _proven:
            mx.eval(y)  # The first use compiles the programs: what Metal refuses must show here.
            _proven.add(proof)
        layout.ready[x.shape] = ready
        return y
    except Exception:  # The model must answer in any case.
        _state["broken"] = True
        logger.warning("The fused blocks of experts failed: this model answers at its ordinary speed.", exc_info=True)
        return None


def _layout_of(block: nn.Module, family: Family) -> _Layout | None:
    """Asked for each layer and each token: kept beside the block, as long as its weights are the same."""
    weights = block[family.score].get("weight"), block[family.experts].down_proj.get("weight")
    known = block.__dict__.get(_NOTES)
    if known is None or known[0] is not weights[0] or known[1] is not weights[1]:
        known = block.__dict__[_NOTES] = (*weights, _read_layout(block, family))
    return known[2]


def _read_layout(block: nn.Module, family: Family) -> _Layout | None:
    experts, is_usual = fused_experts.layout_of(block[family.experts]), family.activation == "activated"
    if experts is None or "expert_bias" in block or (experts.activation is None) != is_usual:
        return None
    gate, down = block[family.experts].gate_proj, block[family.experts].down_proj
    routes, count = getattr(block, family.routes), gate.weight.shape[0]
    if not (1 <= routes <= min(count, _MOST_ROUTES) and count >= 8):
        return None
    first = {"routed": fused_experts.format_of(gate, experts.hidden)}
    last = {"routed": fused_experts.format_of(down, experts.inner)}
    first_weights, last_weights, size = experts.gate_and_up_weights, experts.down_weights, 0
    shared, opening = block.get("shared_expert"), block.get("shared_expert_gate")
    if shared is not None:
        if not _is_shared_supported(shared, opening, experts):
            return None
        size = shared.gate_proj.scales.shape[0]
        first["shared"] = fused_experts.format_of(shared.gate_proj, experts.hidden)
        first["opening"] = fused_experts.format_of(opening, experts.hidden)
        last["shared"] = fused_experts.format_of(shared.down_proj, size)
        first_weights += (*_weights(shared.gate_proj), *_weights(shared.up_proj), *_weights(opening))
        last_weights += _weights(shared.down_proj)
    only_chosen = family.only_chosen if isinstance(family.only_chosen, bool) else bool(getattr(block, family.only_chosen))
    has_constants = "bias" in gate
    return _Layout(
        experts.dtype, experts.hidden, experts.inner, size, count, routes, experts.most_experts, only_chosen,
        _scores_of(block[family.score], experts),
        _program("gate_and_up", tuple(first.items()), has_constants, family.activation), first_weights,
        _program("down", tuple(last.items()), has_constants), last_weights, {},
    )


def _scores_of(layer: nn.Module, experts: Any) -> mx.array | None:
    fits = type(layer) is nn.Linear and "bias" not in layer and layer.weight.dtype == experts.dtype
    return layer.weight if fits and experts.hidden % 128 == 0 and layer.weight.shape[0] % 4 == 0 else None


def _is_shared_supported(shared: Any, opening: Any, experts: Any) -> bool:
    gate, up, down = (shared.get(name) for name in ("gate_proj", "up_proj", "down_proj"))
    if not all(_is_supported(layer, experts.dtype) for layer in (gate, up, down, opening)):
        return False
    return (
        (gate.bits, gate.group_size, gate.weight.shape) == (up.bits, up.group_size, up.weight.shape)
        and gate.scales.shape[0] % 8 == 0 and down.scales.shape[0] == experts.hidden
        and opening.scales.shape[0] == 1 and opening.scales.size >= 8
    )


def _is_supported(layer: Any, dtype: mx.Dtype) -> bool:
    return (
        type(layer) is nn.QuantizedLinear and layer.mode == "affine" and layer.bits in (3, 4, 5, 6, 8)
        and layer.group_size in (32, 64, 128) and "bias" not in layer and layer.scales.dtype == layer.biases.dtype == dtype
    )


def _weights(layer: Any) -> tuple[mx.array, ...]:
    return layer.weight, layer.scales, layer.biases


@lru_cache(maxsize=None)
def _program(name: str, formats: tuple[tuple[str, tuple[int, int, bool, bool]], ...], has_constants: bool, activation: str = "") -> Any:
    is_shared, is_float = len(formats) > 1, formats[0][1][3]
    kinds = fused_experts.kinds(is_float, has_constants)
    if name == "gate_and_up":
        takes, gives, layers = ["x", "scores"], ["y", "experts", "shares"], ["gate_", "up_"]
        shared_layers, source, header = ["shared_gate_", "shared_up_", "open_"], metal.gate_and_up(is_shared, activation), metal.CHOICE
    else:
        takes, gives, layers = ["x", "experts", "shares"], ["y"], ["down_"]
        shared_layers, source, header = ["shared_down_"], metal.down(is_shared), ""
    takes += [layer + kind for layer in layers for kind in kinds]
    takes += [layer + kind for layer in shared_layers * is_shared for kind in "wsb"]
    title = activation + "_".join(f"{part}{bits}g{group}{'f' * fast}{'m' * floats}" for part, (bits, group, fast, floats) in formats)
    return mx.fast.metal_kernel(
        name=f"nadir_block_{name}_{title}" + "_c" * has_constants, input_names=takes, output_names=gives,
        header=metal.in_namespaces(dict(formats)) + header, source=metal.with_constants(source, has_constants, is_float),
    )


@lru_cache(maxsize=1)
def _score_program() -> Any:
    return mx.fast.metal_kernel(name="nadir_expert_scores", input_names=["x", "weight"], output_names=["scores"], source=metal.SCORE)


def _run(block: nn.Module, layout: _Layout, x: mx.array, family: Family, linear: Any, ready: tuple[Any, Any, Any]) -> mx.array:
    score, first, last = ready
    if layout.scores is not None:
        scores = _score_program()(inputs=[x, layout.scores], **score)[0]
    else:
        layer = block[family.score]
        scores = (layer(x) if linear is None else linear(layer, x)).astype(layout.dtype)
    answers = layout.gate_and_up(inputs=[x, scores, *layout.gate_and_up_weights], **first)
    return layout.down(inputs=[*answers, *layout.down_weights], **last)[0]


def _prepare(layout: _Layout, shape: tuple[int, ...], tokens: int) -> tuple[Any, Any, Any]:
    """All that does not change from one token to the next: Python would take as long as the GPU to say it again."""
    dtype, hidden, inner, shared, count, routes, _most, only_chosen, *_ = layout
    has_shared = int(shared > 0)
    down_rows = 2 if tokens < 4 else 4  # Set by measuring on M5.
    sizes = [("T", dtype), ("NI", inner), ("NS", shared), ("SHARED", has_shared), ("ROUTES", routes), ("TOKENS", tokens)]
    groups = 1 + (shared + routes * inner) // (2 * _GATE_ROWS)
    score = {
        "template": [("T", dtype), ("K", hidden), ("NE", count), ("TOKENS", tokens)],
        "grid": (32, count * tokens, 1), "threadgroup": (32, 4, 1), "output_shapes": [(tokens, count)], "output_dtypes": [dtype],
    }
    first = {
        "template": [*sizes, ("NE", count), ("ONLY_CHOSEN", only_chosen), ("K", hidden), ("RPS", _GATE_ROWS)],
        "grid": (32, 2 * tokens * groups, 1), "threadgroup": (32, 2, 1),
        "output_shapes": [(tokens, routes * inner + shared + has_shared), (tokens, routes), (tokens, routes)],
        "output_dtypes": [dtype, mx.uint32, mx.float32],
    }
    readers = routes + has_shared
    last = {
        "template": [*sizes, ("N", hidden), ("RPS", down_rows)], "grid": (32, readers * tokens * hidden // down_rows, 1),
        "threadgroup": (32, readers, 1), "output_shapes": [shape], "output_dtypes": [dtype],
    }
    return score, first, last
