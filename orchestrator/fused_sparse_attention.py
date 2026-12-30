"""The sparse attention of Qwen4 and Qwen3.8 on the tensor units of M5, to read long texts faster (MLX-280).

In some layers, each token only looks at the 512 blocks of four tokens that matter most to it. mlx-vlm computes
this without the tensor units: on M5, that was a third of the time to read a text.
"""

from __future__ import annotations

import logging
import platform
import re
from functools import lru_cache
from typing import Any

import mlx.core as mx

from orchestrator.vendor.gpu_programs import sparse_attention as metal

logger = logging.getLogger(__name__)

# Below, the ordinary computation is as fast.
LEAST_TOKENS = 32
_HEAD, _BLOCK = 256, 4
# For one group: the tensor units take 16 lines at once, and the program fills the first 8 in any case.
_LEAST_HEADS, _MOST_HEADS = 8, 16
_THREADS = 64
_AFTER_ALL = 2**30

_state = {"broken": False}
_proven: set[Any] = set()


def fused(
    queries: mx.array, keys: mx.array, values: mx.array, blocks: mx.array, ends: mx.array, scale: float, block_size: int,
) -> Any:
    """The answer of ``qsa_sparse_attention``, or None when mlx-vlm must compute it."""
    if _state["broken"] or not _fits(queries, keys, values, blocks, block_size) or not has_tensor_units():
        return None
    try:
        y = _run(queries, keys, values, blocks, ends, scale)
        proof = (queries.shape[1], keys.shape[1], blocks.shape[-1])
        if proof not in _proven:
            mx.eval(y)  # Metal compiles at the first use: a failure must show here.
            _proven.add(proof)
    except Exception:  # Whatever Metal refuses, the model must still answer.
        _state["broken"] = True
        logger.warning("The attention for M5 failed: this model reads at its ordinary speed.", exc_info=True)
        return None
    return y


def _fits(queries: mx.array, keys: mx.array, values: mx.array, blocks: mx.array, block_size: int) -> bool:
    batch, heads, tokens, size = queries.shape
    groups = keys.shape[1]
    return (
        batch == 1 and tokens >= LEAST_TOKENS and size == _HEAD and block_size == _BLOCK and blocks.shape[:2] == (1, tokens)
        and heads % groups == 0 and _LEAST_HEADS <= heads // groups <= _MOST_HEADS
        and keys.shape == values.shape == (1, groups, keys.shape[2], _HEAD)
        and queries.dtype == keys.dtype == values.dtype == mx.bfloat16
    )


@lru_cache(maxsize=1)
def has_tensor_units() -> bool:
    """M5 and later, with a macOS that lets programs use them. On a phone they come one generation later."""
    if not mx.metal.is_available():
        return False
    chip = re.fullmatch(r"applegpu_g(\d+)(\w)", str(mx.device_info().get("architecture", "")))
    system = tuple(int(part) for part in platform.mac_ver()[0].split(".")[:2] if part)
    return chip is not None and int(chip[1]) >= (18 if chip[2] == "p" else 17) and system >= (26, 2)


@lru_cache(maxsize=1)
def _program() -> Any:
    return mx.fast.metal_kernel(
        name="nadir_sparse_attention", input_names=["q", "k", "v", "sel", "ends", "scale"], output_names=["out"],
        source=metal.SOURCE, header=metal.HEADER, ensure_row_contiguous=False,
    )


def _run(queries: mx.array, keys: mx.array, values: mx.array, blocks: mx.array, ends: mx.array, scale: float) -> mx.array:
    _, heads, tokens, size = queries.shape
    groups, chosen = keys.shape[1], blocks.shape[-1]
    # In the order of the text. A place without a block holds -1: the program wants these last.
    blocks = mx.sort(mx.where(blocks < 0, _AFTER_ALL, blocks).astype(mx.int32), axis=-1)
    y = _program()(
        inputs=[
            queries, keys, values, mx.contiguous(blocks), mx.contiguous(ends.reshape(-1).astype(mx.int32)),
            mx.array([scale], dtype=mx.float32),
        ],
        template=[("GQA", heads // groups), ("TOPK", chosen)],
        grid=(tokens * _THREADS, groups, 1), threadgroup=(_THREADS, 1, 1),
        output_shapes=[(1, tokens, heads, size)], output_dtypes=[queries.dtype],
    )[0]
    return y.transpose(0, 2, 1, 3)
