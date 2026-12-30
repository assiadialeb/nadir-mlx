"""The memory of word groups of Qwen4 and Qwen3.8, without a Python loop over each word (MLX-280).

For each word, the model looks up the groups of words that end there: 16 lines of a large table, cut into parts.
mlx-vlm sorts these lines by part one by one in Python. Here numpy sorts them all at once. The numbers are the same.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# While it writes, the engine must not wait for the last word to look up its groups: the GPU does it all.
MOST_WORDS = 16
_MOST_PARTS = 8  # A GPU program takes at most 31 tables, and each part has three.

# The lines of the table for each word. A group stops at the end of a text, as in ``_shift_right_ignore_eos``.
_LINES = r"""
    const int head = thread_position_in_grid.x, word = thread_position_in_grid.y, request = thread_position_in_grid.z;
    const int last = BEFORE + word;
    auto words = history + request * (BEFORE + WORDS);
    long mixed = words[last] * multipliers[0];
    bool inside = true;
    for (int back = 1; back < head / EACH + 2; back++) {
      inside = inside && words[last - back] != END;
      mixed ^= (inside ? long(words[last - back]) : long(END)) * multipliers[back];
    }
    long line = mixed % sizes[head];
    line += line < 0 ? long(sizes[head]) : 0;
    lines[(request * WORDS + word) * HEADS + head] = line + starts[head];
"""

# The numbers of these lines.
_READ = r"""
    const int i = thread_position_in_grid.x, at = thread_position_in_grid.y;
    const long line = lines[at];
    const device uint* w = w0;
    const device T* s = s0;
    const device T* b = b0;
    long first = 0;
    __CHOOSE__
    const size_t row = line - first;
    const device uint* packed = w + row * (DIMS * BITS / 32);
    const int bit = i * BITS, shift = bit % 32;
    uint value = packed[bit / 32] >> shift;
    if (shift + BITS > 32) {
      value |= packed[bit / 32 + 1] << (32 - shift);
    }
    const size_t group = row * (DIMS / GROUP) + i / GROUP;
    y[at * DIMS + i] = s[group] * T(value & ((1u << BITS) - 1)) + b[group];
"""


def gather(table: Any, indices: mx.array) -> mx.array:
    """The lines of a ``ShardedEmbedding``, in the order of `indices`."""
    lines = np.array(indices.reshape(-1))
    if not lines.size:
        return table.shards[0](indices.reshape(-1)).reshape(*indices.shape, table.dims)
    starts = np.array(table.shard_offsets)
    if lines.min() < 0 or lines.max() >= starts[-1]:
        raise IndexError("embedding index is outside the sharded vocabulary")
    parts = np.searchsorted(starts, lines, side="right") - 1
    order = np.argsort(parts, kind="stable")
    used, first = np.unique(parts[order], return_index=True)
    inside = np.split((lines - starts[parts])[order].astype(np.int32), first[1:])
    found = mx.concatenate([table.shards[int(part)](mx.array(some)) for part, some in zip(used, inside, strict=True)])
    back = np.empty(order.size, dtype=np.int32)
    back[order] = np.arange(order.size, dtype=np.int32)
    return found[mx.array(back)].reshape(*indices.shape, table.dims)


def fused(module: Any, words: mx.array, cache: Any) -> Any:
    """The answer of ``Qwen4ExpNGramEmbedding``, or None when mlx-vlm must compute it."""
    requests, length = words.shape
    table = module.ngram_embedding
    if length > MOST_WORDS or not _fits(table):
        return None
    _join(table)
    words = words.astype(mx.int64)
    before = None if cache is None else cache[3]
    if before is None:
        before = mx.full((requests, module.context_len), module.eos_token_id, dtype=mx.int64)
    history = mx.concatenate([before, words], axis=1)
    if cache is not None:
        cache.update_window(3, history, module.context_len)
    heads = module.ngram_heads
    lines = _lines_program()(
        inputs=[history, module.layer_multipliers, module.ngram_heads_vocab_sizes, module.ngram_heads_offsets],
        template=[
            ("BEFORE", module.context_len), ("WORDS", length), ("HEADS", heads), ("EACH", module.heads_per_ngram),
            ("END", module.eos_token_id),
        ],
        grid=(heads, length, requests), threadgroup=(heads, 1, 1), output_shapes=[(requests * length * heads,)], output_dtypes=[mx.int64],
    )[0]
    return _read(table, lines).reshape(requests, length, heads * table.dims)


def _fits(table: Any) -> bool:
    shards = getattr(table, "shards", None)
    if not shards or mx.default_device() != mx.gpu:
        return False
    first = shards[0]
    return all(type(part) is nn.QuantizedEmbedding for part in shards) and first.mode == "affine" and all(
        (part.bits, part.group_size, part.scales.dtype) == (first.bits, first.group_size, first.scales.dtype) for part in shards
    )


def _join(table: Any) -> None:
    """At most 8 parts, for one program to read them all: some models cut the table into 128."""
    size = math.ceil(len(table.shards) / _MOST_PARTS)
    if size == 1:
        return
    joined = []
    while table.shards:
        parts, table.shards = table.shards[:size], table.shards[size:]
        whole = parts[0]
        for name in ("weight", "scales", "biases"):
            whole[name] = mx.concatenate([part[name] for part in parts])
        # One at a time: what the parts used is free before the next ones are copied.
        mx.eval(whole.parameters())
        del parts
        mx.clear_cache()
        joined.append(whole)
    table.shards = joined
    table.shard_offsets = (*table.shard_offsets[:-1:size], table.shard_offsets[-1])


def _read(table: Any, lines: mx.array) -> mx.array:
    parts, first = table.shards, table.shards[0]
    return _read_program(len(parts))(
        inputs=[
            lines, mx.array(table.shard_offsets, dtype=mx.int64),
            *(part[name] for name in ("weight", "scales", "biases") for part in parts),
        ],
        template=[
            ("T", first.scales.dtype), ("DIMS", table.dims), ("BITS", first.bits), ("GROUP", first.group_size), ("PARTS", len(parts)),
        ],
        grid=(table.dims, lines.size, 1), threadgroup=(min(table.dims, 128), 1, 1),
        output_shapes=[(lines.size, table.dims)], output_dtypes=[first.scales.dtype],
    )[0]


@lru_cache(maxsize=1)
def _lines_program() -> Any:
    return mx.fast.metal_kernel(
        name="nadir_word_groups", input_names=["history", "multipliers", "sizes", "starts"], output_names=["lines"], source=_LINES,
    )


@lru_cache(maxsize=_MOST_PARTS)
def _read_program(parts: int) -> Any:
    choose = "\n    ".join(f"if (line >= starts[{n}]) {{ w = w{n}; s = s{n}; b = b{n}; first = starts[{n}]; }}" for n in range(1, parts))
    return mx.fast.metal_kernel(
        name=f"nadir_word_lines_{parts}", input_names=["lines", "starts", *(f"{kind}{n}" for kind in "wsb" for n in range(parts))],
        output_names=["y"], source=_READ.replace("__CHOOSE__", choose),
    )
