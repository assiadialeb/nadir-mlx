"""The memory of word groups of Qwen4 and Qwen3.8, without a Python loop over each word (MLX-280).

For each word, the model looks up the groups of words that end there: 16 lines of a large table, cut into parts.
mlx-vlm sorts these lines by part one by one in Python. Here numpy sorts them all at once. The numbers are the same.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np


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
