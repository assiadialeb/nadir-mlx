"""The layers of Qwen4 and Qwen3.8, one after the other, for the few tokens that are being written (MLX-287).

mlx-vlm adds the answer of each block to the four streams, then starts the next hyper-connection. Here the addition
waits, and the first program of that connection does it. The GPU also receives several layers at once.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from orchestrator import fused_connections

# The GPU starts at once on the first layers, then receives them by three: set by measuring on M5.
_ALONE, _TOGETHER = 3, 3


def model(self: Any, language: Any, model: Any, inputs: Any, cache: Any, inputs_embeds: Any, position_ids: Any) -> Any:
    """What ``Qwen4ExpBatchInvariantForward._model`` answers, or None when mlx-vlm must compute it."""
    hidden = model.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
    if hidden.shape[0] * hidden.shape[1] > fused_connections.MOST_TOKENS:
        return None
    streams = mx.tile(hidden, (1, 1, model.args.hc_count))
    cache = [None] * len(model.layers) if cache is None else cache
    attention_mask = language._create_qwen3_5_attention_mask(streams, cache[model.fa_idx])
    linear_mask = language._create_qwen3_5_ssm_mask(streams, cache[model.ssm_idx])
    waiting: tuple[Any, ...] = ()  # What the last block answered, and its share for each stream.
    for index, (layer, own) in enumerate(zip(model.layers, cache, strict=True)):
        mask = linear_mask if layer.is_linear else attention_mask
        if "ple" in layer:
            streams, waiting = _added(self, streams, waiting), ()
            streams = streams + self._ple(layer.ple, streams, inputs, own, mask)
        mixed, streams, share = _connected(self, layer.attn_hyper_connection, streams, waiting)
        if layer.is_linear:
            answer = self._gated_delta(layer.linear_attn, mixed, mask, own)
        else:
            answer = self._qsa_attention(layer.self_attn, mixed, own, position_ids, mask)
        mixed, streams, share = _connected(self, layer.mlp_hyper_connection, streams, (answer, share))
        waiting = self._feed_forward(layer.mlp, mixed), share
        if index < _ALONE or index % _TOGETHER == 0:
            mx.async_eval(streams, *waiting)
    return _added(self, streams, waiting)


def _added(self: Any, streams: Any, waiting: tuple[Any, ...]) -> Any:
    return self._inject(waiting[0], streams, waiting[1]) if waiting else streams


def _connected(self: Any, connection: Any, streams: Any, waiting: tuple[Any, ...]) -> Any:
    done = fused_connections.fused(connection, streams, *waiting)
    return self._hyper_connection(connection, _added(self, streams, waiting)) if done is None else done
