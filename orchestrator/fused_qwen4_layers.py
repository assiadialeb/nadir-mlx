"""The layers of Qwen4 and Qwen3.8, one after the other (MLX-287).

mlx-vlm adds the answer of each block to the four streams, then starts the next hyper-connection. Here the addition
waits, and the first program of that connection does it. While the model writes, the GPU also receives several layers at once.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from orchestrator import fused_connections, fused_long_texts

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


def read(self: Any, language: Any, inputs: Any, inputs_embeds: Any, mask: Any, cache: Any, position_ids: Any, sink: Any) -> Any:
    """What ``Qwen4ExpModel`` answers for a long text, or None (MLX-302). ``sink`` receives the streams for fast generation (MTP)."""
    hidden = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
    if hidden.shape[0] > 1 or hidden.shape[1] < fused_long_texts.FEWEST_TOKENS or cache is None:
        return None  # mlx-vlm reads several requests one by one: each of them comes back here.
    streams = mx.tile(hidden, (1, 1, self.args.hc_count))
    attention_mask = language._create_qwen4_exp_attention_mask(streams, cache[self.fa_idx])
    linear_mask = language._create_qwen3_5_ssm_mask(streams, cache[self.ssm_idx]) if mask is None else mask
    activate = language._qwen4_hyper_pointwise(self.args.hc_count, self.args.hidden_size)[0]
    waiting: tuple[Any, ...] = ()
    for layer, own in zip(self.layers, cache, strict=True):
        layer_mask = linear_mask if layer.is_linear else attention_mask
        if "ple" in layer:
            streams, waiting = _put(language, streams, waiting), ()
            streams = streams + layer.ple(streams, inputs, own, layer_mask)
        mixed, streams, share = _read_connection(language, activate, layer.attn_hyper_connection, streams, waiting)
        if layer.is_linear:
            answer = layer.linear_attn(mixed, mask=layer_mask, cache=own)
        else:
            answer = layer.self_attn(mixed, mask=layer_mask, cache=own, position_ids=position_ids)
        mixed, streams, share = _read_connection(language, activate, layer.mlp_hyper_connection, streams, (answer, share))
        waiting = layer.mlp(mixed), share
    streams = _put(language, streams, waiting)
    if sink is not None:
        sink.append(streams)
    return self.hyper_connection_mixer(streams)


def _put(language: Any, streams: Any, waiting: tuple[Any, ...]) -> Any:
    return language._qwen4_inject(waiting[0], streams, waiting[1]) if waiting else streams


def _read_connection(language: Any, activate: Any, connection: Any, streams: Any, waiting: tuple[Any, ...]) -> Any:
    done = fused_long_texts.connection(connection, activate, streams, *waiting)
    return connection(_put(language, streams, waiting)) if done is None else done
