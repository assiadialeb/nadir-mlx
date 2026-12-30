"""Compute parts of a model in few GPU programs, where mlx-vlm launches many small ones.

The numbers are the same up to the rounding of 16-bit values. When something does not fit (a format,
a size, another mlx-vlm), the computation of mlx-vlm stays.
"""

from __future__ import annotations

import importlib
import inspect
import logging
from functools import partial
from typing import Any

logger = logging.getLogger(__name__)

_QWEN4 = "mlx_vlm.models.qwen4_exp.language"
# All of them run this code: qwen4_exp (Qwen3.8), qwen4_moe (Qwen4-35B-A3B), qwen4, and the same without images.
_QWEN4_TYPES = "qwen4"
_CONNECTIONS = "orchestrator.fused_connections"
_EXPERTS = "orchestrator.fused_experts"
_BLOCKS = "orchestrator.fused_expert_blocks"
_LAYERS = "orchestrator.fused_qwen4_layers"
_LONG_TEXTS = "orchestrator.fused_long_texts"
_LINEAR = "orchestrator.fused_linear_attention"
# Each family that chooses its experts by the same formula: the module, the block, and what it calls in another way.
_USUAL: dict[str, Any] = {}
_ALL_SHARES = {"only_chosen": False}
_MIXTRAL = {"routes": "num_experts_per_tok", "only_chosen": True}
_GPT_OSS = _MIXTRAL | {"score": "router", "experts": "experts", "activation": "clipped"}
_BLOCKS_IN_MLX_LM = (
    ("mlx_lm.models.gpt_oss", "MLPBlock", _GPT_OSS),
    ("mlx_lm.models.mellum", "MellumSparseMoeBlock", _USUAL),
    ("mlx_lm.models.mixtral", "MixtralSparseMoeBlock", _MIXTRAL),
    ("mlx_lm.models.olmoe", "OlmoeSparseMoeBlock", _USUAL),
    ("mlx_lm.models.qwen2_moe", "Qwen2MoeSparseMoeBlock", _ALL_SHARES),
    ("mlx_lm.models.qwen3_moe", "Qwen3MoeSparseMoeBlock", _USUAL),
    ("mlx_lm.models.qwen3_next", "Qwen3NextSparseMoeBlock", _USUAL),
)
_BLOCKS_IN_MLX_VLM = (
    ("mlx_vlm.models.gpt_oss.language", "MLPBlock", _GPT_OSS),
    ("mlx_vlm.models.lfm2.language", "Lfm2MoeSparseMoeBlock", _USUAL),
    ("mlx_vlm.models.mellum.language", "MellumSparseMoeBlock", _USUAL),
    ("mlx_vlm.models.mixtral.language", "MixtralSparseMoeBlock", _MIXTRAL),
    ("mlx_vlm.models.olmoe.language", "OlmoeSparseMoeBlock", _USUAL),
    ("mlx_vlm.models.qwen2_moe.language", "Qwen2MoeSparseMoeBlock", _ALL_SHARES),
    ("mlx_vlm.models.qwen3_5_moe.language", "Qwen3_5MoeSparseMoeBlock", _USUAL),
    ("mlx_vlm.models.qwen3_moe.language", "Qwen3MoeSparseMoeBlock", _USUAL),
    ("mlx_vlm.models.qwen3_next.language", "Qwen3NextSparseMoeBlock", _USUAL),
    ("mlx_vlm.models.qwen3_omni_moe.language", "Qwen3OmniMoeThinkerTextSparseMoeBlock", _USUAL),
    ("mlx_vlm.models.qwen3_vl_moe.language", "Qwen3VLMoESparseMoeBlock", _USUAL),
)
# Each family that shares this computation: the module, the layer, the function that reads it, its last projection.
_LINEAR_IN_MLX_LM = (
    ("mlx_lm.models.qwen3_5", "GatedDeltaNet", "fused_qwen", "out_proj"),
    ("mlx_lm.models.qwen3_next", "Qwen3NextGatedDeltaNet", "fused_qwen", "out_proj"),
    ("mlx_lm.models.kimi_linear", "KimiDeltaAttention", "fused_kimi_linear", "o_proj"),
    ("mlx_lm.models.kimi_k3", "KimiK3DeltaAttention", "fused_kimi_k3", "o_proj"),
)
_LINEAR_IN_MLX_VLM = (
    ("mlx_vlm.models.qwen3_5.language", "Qwen3_5GatedDeltaNet", "fused_qwen", "out_proj"),
    ("mlx_vlm.models.qwen3_next.language", "Qwen3NextGatedDeltaNet", "fused_qwen", "out_proj"),
    ("mlx_vlm.models.kimi_linear.language", "KimiDeltaAttention", "fused_kimi_linear", "o_proj"),
    ("mlx_vlm.models.kimi_k3.language", "KimiK3DeltaAttention", "fused_kimi_k3", "o_proj"),
    ("mlx_vlm.models.glm5_next.language", "Glm5NextLinearAttention", "fused_glm5", "o_proj"),
)
_SPARSE = "orchestrator.fused_sparse_attention"
_WORD_GROUPS = "orchestrator.word_groups"
_QWEN4_SPARSE = "mlx_vlm.models.qwen4_exp.qsa_kernel"
_VERIFIER = "mlx_vlm.models.qwen3_5.speculative_verifier"


def install_in_mlx_lm() -> None:
    _install_experts("mlx_lm.models.switch_layers")
    _install_expert_blocks(_BLOCKS_IN_MLX_LM)
    _install_linear_attention(_LINEAR_IN_MLX_LM)


def install_in_mlx_vlm(model_type: str | None) -> None:
    """The experts and the linear attention for each family that has some, the hyper-connections for the models of Qwen4."""
    _install_experts("mlx_vlm.models.switch_layers", _VERIFIER)
    _install_expert_blocks(_BLOCKS_IN_MLX_VLM, _VERIFIER)
    _install_linear_attention(_LINEAR_IN_MLX_VLM, _VERIFIER)
    if not (model_type or "").startswith(_QWEN4_TYPES):
        return
    try:
        _fuse_hyper_connections(importlib.import_module(_QWEN4), importlib.import_module(_CONNECTIONS).fused)
    except (ImportError, AttributeError):
        logger.warning("Qwen4 models answer at their ordinary speed: this mlx-vlm works in another way.")
    _install_qwen4_layers()
    _install_long_texts()


def _install_experts(layers: str, verifier: str | None = None) -> None:
    try:
        fused = importlib.import_module(_EXPERTS).fused
        block = importlib.import_module(layers).SwitchGLU
        if verifier is not None:
            _fuse_checked_experts(importlib.import_module(verifier).Qwen3_5BatchInvariantForward, fused)
        _fuse_experts(block, fused)
    except (ImportError, AttributeError):
        logger.warning("Models with experts answer at their ordinary speed: this engine works in another way.")


def _fuse_experts(block: Any, fused: Any) -> None:
    ordinary = block.__call__
    parameters = [*inspect.signature(ordinary).parameters]
    if parameters not in (["self", "x", "indices"], ["self", "x", "indices", "weights", "shared", "residual"]):
        raise AttributeError(ordinary.__qualname__)

    def _call(self: Any, x: Any, indices: Any, *more: Any, **named: Any) -> Any:
        done = fused(self, x, indices)
        if done is None:
            return ordinary(self, x, indices, *more, **named)
        return _combined(self, done, *more, **named) if more or named else done

    block.__call__ = _call


def _combined(block: Any, done: Any, weights: Any = None, shared: Any = None, residual: Any = None) -> Any:
    return block._combine(done, weights, shared, residual)


def _fuse_checked_experts(invariant: Any, fused: Any) -> None:
    """Qwen checks the tokens of fast generation (MTP) without the call of the block."""
    ordinary = invariant._switch_glu
    if [*inspect.signature(ordinary).parameters] != ["self", "switch_mlp", "x", "indices"]:
        raise AttributeError(ordinary.__qualname__)

    def _switch_glu(self: Any, switch_mlp: Any, x: Any, indices: Any) -> Any:
        done = None if hasattr(switch_mlp, "kept") else fused(switch_mlp, x, indices)  # ``kept``: some are on the disk (MLX-299).
        return ordinary(self, switch_mlp, x, indices) if done is None else done

    invariant._switch_glu = _switch_glu


def _install_expert_blocks(families: tuple[tuple[str, str, dict[str, Any]], ...], verifier: str | None = None) -> None:
    for module, name, names in families:
        try:
            blocks = importlib.import_module(_BLOCKS)
            _fuse_block(getattr(importlib.import_module(module), name), partial(blocks.fused, family=blocks.Family(**names)))
        except (ImportError, AttributeError):
            logger.warning("%s chooses its experts at its ordinary speed: this engine works in another way.", module)
    if verifier is None:
        return
    try:
        _fuse_checked_block(importlib.import_module(verifier).Qwen3_5BatchInvariantForward, importlib.import_module(_BLOCKS).fused)
    except (ImportError, AttributeError):
        logger.warning("Qwen models choose their experts at their ordinary speed: this mlx-vlm works in another way.")


def _fuse_block(block: Any, fused: Any) -> None:
    ordinary = block.__call__
    if [*inspect.signature(ordinary).parameters] != ["self", "x"]:
        raise AttributeError(ordinary.__qualname__)

    def _call(self: Any, x: Any) -> Any:
        done = fused(self, x)
        return ordinary(self, x) if done is None else done

    block.__call__ = _call


def _fuse_checked_block(invariant: Any, fused: Any) -> None:
    """Qwen checks the tokens of fast generation (MTP), and Qwen4 writes each token, without the call of the block."""
    ordinary = invariant._feed_forward
    if [*inspect.signature(ordinary).parameters] != ["self", "feed_forward", "x"]:
        raise AttributeError(ordinary.__qualname__)

    def _feed_forward(self: Any, feed_forward: Any, x: Any) -> Any:
        done = fused(feed_forward, x, linear=self._linear) if "switch_mlp" in feed_forward else None
        return ordinary(self, feed_forward, x) if done is None else done

    invariant._feed_forward = _feed_forward


def _install_linear_attention(families: tuple[tuple[str, str, str, str], ...], verifier: str | None = None) -> None:
    for module, layer, reader, last in families:
        try:
            programs, language = importlib.import_module(_LINEAR), importlib.import_module(module)
            fused, linear = getattr(programs, reader), None
            if reader == "fused_glm5":  # It has a way of its own to compute its projections.
                linear = language.linear
                fused = partial(fused, linear=linear)
            elif reader == "fused_kimi_linear":
                fused = partial(fused, is_mean=verifier is not None)
            _fuse_linear_attention(getattr(language, layer), fused, last, linear)
            if reader == "fused_qwen" and layer.startswith("Qwen3_5"):
                _fuse_checked_attention(importlib.import_module(verifier).Qwen3_5BatchInvariantForward, programs.fused_qwen)
        except (ImportError, AttributeError):
            logger.warning("%s answers at its ordinary speed: this engine works in another way.", module)


def _fuse_linear_attention(layer: Any, fused: Any, last: str, linear: Any) -> None:
    ordinary = layer.__call__
    if [*inspect.signature(ordinary).parameters][2:] != ["mask", "cache"]:
        raise AttributeError(ordinary.__qualname__)

    def _call(self: Any, x: Any, mask: Any = None, cache: Any = None) -> Any:
        done = fused(self, x, mask, cache)
        if done is None:
            return ordinary(self, x, mask, cache)
        return self[last](done) if linear is None else linear(self[last], done)

    layer.__call__ = _call


def _fuse_checked_attention(invariant: Any, fused: Any) -> None:
    """Qwen checks the tokens of fast generation (MTP), and Qwen4 writes each token, without the call of the layer."""
    ordinary = invariant._gated_delta
    if [*inspect.signature(ordinary).parameters] != ["self", "layer", "inputs", "mask", "cache"]:
        raise AttributeError(ordinary.__qualname__)
    normalize = invariant._normalize_gated_delta_qk

    def _gated_delta(self: Any, layer: Any, inputs: Any, mask: Any, cache: Any) -> Any:
        # Here Qwen3.5 adds its small number to the mean of the squares, not to their sum.
        is_mean = type(self)._normalize_gated_delta_qk is normalize
        done = fused(layer, inputs, mask, cache, self._linears, 1e-6 * layer.head_k_dim if is_mean else 1e-6)
        return ordinary(self, layer, inputs, mask, cache) if done is None else self._linear(layer.out_proj, done)

    invariant._gated_delta = _gated_delta


def _fuse_hyper_connections(qwen4: Any, fused: Any) -> None:
    """In the ordinary path, and in the one that checks the tokens of fast generation (MTP)."""
    residual, invariant = qwen4.Qwen4ExpGatedResidual, qwen4.Qwen4ExpBatchInvariantForward
    alone, checked = residual.__call__, invariant._hyper_connection
    for method, parameters in ((alone, ["self", "hyper_input"]), (checked, ["self", "module", "hidden_states"])):
        if [*inspect.signature(method).parameters] != parameters:
            raise AttributeError(method.__qualname__)

    def _call(self: Any, hyper_input: Any) -> Any:
        done = fused(self, hyper_input)
        return alone(self, hyper_input) if done is None else done

    def _hyper_connection(self: Any, module: Any, hidden_states: Any) -> Any:
        done = fused(module, hidden_states)
        return checked(self, module, hidden_states) if done is None else done

    residual.__call__, invariant._hyper_connection = _call, _hyper_connection


def _install_qwen4_layers() -> None:
    """How Qwen4 writes: its layers one after the other, and its memory of groups of words."""
    for install in (_fuse_qwen4_layers, _find_word_groups):
        try:
            install()
        except (ImportError, AttributeError):
            logger.warning("Qwen4 models write at their ordinary speed: this mlx-vlm works in another way.")


def _fuse_qwen4_layers() -> None:
    qwen4, fused = importlib.import_module(_QWEN4), importlib.import_module(_LAYERS).model
    invariant = qwen4.Qwen4ExpBatchInvariantForward
    ordinary = invariant._model
    if [*inspect.signature(ordinary).parameters] != ["self", "model", "inputs", "cache", "inputs_embeds", "position_ids"]:
        raise AttributeError(ordinary.__qualname__)

    def _model(self: Any, *given: Any) -> Any:
        done = fused(self, qwen4, *given)
        return ordinary(self, *given) if done is None else done

    invariant._model = _model


def _find_word_groups() -> None:
    words, fused = importlib.import_module(_QWEN4).Qwen4ExpNGramEmbedding, importlib.import_module(_WORD_GROUPS).fused
    ordinary = words.__call__
    if [*inspect.signature(ordinary).parameters] != ["self", "input_ids", "cache"]:
        raise AttributeError(ordinary.__qualname__)

    def _call(self: Any, input_ids: Any, cache: Any) -> Any:
        done = fused(self, input_ids, cache)
        return ordinary(self, input_ids, cache) if done is None else done

    words.__call__ = _call


def _install_long_texts() -> None:
    """What only Qwen4 does when it reads: its layers, its normalization, its sparse attention, its memory of groups of words."""
    for install in (_fuse_reading_layers, _fuse_long_norms, _fuse_sparse_attention, _gather_word_groups):
        try:
            install()
        except (ImportError, AttributeError):
            logger.warning("Qwen4 models read long texts at their ordinary speed: this mlx-vlm works in another way.")


def _fuse_reading_layers() -> None:
    qwen4 = importlib.import_module(_QWEN4)
    model, read = qwen4.Qwen4ExpModel, importlib.import_module(_LAYERS).read
    ordinary = model.__call__
    known = ["self", "inputs", "inputs_embeds", "mask", "cache", "position_ids", "capture_layer_ids", "hidden_sink", "kwargs"]
    if [*inspect.signature(ordinary).parameters] != known:
        raise AttributeError(ordinary.__qualname__)

    def _call(
        self: Any, inputs: Any, inputs_embeds: Any = None, mask: Any = None, cache: Any = None, position_ids: Any = None,
        **options: Any,
    ) -> Any:
        sink, layers = options.get("hidden_sink"), options.get("capture_layer_ids")
        is_usual = (sink is None or layers == []) and (mask is None or getattr(mask, "ndim", 0) == 2)
        streams = read(self, qwen4, inputs, inputs_embeds, mask, cache, position_ids) if is_usual else None
        if streams is None:
            return ordinary(self, inputs, inputs_embeds, mask, cache, position_ids, **options)
        if sink is not None:  # Fast generation (MTP) wants the streams.
            sink.append(streams)
        return self.hyper_connection_mixer(streams)

    model.__call__ = _call


def _fuse_long_norms() -> None:
    layer, fused = importlib.import_module(_QWEN4).Qwen4ExpRMSNorm, importlib.import_module(_LONG_TEXTS).norm
    ordinary = layer.__call__

    def _call(self: Any, x: Any) -> Any:
        done = fused(self, x)
        return ordinary(self, x) if done is None else done

    layer.__call__ = _call


def _fuse_sparse_attention() -> None:
    kernel, fused = importlib.import_module(_QWEN4_SPARSE), importlib.import_module(_SPARSE).fused
    ordinary = kernel.qsa_sparse_attention
    given = ["queries", "keys", "values", "block_indices", "query_ends", "scale", "block_size"]
    if [*inspect.signature(ordinary).parameters][:7] != given:
        raise AttributeError(ordinary.__qualname__)

    def _attention(
        queries: Any, keys: Any, values: Any, blocks: Any, ends: Any, *, scale: float, block_size: int, **options: Any,
    ) -> Any:
        done = fused(queries, keys, values, blocks, ends, scale, block_size)
        if done is None:
            return ordinary(queries, keys, values, blocks, ends, scale=scale, block_size=block_size, **options)
        return done

    kernel.qsa_sparse_attention = _attention


def _gather_word_groups() -> None:
    table, gather = importlib.import_module(_QWEN4).ShardedEmbedding, importlib.import_module(_WORD_GROUPS).gather
    ordinary = table.__call__
    if [*inspect.signature(ordinary).parameters] != ["self", "indices"]:
        raise AttributeError(ordinary.__qualname__)
    table.__call__ = gather
