"""Check the guesses of fast generation (MTP) together, not one after the other (MLX-290).

mlx-vlm repeats, for each guess, the exact computation of an answer without an accelerator, to the last digit:
five guesses cost five times one word. A GPU with neural accelerators (M5 and later) computes a small group
of words in the time of one. The numbers are the same, up to the rounding of 16-bit values.
"""

from __future__ import annotations

import importlib
import logging
import sys
from collections.abc import Callable
from itertools import cycle
from types import SimpleNamespace
from typing import Any

from orchestrator import engine_mtp

logger = logging.getLogger(__name__)

_VERIFIER = "mlx_vlm.models.qwen3_5.speculative_verifier"
_QWEN = "mlx_vlm.models.qwen3_5.language"
_GEMMA4 = "mlx_vlm.models.gemma4.language"
_QWEN4 = "mlx_vlm.models.qwen4_exp.language"
_LINEAR = "mlx_vlm.models.linear"
# The first GPU with neural accelerators. The ones before it are faster with the programs of mlx-vlm.
_M5 = 17
# More words than a check ever has: it is a text to read.
_LONG = 32
# The GPU receives the layers by this number: from 2 to 8 the speed is the same on M5, and one launch at the end is 4 % slower.
_LAYERS_AT_ONCE = 4


def has_neural_accelerators() -> bool:
    import mlx.core as mx

    generation = str(mx.device_info().get("architecture", "")).partition("_g")[2][:2] if mx.metal.is_available() else ""
    return generation.isdigit() and int(generation) >= _M5


def install_in_mlx_vlm(model_type: str | None) -> None:
    """For each family whose accelerator uses the code of Qwen3.5 (Qwen4, Nemotron-H) or the shared one (GLM-5, DeepSeek)."""
    try:
        if not has_neural_accelerators():
            return
        _check_words(importlib.import_module(_VERIFIER).Qwen3_5BatchInvariantForward)
        _start_early(importlib.import_module(_VERIFIER).Qwen3_5BatchInvariantForward)
        _look_back_once(importlib.import_module(_QWEN), importlib.import_module("mlx_vlm.models.base"))
        _share(importlib.import_module(_LINEAR).native_batch_linear)
        _choose_words_at_once(importlib.import_module(engine_mtp.MODULE))
        if (model_type or "").startswith("gemma4"):
            _prepare_masks_aside(importlib.import_module(_GEMMA4).Gemma4TextModel)
        if (model_type or "").startswith("qwen4"):
            _attend_once(importlib.import_module(_QWEN4).Qwen4ExpBatchInvariantForward)
    except (ImportError, AttributeError):
        logger.warning("Fast generation (MTP) checks its guesses one after the other: this mlx-vlm works in another way.")


def together(compute: Callable[[Any], Any], words: Any) -> Any:
    """`compute` for all the words of all the requests at once."""
    return compute(words.reshape(-1, words.shape[-1])).reshape(*words.shape[:-1], -1)


def _is_group(words: Any) -> bool:
    return words.ndim == 3 and words.shape[0] * words.shape[1] > 1


def _check_words(verifier: Any) -> None:
    linear, linears, embedding = verifier._linear, verifier._linears, verifier._embedding_as_linear
    head, best = verifier.quantized_linear, verifier.quantized_argmax

    def _linear(self: Any, layer: Any, x: Any) -> Any:
        return together(layer, x) if _is_group(x) else linear(self, layer, x)

    def _linears(self: Any, layers: Any, x: Any) -> Any:
        return tuple(together(layer, x) for layer in layers) if _is_group(x) else linears(self, layers, x)

    def _embedding(self: Any, layer: Any, x: Any) -> Any:
        return together(layer.as_linear, x) if _is_group(x) else embedding(self, layer, x)

    def _head(self: Any, layer: Any, x: Any) -> Any:
        return together(layer, x) if _is_group(x) else head(self, layer, x)

    def _best(self: Any, layer: Any, x: Any, token_mask: Any = None) -> Any:
        if token_mask is None and _is_group(x):
            return together(layer, x).argmax(axis=-1)
        return best(self, layer, x, token_mask=token_mask)

    verifier._linear, verifier._linears, verifier._embedding_as_linear = _linear, _linears, _embedding
    verifier.quantized_linear, verifier.quantized_argmax = _head, _best


def _start_early(verifier: Any) -> None:
    """The GPU computes the first layers while Python prepares the next ones."""
    import mlx.core as mx

    ordinary, turns = verifier._layer, cycle(range(_LAYERS_AT_ONCE))

    def _layer(self: Any, layer: Any, hidden: Any, *given: Any) -> Any:
        hidden = ordinary(self, layer, hidden, *given)
        if hidden.shape[1] <= _LONG and next(turns) == 0:
            mx.async_eval(hidden)
        return hidden

    verifier._layer = _layer


def _look_back_once(language: Any, base: Any) -> None:
    """The attention of all the guesses at once: each one sees the words before it."""
    padded, attention = language._qwen3_5_left_padded_attention, base.scaled_dot_product_attention

    def _attention(queries: Any, keys: Any, values: Any, *, cache: Any, scale: float, mask: Any) -> Any:
        done = padded(queries, keys, values, cache=cache, scale=scale, mask=mask)
        if done is not None or queries.shape[2] == 1:
            return done
        return attention(queries, keys, values, cache=cache, scale=scale, mask="causal" if mask is None else mask)

    language._qwen3_5_left_padded_attention = _attention


def _share(ordinary: Any) -> None:
    def native_batch_linear(module: Any, x: Any) -> Any:
        return together(module, x) if x.ndim == 3 and x.shape[1] > 1 else ordinary(module, x)

    for module in list(sys.modules.values()):
        if getattr(module, ordinary.__name__, None) is ordinary:
            setattr(module, ordinary.__name__, native_batch_linear)


def _choose_words_at_once(rounds: Any) -> None:
    """The last layer once for all the words to check. mlx-vlm launches it, and waits for it, for each one."""
    verify, project = rounds._mtp_verify_target, rounds._mtp_logits_from_hidden

    def _scores(model: Any, hidden: Any) -> Any:
        return together(lambda rows: project(model, rows[None])[0], hidden)

    def _verify(model: Any, *given: Any, sample_target_tokens: bool = True) -> Any:
        result = verify(model, *given, sample_target_tokens=sample_target_tokens)
        if sample_target_tokens and result.target_tokens is None:
            result.target_tokens = _scores(model, result.hidden).argmax(axis=-1)
        return result

    def _at_once(walk: Callable[..., Any], uniform: Callable[..., Any] | None) -> Callable[..., Any]:
        """`uniform`: every request keeps as many guesses as the one that keeps the fewest."""
        known = SimpleNamespace(speculative_logits_from_hidden=lambda scores: scores)

        def _walk(model: Any, hidden: Any, guesses: Any, sampler: Any, budgets: Any, **places: Any) -> Any:
            scores = _scores(model, hidden)
            if not hasattr(sampler, "sample_target"):
                return walk(known, scores, guesses, sampler, budgets, **places)
            words = engine_mtp.drawn(scores, sampler, **places)
            kept, answers = rounds._speculative_walk_batch(guesses, words, budgets)
            return uniform(guesses, words, kept, budgets) if uniform else (kept, answers)

        return _walk

    greedy, uniform = rounds._speculative_walk_batch_deferred_greedy, rounds._speculative_walk_batch_deferred_uniform
    rounds._speculative_walk_batch_deferred_greedy = _at_once(greedy, None)
    rounds._speculative_walk_batch_deferred_uniform = _at_once(uniform, rounds._speculative_walk_batch_uniform_acceptance)
    rounds._mtp_verify_target = _verify


def _prepare_masks_aside(model: Any) -> None:
    """Gemma 4 reads a number to prepare its attention, and so waits for the GPU to finish its guesses. The CPU is free."""
    import mlx.core as mx

    ordinary = model._make_masks

    def _make_masks(self: Any, hidden: Any, *given: Any, **options: Any) -> Any:
        if not 1 < hidden.shape[1] <= _LONG:
            return ordinary(self, hidden, *given, **options)
        with mx.stream(mx.cpu):
            masks = ordinary(self, hidden, *given, **options)
            mx.eval([mask for mask in masks if isinstance(mask, mx.array)])
        return masks

    model._make_masks = _make_masks


def _attend_once(verifier: Any) -> None:
    """The attention of Qwen4 for all the guesses at once. mlx-vlm computes them two by two."""
    ordinary = verifier._qsa_attention

    def _qsa_attention(self: Any, attention: Any, words: Any, cache: Any, position_ids: Any, mask: Any) -> Any:
        requests, count, _ = words.shape
        before = getattr(cache, "index_offset", getattr(cache, "offset", None))
        if requests > 1 or not 1 < count <= _LONG or not isinstance(before, int) or not _looks_back(mask, cache):
            return ordinary(self, attention, words, cache, position_ids, mask)
        indexer = attention.indexer
        if (before + count) // indexer.compress_ratio > indexer.block_topk:
            return attention(words, "causal", cache, position_ids)
        # The whole text is still in sight: nothing to choose, only the keys of the next choices to keep.
        keys = self._linear(indexer.index_qk_proj, words)[..., indexer.n_heads * indexer.head_dim :]
        places = indexer._default_position_ids(requests, cache.offset, count) if position_ids is None else position_ids
        cache.update_indexer(keys, places)
        return self._attention(attention, words, "causal", cache, position_ids, None)

    verifier._qsa_attention = _qsa_attention


def _looks_back(mask: Any, cache: Any) -> bool:
    """Each word sees all the words before it. A mask written in full says the same when no request is shifted."""
    from mlx_vlm.models.qwen3_5.language import _qwen3_5_left_padding_info

    if isinstance(mask, str):
        return mask == "causal"
    shift = _qwen3_5_left_padding_info(cache)
    return shift is None or shift[1] == 0
