"""MLX-290: the guesses of fast generation are checked together, with one code for all the families."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import mlx.core
import numpy as np
import pytest

from orchestrator import engine_checks, engine_mtp
from orchestrator.tests.numpy_engine import Mlx

pytestmark = pytest.mark.ticket("MLX-290")
needs_gpu = pytest.mark.skipif(
    isinstance(mlx.core, MagicMock) or not engine_checks.has_neural_accelerators(), reason="Only a Mac with an M5 has these units.",
)
WORDS = np.arange(24, dtype=np.float32).reshape(1, 3, 8)


@pytest.fixture()
def mx(monkeypatch):
    """numpy in place of MLX, on an M5."""
    core = Mlx()
    core.device_info = lambda: {"architecture": "applegpu_g17d"}
    core.cpu, core.stream = "cpu", MagicMock()
    monkeypatch.setattr(mlx, "core", core)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    return core


class Layer:
    """Doubles each word, and notes how many it gets at once."""

    def __init__(self, bits=None):
        self.seen = []
        if bits:
            self.bits = bits

    def __call__(self, words):
        self.seen.append(words.shape)
        return words * 2

    as_linear = __call__


@pytest.mark.ac("MLX-290:AC1")
@pytest.mark.ticket("MLX-281")
@pytest.mark.parametrize("requests", [1, 3])
def test_the_words_go_at_once_and_nothing_is_added_to_a_small_group(mx, requests):
    layer, words = Layer(4), np.repeat(WORDS, requests, axis=0)

    assert np.array_equal(engine_checks.together(layer, words), words * 2)
    assert layer.seen == [(3 * requests, 8)]


@pytest.mark.ac("MLX-290:AC1")
def test_the_words_of_a_check_go_together_and_one_word_as_before(mx):
    class Verifier:
        def _one(self, *_given, **_options):
            return "one"

        _linear = _linears = _embedding_as_linear = quantized_linear = quantized_argmax = _one

    engine_checks._check_words(Verifier)
    verifier, one = Verifier(), WORDS[:, :1]
    calls = (
        lambda x: verifier._linear(Layer(4), x), lambda x: verifier._linears([Layer(4)], x),
        lambda x: verifier._embedding_as_linear(Layer(4), x), lambda x: verifier.quantized_linear(Layer(4), x),
    )

    assert all(np.array_equal(np.squeeze(call(WORDS)), WORDS[0] * 2) for call in calls)
    assert [call(one) for call in calls] == ["one"] * 4
    assert verifier.quantized_argmax(Layer(4), WORDS).tolist() == [[7, 7, 7]]
    assert verifier.quantized_argmax(Layer(4), WORDS, token_mask="some") == verifier.quantized_argmax(Layer(4), one) == "one"


@pytest.mark.ac("MLX-290:AC1")
def test_the_layer_that_the_other_families_share_is_replaced_everywhere(mx, monkeypatch):
    def native_batch_linear(_module, _x):
        return "one"

    family = ModuleType("family")
    family.native_batch_linear = native_batch_linear
    monkeypatch.setitem(sys.modules, "family", family)
    engine_checks._share(native_batch_linear)

    assert np.array_equal(family.native_batch_linear(Layer(4), WORDS), WORDS * 2)
    assert family.native_batch_linear(Layer(4), WORDS[:, :1]) == "one"


@pytest.mark.ticket("MLX-307")
@pytest.mark.ac("MLX-307:AC1")
@pytest.mark.parametrize(("words", "launches"), [(1, 3), (5, 3), (engine_checks._LONG + 1, 0)])
def test_the_gpu_starts_while_the_next_layers_are_prepared(mx, words, launches):
    class Verifier:
        def _layer(self, layer, hidden, mask):
            return hidden + layer

    launched, hidden = [], np.zeros((1, words, 8))
    mx.async_eval = launched.append
    engine_checks._start_early(Verifier)
    for _ in range(3 * engine_checks._LAYERS_AT_ONCE):
        hidden = Verifier()._layer(1, hidden, None)

    assert (hidden == 3 * engine_checks._LAYERS_AT_ONCE).all() and len(launched) == launches


def test_the_attention_of_a_check_looks_back_once():
    asked = []
    language = SimpleNamespace(_qwen3_5_left_padded_attention=lambda *_given, mask, **_options: "shifted" if mask == "shift" else None)
    base = SimpleNamespace(scaled_dot_product_attention=lambda *_given, mask, **_options: asked.append(mask) or "together")
    engine_checks._look_back_once(language, base)

    def attention(count, mask):
        return language._qwen3_5_left_padded_attention(np.zeros((1, 2, count, 4)), None, None, cache=None, scale=1.0, mask=mask)

    assert (attention(3, "shift"), attention(1, None), attention(3, None), attention(3, "mine")) == ("shifted", None, "together", "together")
    assert asked == ["causal", "mine"]


@pytest.fixture()
def rounds(mx):
    def _walk(model, hidden, guesses, _sampler, _budgets, **_places):
        return model.speculative_logits_from_hidden(hidden).argmax(axis=-1).tolist(), guesses

    module = SimpleNamespace(
        _mtp_verify_target=lambda _model, tokens, sample_target_tokens: SimpleNamespace(hidden=WORDS, target_tokens=tokens),
        _mtp_logits_from_hidden=lambda _model, hidden: hidden[..., ::-1],
        _speculative_walk_batch=lambda guesses, words, _budgets: ([3], words.tolist()),
        _speculative_walk_batch_uniform_acceptance=lambda _guesses, words, kept, _budgets: (min(kept), words.tolist()),
        _speculative_walk_batch_deferred_greedy=_walk, _speculative_walk_batch_deferred_uniform=_walk,
    )
    engine_checks._choose_words_at_once(module)
    return module


def test_the_best_words_are_chosen_at_once_when_the_family_does_not(rounds):
    assert rounds._mtp_verify_target(None, None).target_tokens.tolist() == [[0, 0, 0]]
    assert rounds._mtp_verify_target(None, "found").target_tokens == "found"
    assert rounds._mtp_verify_target(None, None, sample_target_tokens=False).target_tokens is None


@pytest.mark.ac("MLX-290:AC4")
def test_the_drawn_words_are_drawn_at_once(rounds, monkeypatch):
    monkeypatch.setattr(engine_mtp, "drawn", lambda scores, _sampler, **places: scores.argmax(axis=-1) + places["base_positions"][0])
    drawing, places = SimpleNamespace(sample_target=None), {"row_ids": [0], "base_positions": [5]}

    assert rounds._speculative_walk_batch_deferred_greedy(None, WORDS, "guesses", drawing, [9], **places) == ([3], [[5, 5, 5]])
    assert rounds._speculative_walk_batch_deferred_uniform(None, WORDS, "guesses", drawing, [9], **places) == (3, [[5, 5, 5]])
    assert rounds._speculative_walk_batch_deferred_greedy(None, WORDS, "guesses", None, [9], **places) == ([[0, 0, 0]], "guesses")


def test_the_masks_of_gemma_do_not_wait_for_the_gpu(mx):
    model = type("Model", (), {"_make_masks": lambda self, hidden, cache: [hidden.shape[1], cache]})
    mx.array = np.ndarray
    engine_checks._prepare_masks_aside(model)

    assert [model()._make_masks(np.zeros((1, count, 4)), "cache") for count in (1, 3, 40)] == [[1, "cache"], [3, "cache"], [40, "cache"]]
    mx.stream.assert_called_once_with("cpu")


@pytest.fixture()
def attend(monkeypatch):
    """The attention of Qwen4: what each way to compute it receives."""
    language = ModuleType(engine_checks._QWEN)
    language._qwen3_5_left_padding_info = lambda cache: cache.shift
    monkeypatch.setitem(sys.modules, language.__name__, language)

    class Verifier:
        def _qsa_attention(self, *_given):
            return "two by two"

        def _linear(self, _layer, words):
            return words

        def _attention(self, _attention, _words, mask, *_more):
            return "whole text", mask

    engine_checks._attend_once(Verifier)

    class Attention:
        indexer = SimpleNamespace(
            compress_ratio=4, block_topk=512, n_heads=1, head_dim=4, index_qk_proj=None,
            _default_position_ids=lambda *_given: "places",
        )

        def __call__(self, _words, mask, *_more):
            return "chosen blocks", mask

    def _attend(words, mask, before=100, shift=None, **cache):
        kept = []
        cache = SimpleNamespace(**{"offset": before} | cache, shift=shift, update_indexer=lambda keys, places: kept.append((keys.shape, places)))
        return Verifier()._qsa_attention(Attention(), words, cache, None, mask), kept

    return _attend


@pytest.mark.ac("MLX-290:AC4")
def test_the_attention_of_qwen4_is_computed_once(attend):
    assert attend(WORDS, "causal") == (("whole text", "causal"), [((1, 3, 4), "places")])
    assert attend(WORDS, np.ones((3, 3)), shift=(None, 0), index_offset=100)[0] == ("whole text", "causal")
    assert attend(WORDS, "causal", before=4000) == (("chosen blocks", "causal"), [])


@pytest.mark.parametrize(("words", "mask", "options"), [
    (WORDS[:, :1], "causal", {}), (np.repeat(WORDS, 2, axis=0), "causal", {}), (WORDS, "other", {}),
    (WORDS, None, {"shift": (None, 3)}), (WORDS, "causal", {"before": np.array([4, 5])}),
])
def test_the_other_cases_stay_with_mlx_vlm(attend, words, mask, options):
    assert attend(words, mask, **options) == ("two by two", [])


@pytest.mark.ac("MLX-290:AC5")
@pytest.mark.parametrize("architecture", ["applegpu_g16s", "", "other"])
def test_a_mac_without_neural_units_keeps_mlx_vlm(mx, monkeypatch, architecture):
    mx.device_info = lambda: {"architecture": architecture}
    monkeypatch.setattr(engine_checks.importlib, "import_module", None)
    engine_checks.install_in_mlx_vlm("qwen4_moe")

    mx.metal.is_available = lambda: False
    assert not engine_checks.has_neural_accelerators()


@pytest.mark.ac("MLX-290:AC5")
def test_another_mlx_vlm_keeps_its_way_and_the_log_says_so(mx, monkeypatch, caplog):
    monkeypatch.setattr(engine_checks.importlib, "import_module", lambda _name: SimpleNamespace())
    with caplog.at_level(logging.WARNING, logger=engine_checks.__name__):
        engine_checks.install_in_mlx_vlm("gemma4")

    assert "one after the other" in caplog.text


@pytest.mark.parametrize(("model_type", "own"), [("gemma4", ["masks"]), ("qwen4_moe", ["attention"]), ("qwen3_5", []), (None, [])])
def test_what_only_one_family_needs(mx, monkeypatch, model_type, own):
    done = []
    for name in ("_check_words", "_start_early", "_look_back_once", "_share", "_choose_words_at_once"):
        monkeypatch.setattr(engine_checks, name, lambda *_parts: done.append("all"))
    monkeypatch.setattr(engine_checks, "_prepare_masks_aside", lambda _model: done.append("masks"))
    monkeypatch.setattr(engine_checks, "_attend_once", lambda _verifier: done.append("attention"))
    monkeypatch.setattr(engine_checks.importlib, "import_module", lambda _name: MagicMock())
    engine_checks.install_in_mlx_vlm(model_type)

    assert done == ["all"] * 5 + own


@needs_gpu
@pytest.mark.ac("MLX-290:AC4")
def test_a_check_finds_the_scores_of_one_word_after_the_other():
    """In a process of its own: it changes the engine."""
    done = subprocess.run([sys.executable, "-B", "-c", _COMPARE], capture_output=True, text=True, timeout=240, check=True)
    report = json.loads(done.stdout.splitlines()[-1])

    assert set(report) == {"qwen3_5", "qwen4_exp", "gemma4"} and all(apart < 0.05 for apart in report.values()), report


_COMPARE = """
import json, mlx.core as mx
from orchestrator import engine_checks
from orchestrator.tests.tiny_models import tiny_model
from mlx_vlm.speculative import mtp

WORDS = [[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]]

def scores(model, size):
    cache, found = model.make_cache(), []
    mx.eval(model(mx.array([WORDS[0][:6]]), cache=cache).logits)
    for start in range(6, 14, size):
        check = mtp._mtp_verify_target(model, mx.array([WORDS[0][start:start + size]]), cache, None, sample_target_tokens=False)
        found.append(mtp._mtp_logits_from_hidden(model, check.hidden).astype(mx.float32))
        mx.eval(found[-1])
        check.commit(model, cache, [size - 1], size)
    return mx.concatenate(found, axis=1)

report = {}
for family in ("qwen3_5", "qwen4_exp", "gemma4"):
    mx.random.seed(290)
    model = tiny_model("mlx_vlm", family)
    before = scores(model, 1)
    engine_checks.install_in_mlx_vlm(family)
    report[family] = (mx.abs(scores(model, 4) - before).max() / mx.abs(before).max()).item()
print(json.dumps(report))
"""
