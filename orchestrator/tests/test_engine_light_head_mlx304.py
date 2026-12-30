"""MLX-304: fast generation guesses with a light copy of the output layer, and the model checks with the real one."""

import logging
import os
import sys
import types

import numpy as np
import pytest

from orchestrator import engine_light_head

pytestmark = pytest.mark.ticket("MLX-304")
needs_gpu = pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("NADIR_CI_STUB_MLX", "").strip().lower() in ("1", "true", "yes", "on"),
    reason="needs the GPU of a Mac",
)


class Layer(dict):
    """A layer of the engine: its weights are the items of a dictionary. ``bits`` stands for the compression: nothing is lost here."""

    def __init__(self, weight, bits=None, group_size=64, **more):
        groups = np.zeros((len(weight), weight.shape[1] // group_size))
        super().__init__({"weight": weight} | ({"scales": groups, "biases": groups} if bits else {}) | more)
        if bits:
            self.bits, self.group_size, self.mode = bits, group_size, "affine"

    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(name)


class Linear(Layer):
    pass


class QuantizedLinear(Layer):
    pass


@pytest.fixture
def engine(monkeypatch):
    """The engine: ``made`` lists the pieces that it compressed."""
    made = []

    def quantize(weight, group_size, bits):
        made.append((len(weight), group_size, bits))
        groups = np.zeros((len(weight), weight.shape[1] // group_size))
        return np.round(weight), groups, groups

    def put_along_axis(values, places, new, axis):
        np.put_along_axis(values, places, new, axis=axis)
        return values

    monkeypatch.setattr(engine_light_head, "mx", types.SimpleNamespace(
        quantize=quantize, dequantize=lambda weight, _scales, _biases, **_format: weight, eval=lambda *_values: None,
        quantized_matmul=lambda x, weight, *_groups, **_format: x @ weight.swapaxes(-1, -2),
        concatenate=np.concatenate, arange=np.arange, full=np.full, inf=np.inf, put_along_axis=put_along_axis,
    ))
    monkeypatch.setattr(engine_light_head, "nn", types.SimpleNamespace(Linear=Linear, QuantizedLinear=QuantizedLinear))
    return made


def _weights(words=1280, width=128):
    return np.random.default_rng(4).normal(size=(words, width)) * 3


@pytest.fixture
def drafter(monkeypatch):
    class Drafter:
        def bind(self, model):
            self._lm_head_fn, self._greedy_argmax_fn = model, "shortcut"
            return self

    modules = {module: types.SimpleNamespace(**{name: Drafter}) for module, name in list(engine_light_head._DRAFTERS.items())[:1]}
    monkeypatch.setattr(engine_light_head, "_DRAFTERS", dict(list(engine_light_head._DRAFTERS.items())[:1]))
    monkeypatch.setattr(engine_light_head.importlib, "import_module", modules.__getitem__)
    engine_light_head.install_in_mlx_vlm()
    return Drafter


@pytest.mark.ac("MLX-304:AC1")
@pytest.mark.parametrize("bits", [6, None], ids=["6 bits", "not compressed"])
def test_ac1_the_accelerator_guesses_with_a_light_copy(engine, drafter, monkeypatch, bits):
    monkeypatch.setattr(engine_light_head, "_ROWS_AT_ONCE", 512)
    weight = _weights()
    draft = drafter().bind((QuantizedLinear if bits else Linear)(weight, bits))
    assert engine == [(512, 64, 2), (512, 64, 2), (256, 64, 2)] and draft._greedy_argmax_fn is None
    hidden = weight[[[5, 700], [1279, 0], [64, 65]]]
    scores, real = draft._lm_head_fn(hidden), hidden @ weight.T
    kept = np.isfinite(scores)
    assert scores.shape == real.shape and (kept.sum(axis=-1) == engine_light_head._PICKED).all()
    assert np.allclose(scores[kept], real[kept]) and (scores.argmax(axis=-1) == real.argmax(axis=-1)).all()


@pytest.mark.ac("MLX-304:AC2")
def test_ac2_one_copy_for_each_model(engine, drafter):
    head = QuantizedLinear(_weights(), 6)
    first, second = drafter().bind(head), drafter().bind(head)
    assert first._lm_head_fn is second._lm_head_fn and len(engine) == 1
    assert drafter().bind(QuantizedLinear(_weights(), 6))._lm_head_fn is not first._lm_head_fn


@pytest.mark.ac("MLX-304:AC3")
@pytest.mark.parametrize("head", [
    QuantizedLinear(_weights(), 2), Linear(_weights(width=100)), Linear(_weights(words=1000)), Linear(_weights(), bias=np.zeros(1280)), len,
], ids=["already light", "another width", "another number of words", "with a bias", "shared with the input"])
def test_ac3_the_other_layers_stay_as_they_are(engine, drafter, head):
    draft = drafter().bind(head)
    assert draft._lm_head_fn is head and draft._greedy_argmax_fn == "shortcut" and not engine


@pytest.mark.ac("MLX-304:AC3")
def test_ac3_another_engine_guesses_as_before(monkeypatch, caplog):
    monkeypatch.setattr(engine_light_head.importlib, "import_module", lambda _name: types.SimpleNamespace())
    with caplog.at_level(logging.WARNING):
        engine_light_head.install_in_mlx_vlm()
    assert len(caplog.records) == len(engine_light_head._DRAFTERS)


@needs_gpu
@pytest.mark.ac("MLX-304:AC1")
def test_ac1_the_real_copy_finds_the_same_words():
    import mlx.core as mx
    import mlx.nn as nn

    mx.random.seed(4)
    plain = nn.Linear(256, 2048, bias=False)
    plain.weight = mx.random.normal((2048, 256))
    words = mx.random.randint(0, 2048, (2, 50))
    hidden = plain.weight[words] + 0.3 * mx.random.normal((2, 50, 256))
    for real in (plain, nn.QuantizedLinear.from_linear(plain, group_size=64, bits=6)):
        light = engine_light_head._light_copy(real)
        scores, best = light(hidden), real(hidden)
        assert mx.array_equal(scores.argmax(axis=-1), best.argmax(axis=-1))
        assert mx.allclose(scores.max(axis=-1), best.max(axis=-1), rtol=0.002)
        assert light.light[0].nbytes < real.weight.nbytes and "light_copy" not in real.parameters()


@needs_gpu
@pytest.mark.ac("MLX-304:AC1")
def test_ac1_this_mlx_vlm_can_guess_with_it():
    import importlib

    for module, name in engine_light_head._DRAFTERS.items():
        assert callable(getattr(importlib.import_module(module), name).bind)
