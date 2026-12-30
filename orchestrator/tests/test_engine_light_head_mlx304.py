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


class Linear(dict):
    """A layer of the engine: its weights are the items of a dictionary."""

    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(name)

    def parameters(self):
        return dict(self)


class QuantizedLinear(Linear):
    def __init__(self, width=64, rows=8, bias=True, group_size=64, bits=6, **weights):
        groups = np.ones((rows, width // 64))
        super().__init__(weights or {"weight": np.zeros((rows, width * bits // 32)), "scales": groups, "biases": groups})
        self.bits, self.group_size, self.mode = bits, group_size, "affine"


@pytest.fixture
def engine(monkeypatch):
    """The engine: ``made`` lists the pieces that it compressed."""
    made = []

    def quantize(weight, group_size, bits):
        made.append((len(weight), group_size, bits))
        groups = np.zeros((len(weight), weight.shape[1] // group_size))
        return weight[:, : weight.shape[1] * bits // 32], groups, groups

    core = types.SimpleNamespace(
        quantize=quantize, concatenate=np.concatenate, eval=lambda *_values: None,
        dequantize=lambda _weight, scales, _biases, group_size, bits, mode: np.zeros((len(scales), scales.shape[1] * group_size)),
    )
    layers = types.SimpleNamespace(Linear=Linear, QuantizedLinear=QuantizedLinear)
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=core, nn=layers))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx.nn", layers)
    return made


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
@pytest.mark.parametrize("head", [QuantizedLinear(rows=40), Linear(weight=np.zeros((40, 128)))], ids=["6 bits", "not compressed"])
def test_ac1_the_accelerator_guesses_with_a_light_copy(engine, drafter, monkeypatch, head):
    monkeypatch.setattr(engine_light_head, "_ROWS_AT_ONCE", 16)
    before = {name: value.shape for name, value in head.items()}
    draft = drafter().bind(head)
    assert engine == [(16, 64, 3), (16, 64, 3), (8, 64, 3)]
    assert (draft._lm_head_fn.bits, len(draft._lm_head_fn.weight), draft._greedy_argmax_fn) == (3, 40, None)
    assert {name: value.shape for name, value in head.items()} == before


@pytest.mark.ac("MLX-304:AC2")
def test_ac2_one_copy_for_each_model(engine, drafter):
    head = QuantizedLinear()
    first, second = drafter().bind(head), drafter().bind(head)
    assert first._lm_head_fn is second._lm_head_fn and len(engine) == 1
    assert drafter().bind(QuantizedLinear())._lm_head_fn is not first._lm_head_fn


@pytest.mark.ac("MLX-304:AC3")
@pytest.mark.parametrize("head", [
    QuantizedLinear(bits=4), Linear(weight=np.zeros((8, 100))), Linear(weight=np.zeros((8, 64)), bias=np.zeros(8)), len,
], ids=["already light", "another width", "with a bias", "shared with the input"])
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
    head = nn.Linear(256, 2000, bias=False)
    head.weight = mx.random.normal((2000, 256))
    words = mx.random.randint(0, 2000, (50,))
    asked = head.weight[words]
    for real in (head, nn.QuantizedLinear.from_linear(head, group_size=64, bits=6)):
        light = engine_light_head._light_copy(real)
        assert mx.array_equal(light(asked).argmax(axis=-1), words) and light.weight.nbytes < real.weight.nbytes
        assert "light_copy" not in real.parameters()


@needs_gpu
@pytest.mark.ac("MLX-304:AC1")
def test_ac1_this_mlx_vlm_can_guess_with_it():
    import importlib

    for module, name in engine_light_head._DRAFTERS.items():
        assert callable(getattr(importlib.import_module(module), name).bind)
