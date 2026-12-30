"""MLX-288: a long text is read in fewer passes over the memory, by every family that has such layers."""

import importlib
import logging
import os
import sys
import types
from functools import partial

import pytest

from orchestrator import engine_fused, fused_expert_blocks, fused_linear_attention, fused_long_texts
from orchestrator.tests import numpy_engine as plain
from orchestrator.tests import test_engine_linear_attention_mlx279 as linear

pytestmark = pytest.mark.ticket("MLX-288")
needs_gpu = pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("NADIR_CI_STUB_MLX", "").strip().lower() in ("1", "true", "yes", "on"),
    reason="needs the GPU of a Mac",
)
np = plain.np


# How the programs are chosen and launched, without a GPU.


@pytest.fixture
def without_gpu(monkeypatch):
    """`engine` counts the recurrences that are left to the engine."""
    fake = plain.install(monkeypatch, fused_long_texts, fused_expert_blocks, fused_linear_attention)
    monkeypatch.setattr(fused_long_texts, "_TYPES", (np.float16,))
    fake.engine = 0

    def update(_q, _k, v, _a, _b, _rates, _bias, state, lower_bound):
        fake.engine += 1
        return v, state

    module = types.SimpleNamespace(compute_g=lambda _rates, a, _bias: a, gated_delta_update=update)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.gated_delta", module)
    return fake


def _numbers(*shape, dtype=np.float16):
    return np.zeros(shape, dtype=dtype)


def _block(shared=True, **changes):
    experts = plain.Layer({
        "gate_proj": plain.Linear(256, 128), "up_proj": plain.Linear(256, 128), "down_proj": plain.Linear(128, 256),
        "activation": lambda up, _gate: up,
    })
    block = {"gate": plain.Linear(256, 16), "switch_mlp": experts, "top_k": 3, "norm_topk_prob": True}
    if shared:
        block |= {"shared_expert": plain.Linear(256, 256), "shared_expert_gate": plain.Linear(256, 1)}
    return plain.Layer(block | changes)


@pytest.mark.parametrize("shape", [(1, 9), (2, 300), (16, 1)])
@pytest.mark.parametrize("shared", [True, False])
def test_ac1_the_answers_of_the_experts_are_added_where_they_are(without_gpu, shape, shared):
    x = _numbers(*shape, 256)

    assert fused_expert_blocks.fused(_block(shared), x).shape == x.shape
    assert without_gpu.launched == ["nadir_long_add_experts"]


def test_ac1_the_shares_may_be_those_of_the_chosen_experts_only(without_gpu):
    family = fused_expert_blocks.Family(only_chosen=True)
    block = _block(_shared_expert_scale=lambda x: x[..., :1])

    assert fused_expert_blocks.fused(block, _numbers(1, 9, 256), family) is not None


def test_ac5_other_blocks_are_left_to_the_engine(without_gpu):
    x = _numbers(1, 9, 256)

    assert fused_expert_blocks.fused(_block(expert_bias="bias"), x) is None
    assert fused_expert_blocks.fused(_block(), x.astype("float32")) is None
    assert fused_expert_blocks.fused(_block(), x, linear="its own way") is None  # Fast generation is exact to the bit.
    assert without_gpu.launched == []


def _norm(width=512, group=256):
    return types.SimpleNamespace(group_size=group, weight=_numbers(width), eps=1e-6)


@pytest.mark.parametrize("group", [256, None])
def test_ac3_a_normalization_takes_one_program(without_gpu, group):
    x = _numbers(2, 40, 512)

    assert fused_long_texts.norm(_norm(group=group), x).shape == x.shape
    assert without_gpu.launched == ["nadir_long_norm"]
    for other in (_norm(width=256), _norm(group=16)):
        assert fused_long_texts.norm(other, x) is None
    assert fused_long_texts.norm(_norm(), _numbers(1, 8, 512)) is None


@pytest.mark.parametrize("what, ask", [
    ("a normalization", lambda: fused_long_texts.norm(_norm(), _numbers(1, 9, 512))),
    ("a block of experts", lambda: fused_expert_blocks.fused(_block(), _numbers(1, 9, 256))),
])
def test_ac5_a_program_that_metal_refuses_is_said_once(without_gpu, caplog, what, ask):
    without_gpu.refuses = True

    with caplog.at_level(logging.WARNING):
        assert [ask(), ask()] == [None, None]
    assert caplog.text.count(f"failed on {what}") == 1 and caplog.text.count("ordinary speed") == 1


HEADS = 4


def _net(width=128, values=None, bound=None):
    """What a reader of ``fused_linear_attention`` finds in a layer, and its projections."""
    values = values or width
    shape = fused_linear_attention._Shape(**{
        "dtype": np.float16, "heads": (HEADS, HEADS), "widths": (width, values), "kernel": 4, "qk_eps": 1e-6, "norm_eps": 1e-6,
        "has_silu": True, "lower_bound": bound, "keeps_each": bound is not None,
    })
    channels = HEADS * (2 * width + values)
    weights = _numbers(channels, 4, 1), _numbers(HEADS), _numbers(HEADS * (width if bound else 1)), _numbers(values)
    return fused_linear_attention._Layer(shape, weights), channels


def _read(net, channels, cache, tokens=20):
    width = net.shape.widths[1]
    projected = fused_linear_attention._Projected(
        qkv=_numbers(1, tokens, channels), a=_numbers(1, tokens, HEADS * (width if net.shape.keeps_each else 1)),
        b=_numbers(1, tokens, HEADS), gate=_numbers(1, tokens, HEADS * width),
    )
    layer = types.SimpleNamespace(training=False)
    return fused_linear_attention._fused(layer, _numbers(1, tokens, 512), None, cache, lambda: net, lambda: projected, 1)


@pytest.mark.parametrize("width, bound, by_engine", [(128, None, 0), (64, None, 2), (128, -5.0, 2)])
def test_ac2_a_linear_attention_has_one_program_before_and_one_after(without_gpu, width, bound, by_engine):
    net, channels = _net(width, bound=bound)
    cache = linear._ListCache([None, None])

    answers = [_read(net, channels, cache) for _ in range(2)]  # From nothing, then after what was read.

    assert [answer.shape for answer in answers] == [(1, 20, HEADS * width)] * 2
    assert cache[0].shape == (1, 3, channels) and cache[1].shape == (1, HEADS, width, width) and cache.advanced == 40
    assert without_gpu.launched.count("nadir_long_prepare_attention") == without_gpu.launched.count("nadir_long_finish_attention") == 2
    assert without_gpu.engine == by_engine and without_gpu.launched.count("nadir_long_recurrence") == 2 - by_engine


def test_ac5_other_linear_attentions_are_left_to_the_engine(without_gpu):
    net, channels = _net(128, values=64)
    cache = linear._RichCache([None, None])
    assert _read(net, channels, cache) is None
    cache.history_capacity = 3  # Fast generation may go back.
    assert _read(*_net(), cache) is None

    assert without_gpu.launched == [] and list(cache) == [None, None]
    assert not fused_linear_attention._state["broken"]


@pytest.mark.parametrize("answers", [True, False])
def test_ac3_the_normalization_of_qwen4_uses_the_program(monkeypatch, answers):
    class Norm:
        def __call__(self, x):
            return "engine"

    modules = {
        engine_fused._QWEN4: types.SimpleNamespace(Qwen4ExpRMSNorm=Norm),
        engine_fused._LONG_TEXTS: types.SimpleNamespace(norm=lambda _norm, _x: "fused" if answers else None),
    }
    monkeypatch.setattr(engine_fused.importlib, "import_module", modules.__getitem__)

    engine_fused._fuse_long_norms()

    assert Norm()("x") == ("fused" if answers else "engine")


# The numbers, on the GPU of a Mac. The experts of every family: test_engine_every_family_mlx285.py.


@needs_gpu
@pytest.mark.parametrize("group", [512, 128])
def test_ac4_a_normalization_gives_the_numbers_of_the_engine(group):
    mx, language = importlib.import_module("mlx.core"), importlib.import_module(engine_fused._QWEN4)
    mx.random.seed(288)
    norm = language.Qwen4ExpRMSNorm(512, eps=1e-6, group_size=group)
    norm.weight = mx.random.normal(norm.weight.shape).astype(mx.bfloat16)
    x = (mx.random.normal((2, 40, 512)) * 5).astype(mx.bfloat16)

    answer, expected = fused_long_texts.norm(norm, x), norm(x)

    assert answer.dtype == expected.dtype and linear._error(mx, answer, expected.astype(mx.float32)) < 0.005


@needs_gpu
@pytest.mark.parametrize("module, layer, reader", linear.NETS)
def test_ac2_ac4_a_linear_attention_reads_in_pieces_with_the_numbers_of_the_engine(monkeypatch, module, layer, reader):
    monkeypatch.setattr(fused_linear_attention, "_state", {"broken": False})
    mx = importlib.import_module("mlx.core")
    language, library = importlib.import_module(module), module.split(".")[0]
    mx.random.seed(288)
    net = linear._tiny_layer(module, layer)
    more = {
        "fused_glm5": {"linear": getattr(language, "linear", None)}, "fused_kimi_linear": {"is_mean": library == "mlx_vlm"},
    }
    fused = partial(getattr(fused_linear_attention, reader), **more.get(reader, {}))
    last = net["out_proj" if "out_proj" in net else "o_proj"]
    caches = importlib.import_module(f"{library}.models.cache").ArraysCache
    of_engine, of_program = (caches(4 if reader == "fused_kimi_linear" else 2) for _ in range(2))

    for tokens in (40, 25, 2):  # From nothing, then after what was read, then the first words of the answer.
        x = mx.random.normal((2, tokens, last.weight.shape[0])).astype(mx.bfloat16)
        expected, answer = net(x, cache=of_engine), fused(net, x, None, of_program)
        assert linear._error(mx, last(answer), expected.astype(mx.float32)) < 0.05
        for ours, its in zip(of_program.cache, of_engine.cache, strict=True):
            assert ours.shape == its.shape and linear._error(mx, ours, its.astype(mx.float32)) < 0.05
