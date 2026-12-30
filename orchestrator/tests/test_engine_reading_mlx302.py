"""MLX-302: the models of Qwen4 read a long text in fewer passes over the memory, and in larger pieces."""

import importlib
import logging
import os
import sys
import types

import pytest

from orchestrator import engine_fused, engine_prompts, fused_long_texts, fused_qwen4_layers
from orchestrator.tests import numpy_engine as plain

pytestmark = pytest.mark.ticket("MLX-302")
needs_gpu = pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("NADIR_CI_STUB_MLX", "").strip().lower() in ("1", "true", "yes", "on"),
    reason="needs the GPU of a Mac",
)
np = plain.np


# Without a GPU: how the programs are chosen and launched.


@pytest.fixture
def without_gpu(monkeypatch):
    fake = plain.install(monkeypatch, fused_long_texts, fused_qwen4_layers)
    monkeypatch.setattr(fused_long_texts, "_TYPES", (np.float16,))
    return fake


def _numbers(*shape):
    return np.zeros(shape, dtype=np.float16)


def _connection(inject=plain.QuantizedLinear, **changes):
    parts = {
        "hc_norm": types.SimpleNamespace(group_size=128, weight=_numbers(512), eps=1e-6), "hidden_size": 128, "hc_count": 4,
        "input_mix_weight_down": plain.Linear(512, 64), "input_mix_weight_up": plain.Linear(64, 512),
        "block_inject_weight": inject(512, 4),
    }
    return plain.Layer(parts | changes)


def _ask(connection, *added):
    return fused_long_texts.connection(connection, lambda x: x, _numbers(1, 20, 512), *added)


@pytest.mark.ac("MLX-302:AC1")
@pytest.mark.parametrize("inject", [plain.Linear, plain.QuantizedLinear])
@pytest.mark.parametrize("added, first", [((), "norm"), ((_numbers(1, 20, 128), _numbers(1, 20, 4)), "add_and_norm")])
def test_ac1_a_connection_takes_two_programs(without_gpu, inject, added, first):
    connection = _connection(inject)

    for _ in range(2):  # The table of the small projection is made once.
        mixed, streams, share = _ask(connection, *added)
        assert (mixed.shape, streams.shape, share.shape) == ((1, 20, 128), (1, 20, 512), (1, 20, 4))
    assert without_gpu.launched == [f"nadir_long_{first}", "nadir_long_mix"] * 2


@pytest.mark.ac("MLX-302:AC3")
@pytest.mark.parametrize("changes", [
    {"hc_count": 2}, {"block_inject_weight": None}, {"block_inject_weight": plain.Linear(512, 4, bias="bias")},
    {"hc_norm": types.SimpleNamespace(group_size=128, weight=_numbers(8), eps=1e-6)},
])
def test_ac3_another_connection_is_left_to_the_engine(without_gpu, changes):
    assert _ask(_connection(**changes)) is None and without_gpu.launched == []


@pytest.mark.ac("MLX-302:AC3")
def test_ac3_a_refused_mix_is_said_once(without_gpu, monkeypatch, caplog):
    launch = fused_long_texts._launch

    def refuse(name, *given):
        if name == "mix":
            raise RuntimeError("Metal")
        return launch(name, *given)

    monkeypatch.setattr(fused_long_texts, "_launch", refuse)
    with caplog.at_level(logging.WARNING):
        assert [_ask(_connection()) for _ in range(2)] == [None, None]
    assert caplog.text.count("failed on a hyper-connection") == 1


@pytest.fixture
def model():
    def answer(x, **_given):
        return x

    def layer(**parts):
        return plain.Layer({"attn_hyper_connection": "before", "mlp_hyper_connection": "after", "mlp": answer} | parts)

    layers = [
        layer(is_linear=True, linear_attn=answer),
        layer(is_linear=False, self_attn=answer, ple=lambda streams, *_given: streams),
    ]
    return types.SimpleNamespace(
        embed_tokens=lambda words: _numbers(*words.shape, 8), args=types.SimpleNamespace(hc_count=4, hidden_size=8),
        layers=layers, fa_idx=1, ssm_idx=0, hyper_connection_mixer=lambda streams: ("mixed", streams.shape),
    )


@pytest.mark.ac("MLX-302:AC1")
@pytest.mark.ac("MLX-302:AC3")
@pytest.mark.parametrize("connected", [True, False])
def test_ac1_the_answer_of_a_block_waits_for_the_next_connection(without_gpu, monkeypatch, model, connected):
    put = []

    def connection(module, _activate, streams, *added):
        return (_numbers(1, 20, 8), streams, "share") if connected else None

    def ordinary(streams):
        return _numbers(1, 20, 8), streams, "share"

    for layer in model.layers:
        layer.update(attn_hyper_connection=ordinary, mlp_hyper_connection=ordinary)
    language = types.SimpleNamespace(
        _create_qwen4_exp_attention_mask=lambda *_: None, _create_qwen3_5_ssm_mask=lambda *_: None,
        _qwen4_hyper_pointwise=lambda *_: ("activate", "mix", "share"),
        _qwen4_inject=lambda _answer, streams, _share: put.append(1) or streams,
    )
    monkeypatch.setattr(fused_long_texts, "connection", connection)
    sink = []

    def read(words, cache=(None, None), to=None):
        return fused_qwen4_layers.read(model, language, words, None, None, cache, None, to)

    assert read(_numbers(1, 20), to=sink) == ("mixed", (1, 20, 32))
    assert [streams.shape for streams in sink] == [(1, 20, 32)]
    # Two additions of their own, before the word groups and at the end: the others are in the programs.
    assert len(put) == (2 if connected else 4)
    assert read(_numbers(2, 20)) is None and read(_numbers(1, 8)) is None and read(_numbers(1, 20), cache=None) is None


@pytest.fixture
def engine(monkeypatch):
    """`answers` says if the programs accept."""
    fake = types.SimpleNamespace(answers=True)

    class Model:
        def __call__(
            self, inputs, inputs_embeds=None, mask=None, cache=None, position_ids=None, capture_layer_ids=None,
            hidden_sink=None, **kwargs,
        ):
            return "engine"

    fake.model = Model
    modules = {
        engine_fused._QWEN4: types.SimpleNamespace(Qwen4ExpModel=Model),
        engine_fused._LAYERS: types.SimpleNamespace(read=lambda *_given: "fused" if fake.answers else None),
    }
    monkeypatch.setattr(engine_fused.importlib, "import_module", modules.__getitem__)
    return fake


@pytest.mark.ac("MLX-302:AC1")
@pytest.mark.ac("MLX-302:AC3")
def test_ac1_the_model_reads_with_the_programs_when_they_fit(engine):
    engine_fused._fuse_reading_layers()
    model = engine.model()

    assert model("words") == model("words", hidden_sink=[], capture_layer_ids=[]) == "fused"
    assert model("words", hidden_sink=[], capture_layer_ids=[3]) == model("words", mask="causal") == "engine"
    engine.answers = False
    assert model("words") == "engine"


@pytest.mark.ac("MLX-302:AC3")
def test_ac3_another_engine_is_left_as_it_is(engine):
    ordinary = engine.model.__call__ = lambda self, inputs: "new"

    with pytest.raises(AttributeError):
        engine_fused._fuse_reading_layers()
    assert engine.model.__call__ is ordinary


# The size of the pieces.


@pytest.mark.ac("MLX-302:AC4")
@pytest.mark.parametrize("model_type, asked, expected", [
    ("qwen4_moe", None, "4096"), ("qwen4_exp", None, "4096"), ("qwen4_moe", "1024", None), ("qwen4_moe", "8192", "8192"),
    ("gemma4", None, None), (None, None, None), ("gemma4", "4096", "4096"),
])
def test_ac4_ac5_the_pieces_are_larger_and_the_choice_of_the_user_is_followed(model_type, asked, expected):
    settings = engine_prompts.choose_pieces(model_type, asked)

    # A kept state ends each piece: a conversation that goes on starts from the last one.
    assert settings == ({"PREFILL_STEP_SIZE": expected, "APC_CHECKPOINT_INTERVAL_TOKENS": expected} if expected else {})


# The numbers, on the GPU of a Mac.


@needs_gpu
@pytest.mark.ac("MLX-302:AC2")
@pytest.mark.parametrize("bits", [None, 4])
@pytest.mark.parametrize("is_added", [False, True])
def test_ac2_a_connection_gives_the_numbers_of_the_engine(monkeypatch, bits, is_added):
    monkeypatch.setattr(fused_long_texts, "_state", {"broken": False})
    mx, nn = importlib.import_module("mlx.core"), importlib.import_module("mlx.nn")
    language = importlib.import_module(engine_fused._QWEN4)
    mx.random.seed(302)
    connection = language.Qwen4ExpGatedResidual(types.SimpleNamespace(hc_count=4, hidden_size=320, hc_lowrank=64, rms_norm_eps=1e-6))
    connection.set_dtype(mx.bfloat16)
    if bits:
        nn.quantize(connection, 64, bits)
    streams = (mx.random.normal((2, 40, 1280)) * 3).astype(mx.bfloat16)
    added = [mx.random.normal((2, 40, size)).astype(mx.bfloat16) for size in (320, 4)] if is_added else []

    answers = fused_long_texts.connection(connection, language._qwen4_hyper_pointwise(4, 320)[0], streams, *added)

    expected = connection(language._qwen4_inject(added[0], streams, added[1]) if is_added else streams)
    for answer, right in zip(answers, expected, strict=True):
        assert (answer.shape, answer.dtype) == (right.shape, right.dtype)
        difference = mx.abs(answer.astype(mx.float32) - right.astype(mx.float32)).max()
        assert difference.item() < 0.015 * mx.abs(right.astype(mx.float32)).max().item()


@needs_gpu
@pytest.mark.ac("MLX-302:AC2")
def test_ac2_other_weights_are_seen():
    mx, nn = importlib.import_module("mlx.core"), importlib.import_module("mlx.nn")
    layer = nn.QuantizedLinear(512, 4, bias=False)
    before = fused_long_texts._table(layer)
    assert fused_long_texts._table(layer) is before
    layer.weight = mx.bitwise_invert(layer.weight)

    assert not mx.array_equal(fused_long_texts._table(layer), before)


@needs_gpu
@pytest.mark.ac("MLX-302:AC2")
@pytest.mark.ac("MLX-302:AC5")
def test_ac2_ac5_a_long_text_in_pieces_gives_the_streams_of_the_engine(monkeypatch):
    from orchestrator.tests import tiny_models

    monkeypatch.setattr(fused_long_texts, "_state", {"broken": False})
    mx, language = importlib.import_module("mlx.core"), importlib.import_module(engine_fused._QWEN4)
    whole = tiny_models.tiny_model("mlx_vlm", "qwen4_moe")
    for layer in whole.model.layers:
        layer.mlp.top_k = 8  # All of them: with random weights, a rounding is enough to choose another expert.
    caches, model = [whole.make_cache(), whole.make_cache()], whole.model

    for start, size in ((0, 40), (40, 25)):
        words, sinks = mx.random.randint(0, 500, (1, size)), ([], [])
        places = mx.arange(start, start + size)[None]
        options = {"position_ids": places, "capture_layer_ids": [], "hidden_sink": sinks[0]}
        expected = type(model).__call__(model, words, cache=caches[0], **options)
        answer = fused_qwen4_layers.read(model, language, words, None, None, caches[1], places, sinks[1])
        for one, right in ((answer, expected), (sinks[1][0], sinks[0][0])):
            difference = mx.abs((one - right).astype(mx.float32)).max() / mx.abs(right.astype(mx.float32)).max()
            assert one.shape == right.shape and difference.item() < 0.03

