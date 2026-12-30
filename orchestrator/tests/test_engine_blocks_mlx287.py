"""MLX-287: the choice of the experts, the layers of Qwen4 and its word groups are computed in few GPU programs."""

import importlib
import logging
import os
import sys
import types

import pytest

from orchestrator import engine_fused, fused_expert_blocks, fused_qwen4_layers, word_groups

pytestmark = pytest.mark.ticket("MLX-287")
needs_gpu = pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("NADIR_CI_STUB_MLX", "").strip().lower() in ("1", "true", "yes", "on"),
    reason="needs the GPU of a Mac",
)


# Where the programs are used, with engines that are replaced.


@pytest.fixture
def engine(monkeypatch):
    """`answers` says if the programs accept."""
    fake = types.SimpleNamespace(answers=True, asked=[])

    class Block(dict):
        def __call__(self, x):
            return "engine"

    class Invariant:
        _linear = "its own way"

        def _feed_forward(self, feed_forward, x):
            return "engine"

        def _model(self, model, inputs, cache, inputs_embeds, position_ids):
            return "engine"

    class Words:
        def __call__(self, input_ids, cache):
            return "engine"

    def fused(*given, **named):
        fake.asked.append((given, named))
        return "fused" if fake.answers else None

    fake.block, fake.invariant, fake.words = Block, Invariant, Words
    modules = {name: types.SimpleNamespace(**{block: Block}) for name, block, _names in engine_fused._BLOCKS_IN_MLX_VLM[:1]}
    modules |= {
        engine_fused._VERIFIER: types.SimpleNamespace(Qwen3_5BatchInvariantForward=Invariant),
        engine_fused._QWEN4: types.SimpleNamespace(Qwen4ExpBatchInvariantForward=Invariant, Qwen4ExpNGramEmbedding=Words),
        engine_fused._BLOCKS: types.SimpleNamespace(fused=fused, Family=fused_expert_blocks.Family),
        engine_fused._LAYERS: types.SimpleNamespace(model=fused), engine_fused._WORD_GROUPS: types.SimpleNamespace(fused=fused),
    }
    monkeypatch.setattr(engine_fused.importlib, "import_module", modules.__getitem__)
    return fake


def _install():
    engine_fused._install_expert_blocks(engine_fused._BLOCKS_IN_MLX_VLM[:1], engine_fused._VERIFIER)
    engine_fused._install_qwen4_layers()


def _answers(engine):
    invariant = engine.invariant()
    return [
        engine.block()("x"), invariant._feed_forward(engine.block(switch_mlp="experts"), "x"),
        invariant._model("model", "inputs", "cache", None, None), engine.words()("words", "cache"),
    ]


def test_ac1_ac3_ac4_the_programs_are_used(engine):
    _install()

    assert _answers(engine) == ["fused"] * 4
    assert engine.asked[0][1]["family"].score == "router"  # gpt-oss is the first of the list.
    assert engine.asked[1][1] == {"linear": "its own way"}


def test_ac5_the_engine_answers_when_the_programs_do_not_fit(engine):
    _install()
    engine.answers = False

    assert _answers(engine) == ["engine"] * 4


def test_ac5_a_layer_without_experts_is_left_to_the_engine(engine):
    _install()

    assert engine.invariant()._feed_forward({}, "x") == "engine" and engine.asked == []


def test_ac5_another_engine_is_left_as_it_is(engine, caplog):
    engine.block.__call__ = lambda self, x, more=None: "new"
    engine.words.__call__ = lambda self, x: "new"
    engine.invariant._feed_forward = lambda self, x: "new"
    engine.invariant._model = lambda self, x: "new"
    before = [dict(vars(one)) for one in (engine.block, engine.words, engine.invariant)]

    with caplog.at_level(logging.WARNING):
        _install()

    assert [dict(vars(one)) for one in (engine.block, engine.words, engine.invariant)] == before
    assert caplog.text.count("ordinary speed") == 4


# The numbers, on the GPU of a Mac.


def _block(module="mlx_lm.models.qwen3_next", name="Qwen3NextSparseMoeBlock", **changes):
    mx, nn = importlib.import_module("mlx.core"), importlib.import_module("mlx.nn")
    settings = {
        "hidden_size": 256, "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128, "num_experts": 16,
        "num_experts_per_tok": 3, "norm_topk_prob": True,
    }
    mx.random.seed(287)
    block = getattr(importlib.import_module(module), name)(types.SimpleNamespace(**settings | changes))
    block.set_dtype(mx.bfloat16)
    nn.quantize(block, 32, 4, class_predicate=lambda path, _layer: path != "gate" and hasattr(_layer, "to_quantized"))
    block.eval()
    return mx, block


@pytest.fixture
def ready(monkeypatch):
    monkeypatch.setattr(fused_expert_blocks, "_state", {"broken": False})


@needs_gpu
@pytest.mark.parametrize("shape", [(1, 1), (1, 2), (3, 1), (2, 4)])
@pytest.mark.parametrize("norm", [True, False])
def test_ac2_the_numbers_are_those_of_the_engine(ready, shape, norm):
    mx, block = _block(norm_topk_prob=norm)
    x = mx.random.normal((*shape, 256)).astype(mx.bfloat16)

    for _ in range(2):  # The second time, all is ready.
        answer, expected = fused_expert_blocks.fused(block, x), block(x)
        assert (answer.shape, answer.dtype) == (expected.shape, expected.dtype)
        assert mx.allclose(answer.astype(mx.float32), expected.astype(mx.float32), rtol=0, atol=0.015 * mx.abs(expected).max().item())


@needs_gpu
def test_ac2_other_weights_are_seen(ready):
    mx, block = _block()
    x = mx.random.normal((1, 1, 256)).astype(mx.bfloat16)
    before = fused_expert_blocks.fused(block, x)
    block.gate.weight = -block.gate.weight

    after, expected = fused_expert_blocks.fused(block, x), block(x)

    assert not mx.array_equal(before, after)
    assert mx.allclose(after.astype(mx.float32), expected.astype(mx.float32), rtol=0, atol=0.015 * mx.abs(expected).max().item())


@needs_gpu
def test_ac5_what_does_not_fit_is_left_to_the_engine(ready):
    mx, block = _block()

    def answer(tokens=1, dtype=mx.bfloat16):
        return fused_expert_blocks.fused(block, mx.zeros((1, tokens, 256), dtype=dtype))

    assert answer() is not None and answer(tokens=9) is None and answer(dtype=mx.float32) is None
    block.sharding_group = "two Macs"
    assert answer() is None
    block.sharding_group = None
    block.train()
    assert answer() is None


@needs_gpu
def test_ac5_a_program_that_metal_refuses_is_said_once(ready, monkeypatch, caplog):
    mx, block = _block()

    def refuse(*_given):
        raise RuntimeError("Metal")

    monkeypatch.setattr(fused_expert_blocks, "_run", refuse)
    with caplog.at_level(logging.WARNING):
        assert [fused_expert_blocks.fused(block, mx.zeros((1, 1, 256), dtype=mx.bfloat16)) for _ in range(2)] == [None, None]
    assert caplog.text.count("ordinary speed") == 1


# The layers and the word groups of Qwen4.


@pytest.fixture(scope="module")
def qwen4():
    from orchestrator.tests import tiny_models

    model = tiny_models.tiny_model("mlx_vlm", "qwen4_moe")
    for layer in model.model.layers:
        layer.mlp.top_k = 8  # All of them: with random weights, a rounding is enough to choose another expert.
    return model


@needs_gpu
@pytest.mark.parametrize("requests, tokens", [(1, 1), (1, 4), (3, 1)])
def test_ac3_the_layers_of_qwen4_give_the_same_streams(qwen4, requests, tokens):
    mx, language = importlib.import_module("mlx.core"), importlib.import_module(engine_fused._QWEN4)
    forward, inner = language.Qwen4ExpBatchInvariantForward(), qwen4.model
    caches = [qwen4.make_cache(), qwen4.make_cache()]
    given = [mx.random.randint(0, 500, (requests, size)) for size in (12, tokens, tokens)]
    for cache in caches:
        mx.eval(qwen4(given[0], cache=cache).logits)

    for turn, words in enumerate(given[1:]):
        # Without them, mlx-vlm reads beyond the positions of the first request.
        places = mx.broadcast_to(12 + turn * tokens + mx.arange(tokens), (requests, tokens))
        expected = forward._model(inner, words, caches[0], None, places)
        streams = fused_qwen4_layers.model(forward, language, inner, words, caches[1], None, places)
        assert streams.shape == expected.shape
        difference = mx.abs((streams - expected).astype(mx.float32)).max() / mx.abs(expected.astype(mx.float32)).max()
        assert difference.item() < 0.03


@needs_gpu
def test_ac3_a_long_text_is_read_by_the_engine(qwen4):
    mx, language = importlib.import_module("mlx.core"), importlib.import_module(engine_fused._QWEN4)

    words = mx.zeros((1, 17), dtype=mx.int32)
    assert fused_qwen4_layers.model(None, language, qwen4.model, words, None, None, None) is None


END = 7


def _words(shards, bits=4):
    """The table of the word groups, small: the engine makes it from prime numbers and their order."""
    mx, language = importlib.import_module("mlx.core"), importlib.import_module(engine_fused._QWEN4)
    nn = importlib.import_module("mlx.nn")
    config = types.SimpleNamespace(
        ngram_size=3, heads_per_ngram=4, vocab_size=500, seed=11, eos_token_id=END, ngram_vocab_size_base=997,
        make_ngram_vocab_size_divisible_by=64, ple_storage=None, split_ngram_parts=shards,
    )
    mx.random.seed(280)
    words = language.Qwen4ExpNGramEmbedding(config, 8 * 128, 0, 0)
    words.set_dtype(mx.bfloat16)
    nn.quantize(words, 64, bits)
    return mx, words, importlib.import_module("mlx_vlm.models.cache").ArraysCache


@needs_gpu
@pytest.mark.parametrize("shards, bits", [(1, 4), (3, 4), (8, 5), (19, 8)])
def test_ac4_the_gpu_finds_the_same_word_groups(shards, bits):
    mx, words, caches = _words(shards, bits)

    for shape in ((1, 1), (3, 1), (2, 5), (1, 16)):
        cache = [caches(4), caches(4)]
        for _turn in range(3):
            given = mx.random.randint(0, 500, shape)
            given = mx.where(mx.random.uniform(shape=shape) < 0.3, END, given)  # The end of a text stops a group.
            assert mx.array_equal(word_groups.fused(words, given, cache[0]), words(given, cache[1]))
            assert mx.array_equal(cache[0][3], cache[1][3])


@needs_gpu
def test_ac5_other_tables_and_long_texts_are_left_to_the_engine():
    mx, words, _caches = _words(3)

    assert word_groups.fused(words, mx.zeros((1, 17), dtype=mx.int32), None) is None
    words.ngram_embedding.shards[1] = importlib.import_module("mlx.nn").Embedding(8, 128)
    assert word_groups.fused(words, mx.zeros((1, 1), dtype=mx.int32), None) is None
