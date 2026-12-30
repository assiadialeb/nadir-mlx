"""MLX-287: the choice of the experts, the layers of Qwen4 and its word groups are computed in few GPU programs."""

import importlib
import logging
import os
import sys
import types

import pytest

from orchestrator import engine_fused, fused_connections, fused_expert_blocks, fused_qwen4_layers, word_groups
from orchestrator.tests import numpy_engine as plain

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


# How the programs are chosen and launched, without a GPU.


def _plain_block(shared=True, scores=plain.Linear, **changes):
    experts = plain.Layer({
        "gate_proj": plain.QuantizedLinear(256, 128, 16), "up_proj": plain.QuantizedLinear(256, 128, 16),
        "down_proj": plain.QuantizedLinear(128, 256, 16),
    })
    block = {"gate": scores(256, 16), "switch_mlp": experts, "top_k": 3, "norm_topk_prob": True}
    if shared:
        block["shared_expert"] = plain.Layer({
            "gate_proj": plain.QuantizedLinear(256, 128), "up_proj": plain.QuantizedLinear(256, 128),
            "down_proj": plain.QuantizedLinear(128, 256),
        })
        block["shared_expert_gate"] = plain.QuantizedLinear(256, 1, scales=plain.np.zeros((1, 8), dtype=plain.np.float16))
    return plain.Layer(block | changes)


@pytest.fixture
def without_gpu(monkeypatch):
    def layout(experts):
        """What ``fused_experts`` reads from the weights: its own tests are in mlx283."""
        first, last = experts.gate_proj, experts.down_proj
        return types.SimpleNamespace(
            dtype=first.scales.dtype, hidden=256, inner=128, most_experts=48, activation=None,
            gate_and_up_weights=("w", "s", "b") * 2, down_weights=(last.weight, last.scales, last.biases),
        )

    monkeypatch.setattr(fused_expert_blocks.fused_experts, "layout_of", layout)
    return plain.install(monkeypatch, fused_expert_blocks, word_groups, fused_qwen4_layers)


def _numbers(*shape):
    return plain.np.zeros(shape, dtype=plain.np.float16)


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("scores, programs", [(plain.Linear, 3), (plain.QuantizedLinear, 2)])
def test_ac1_a_block_takes_three_programs_at_most(without_gpu, shared, scores, programs):
    block, x = _plain_block(shared, scores), _numbers(1, 2, 256)

    for _ in range(2):
        without_gpu.launched.clear()
        assert fused_expert_blocks.fused(block, x).shape == x.shape
        assert len(without_gpu.launched) == programs


def test_ac1_the_scores_can_be_computed_in_the_way_of_the_engine(without_gpu):
    asked = []

    def linear(layer, x):
        asked.append(layer)
        return layer(x)

    block = _plain_block(scores=plain.QuantizedLinear)
    assert fused_expert_blocks.fused(block, _numbers(1, 1, 256), linear=linear) is not None
    assert asked == [block.gate]


@pytest.mark.parametrize("changes", [
    {"training": True}, {"sharding_group": "two Macs"}, {"expert_bias": "bias"}, {"top_k": 17},
    {"shared_expert_gate": plain.Linear(256, 1)},
])
def test_ac5_another_block_is_left_to_the_engine(without_gpu, changes):
    block = _plain_block(**changes)
    block.training = changes.get("training", False)

    assert fused_expert_blocks.fused(block, _numbers(1, 1, 256)) is None and without_gpu.launched == []


def test_ac5_other_numbers_are_left_to_the_engine(without_gpu):
    block = _plain_block()

    for x in (_numbers(1, 1, 256).astype("float32"), _numbers(1, 1, 128)):
        assert fused_expert_blocks.fused(block, x) is None


def test_ac5_a_refused_block_is_said_once(without_gpu, caplog):
    without_gpu.refuses = True

    with caplog.at_level(logging.WARNING):
        assert [fused_expert_blocks.fused(_plain_block(), _numbers(1, 1, 256)) for _ in range(2)] == [None, None]
    assert caplog.text.count("ordinary speed") == 1


@pytest.mark.parametrize("connected", [True, False])
def test_ac3_the_answer_of_a_block_waits_for_the_next_connection(without_gpu, monkeypatch, connected):
    steps = []

    def connection(name, streams, *waiting):
        steps.append((name, *waiting))
        return ("mixed", streams, "share") if connected else None

    class Forward:
        def __getattr__(self, name):
            def step(*given):
                steps.append(name)
                return ("mixed", given[1], "share") if name == "_hyper_connection" else given[1] if name == "_inject" else 0
            return step

    def layer(**parts):
        return plain.Layer({"attn_hyper_connection": "before", "mlp_hyper_connection": "after", "mlp": "experts"} | parts)

    monkeypatch.setattr(fused_connections, "fused", connection)
    linear, usual = layer(is_linear=True, linear_attn="linear"), layer(is_linear=False, self_attn="usual", ple="words")
    model = types.SimpleNamespace(
        embed_tokens=lambda words: _numbers(*words.shape, 8), args=types.SimpleNamespace(hc_count=4), layers=[linear, usual],
        fa_idx=1, ssm_idx=0,
    )
    language = types.SimpleNamespace(_create_qwen3_5_attention_mask=lambda *_: None, _create_qwen3_5_ssm_mask=lambda *_: None)

    streams = fused_qwen4_layers.model(Forward(), language, model, _numbers(1, 1), None, None, None)

    assert streams.shape == (1, 1, 32)
    assert [step for step in steps if step[0] == "after"] == [("after", 0, "share")] * 2
    # Two additions of their own, before the word groups and at the end: the others are in the programs.
    assert steps.count("_inject") == (2 if connected else 4)
    assert fused_qwen4_layers.model(Forward(), language, model, _numbers(1, 17), None, None, None) is None


def _plain_words(parts=9):
    table = types.SimpleNamespace(
        shards=[plain.QuantizedEmbedding(64, 10) for _ in range(parts)], shard_offsets=[10 * n for n in range(parts + 1)], dims=64,
    )
    return types.SimpleNamespace(
        ngram_embedding=table, context_len=2, eos_token_id=7, ngram_heads=8, heads_per_ngram=4, layer_multipliers="multipliers",
        ngram_heads_vocab_sizes="sizes", ngram_heads_offsets="starts",
    )


def test_ac4_a_large_table_is_read_in_several_programs(without_gpu):
    kept = {}

    class Cache(dict):
        def update_window(self, index, history, width):
            kept[index] = history.shape, width

    assert word_groups.fused(_plain_words(), _numbers(1, 3), Cache({3: None})).shape == (1, 3, 8 * 64)
    assert without_gpu.launched == ["nadir_word_groups", "nadir_word_lines_8", "nadir_word_lines_1"]
    assert kept == {3: ((1, 5), 2)}
    assert word_groups.fused(_plain_words(), _numbers(1, 1), None) is not None


def test_ac5_a_long_text_and_another_table_are_left_to_the_engine(without_gpu):
    words = _plain_words()

    assert word_groups.fused(words, _numbers(1, 17), None) is None
    words.ngram_embedding.shards[1] = plain.Linear(64, 10)
    assert word_groups.fused(words, _numbers(1, 1), None) is None
    words.ngram_embedding = types.SimpleNamespace()
    assert word_groups.fused(words, _numbers(1, 1), None) is None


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
@pytest.mark.ticket("MLX-291")
@pytest.mark.ac("MLX-291:AC2")
@pytest.mark.parametrize("module", ["mlx_lm.models.gpt_oss", "mlx_vlm.models.gpt_oss.language"])
def test_mlx291_ac2_a_block_of_gpt_oss_in_mxfp4_gives_the_numbers_of_the_engine(ready, module):
    mx, nn = importlib.import_module("mlx.core"), importlib.import_module("mlx.nn")
    mx.random.seed(291)
    block = importlib.import_module(module).MLPBlock(types.SimpleNamespace(
        hidden_size=256, intermediate_size=128, num_local_experts=16, num_experts_per_tok=4,
    ))
    block.set_dtype(mx.bfloat16)
    nn.quantize(block, 32, 4, mode="mxfp4", class_predicate=lambda path, layer: "proj" in path and hasattr(layer, "to_quantized"))
    block.eval()
    x = mx.random.normal((2, 3, 256)).astype(mx.bfloat16)

    answer = fused_expert_blocks.fused(block, x, fused_expert_blocks.Family(**engine_fused._GPT_OSS))

    expected = block(x)
    assert answer.shape == expected.shape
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

    assert answer() is not None and answer(dtype=mx.float32) is None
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
