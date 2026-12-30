"""MLX-280: Qwen4 and Qwen3.8 read long texts faster, with the same numbers."""

import logging
import types
from pathlib import Path

import numpy as np
import pytest

from orchestrator import engine_fused, fused_sparse_attention, word_groups

pytestmark = pytest.mark.ticket("MLX-280")

M5_ULTRA, M4_MAX = "applegpu_g17d", "applegpu_g16s"


# Where the two computations are used, with an engine that is replaced.


@pytest.fixture
def engine(monkeypatch):
    """`answers` says if the program for M5 accepts."""
    fake = types.SimpleNamespace(answers=True)

    def qsa_sparse_attention(
        queries, keys, values, block_indices, query_ends, *, scale, block_size, allow_sparse_decode=False, _plan=None,
    ):
        return "engine", queries, scale, block_size, allow_sparse_decode, _plan

    class ShardedEmbedding:
        def __call__(self, indices):
            return "engine", indices

    fake.kernel = types.SimpleNamespace(qsa_sparse_attention=qsa_sparse_attention)
    fake.language = types.SimpleNamespace(ShardedEmbedding=ShardedEmbedding)
    modules = {
        engine_fused._QWEN4_SPARSE: fake.kernel,
        engine_fused._QWEN4: fake.language,
        engine_fused._SPARSE: types.SimpleNamespace(fused=lambda *given: ("fused", *given) if fake.answers else None),
        engine_fused._WORD_GROUPS: types.SimpleNamespace(gather=lambda _table, indices: ("gathered", indices)),
    }
    monkeypatch.setattr(engine_fused.importlib, "import_module", modules.__getitem__)
    return fake


def _attend(engine):
    return engine.kernel.qsa_sparse_attention("q", "k", "v", "b", "e", scale=0.5, block_size=4, _plan="plan")


def test_ac1_the_attention_and_the_word_groups_are_replaced(engine):
    engine_fused._install_long_texts()

    assert _attend(engine) == ("fused", "q", "k", "v", "b", "e", 0.5, 4)
    assert engine.language.ShardedEmbedding()("i") == ("gathered", "i")


def test_ac1_every_qwen4_model_gets_them_and_no_other(monkeypatch):
    asked = []
    for name in ("_install_experts", "_fuse_hyper_connections", "_install_linear_attention"):
        monkeypatch.setattr(engine_fused, name, lambda *_given: None, raising=False)
    monkeypatch.setattr(engine_fused.importlib, "import_module", lambda _name: types.SimpleNamespace(fused=None))
    monkeypatch.setattr(engine_fused, "_install_long_texts", lambda: asked.append("installed"))

    engine_fused.install_in_mlx_vlm("gemma4")
    assert asked == []
    engine_fused.install_in_mlx_vlm("qwen4_exp")
    engine_fused.install_in_mlx_vlm("qwen4_moe")
    assert asked == ["installed"] * 2


def test_ac3_the_engine_answers_when_the_program_does_not_fit(engine):
    engine_fused._install_long_texts()
    engine.answers = False

    assert _attend(engine) == ("engine", "q", 0.5, 4, False, "plan")


@pytest.mark.parametrize("changed", ["attention", "table", "gone"])
def test_ac3_another_engine_is_left_as_it_is(engine, changed, caplog):
    if changed == "attention":
        engine.kernel.qsa_sparse_attention = lambda queries, more: "new"
    elif changed == "table":
        engine.language.ShardedEmbedding.__call__ = lambda self, indices, more=None: "new"
    else:
        del engine.kernel.qsa_sparse_attention
    kept = engine.kernel.__dict__.get("qsa_sparse_attention"), engine.language.ShardedEmbedding.__call__

    with caplog.at_level(logging.WARNING):
        engine_fused._install_long_texts()

    now = engine.kernel.__dict__.get("qsa_sparse_attention"), engine.language.ShardedEmbedding.__call__
    changed_at = 1 if changed == "table" else 0
    assert now[changed_at] is kept[changed_at]
    assert now[1 - changed_at] is not kept[1 - changed_at], "the other one is still installed"
    assert "ordinary speed" in caplog.text


# When the program for M5 is chosen, with a GPU that is replaced by numpy.


@pytest.fixture
def gpu(monkeypatch):
    fake = types.SimpleNamespace(calls=[], fails=False, chip=M5_ULTRA, system="27.3", metal=True)

    def metal_kernel(**made):
        def run(**call):
            if fake.fails:
                raise RuntimeError("Metal refuses")
            fake.calls.append(made | call)
            return [np.arange(np.prod(call["output_shapes"][0])).reshape(call["output_shapes"][0])]

        return run

    monkeypatch.setattr(fused_sparse_attention, "mx", types.SimpleNamespace(
        array=np.array, where=np.where, sort=np.sort, contiguous=lambda x: x, eval=lambda *_arrays: None,
        int32=np.int32, float32=np.float32, bfloat16=np.float16,
        fast=types.SimpleNamespace(metal_kernel=metal_kernel),
        metal=types.SimpleNamespace(is_available=lambda: fake.metal),
        device_info=lambda: {"architecture": fake.chip},
    ))
    monkeypatch.setattr(fused_sparse_attention.platform, "mac_ver", lambda: (fake.system, ("", "", ""), "arm64"))
    monkeypatch.setattr(fused_sparse_attention, "_state", {"broken": False})
    monkeypatch.setattr(fused_sparse_attention, "_proven", set())
    known = fused_sparse_attention.has_tensor_units, fused_sparse_attention._program
    for one in known:
        one.cache_clear()
    yield fake
    for one in known:
        one.cache_clear()


def _question(batch=1, heads=16, groups=2, tokens=40, before=60, size=256, dtype=np.float16):
    length = before + tokens
    blocks = np.tile(np.array([7, -1, 3, 0]), (batch, tokens, 1))
    return [
        np.zeros((batch, heads, tokens, size), dtype), np.zeros((batch, groups, length, size), dtype),
        np.zeros((batch, groups, length, size), dtype), blocks,
        np.tile(np.arange(before, length) + 1, (batch, 1)), 0.0625, 4,
    ]


def test_ac1_the_program_receives_the_blocks_in_the_order_of_the_text(gpu):
    y = fused_sparse_attention.fused(*_question())

    call, = gpu.calls
    _q, _k, _v, blocks, ends, scale = call["inputs"]
    assert blocks[0, 0].tolist() == [0, 3, 7, 2**30], "a place without a block comes last"
    assert ends.tolist() == [*range(61, 101)] and scale.tolist() == [0.0625]
    assert call["grid"] == (40 * 64, 2, 1) and call["template"] == [("GQA", 8), ("TOPK", 4)]
    assert y.shape == (1, 16, 40, 256) and y[0, 1, 0, 0] == 256, "heads first, as mlx-vlm wants them"


@pytest.mark.parametrize("changes", [
    {"batch": 2}, {"tokens": 31}, {"size": 128}, {"dtype": np.float32}, {"heads": 34}, {"heads": 14}, {"heads": 17},
], ids=str)
def test_ac3_what_the_program_does_not_know_stays_with_the_engine(gpu, changes):
    assert fused_sparse_attention.fused(*_question(**changes)) is None
    assert gpu.calls == []


def test_ac3_another_size_of_block_stays_with_the_engine(gpu):
    assert fused_sparse_attention.fused(*_question()[:-1], 8) is None


@pytest.mark.parametrize("chip, system, expected", [
    (M5_ULTRA, "27.3", True), (M5_ULTRA, "26.2", True), (M5_ULTRA, "26.1", False), (M4_MAX, "27.3", False),
    ("applegpu_g17p", "27.3", False), ("applegpu_g18p", "27.3", True), ("", "27.3", False), (M5_ULTRA, "", False),
])
def test_ac3_an_older_mac_keeps_the_engine(gpu, chip, system, expected):
    gpu.chip, gpu.system = chip, system

    assert fused_sparse_attention.has_tensor_units() is expected
    assert (fused_sparse_attention.fused(*_question()) is not None) is expected


def test_ac3_without_a_gpu_the_engine_answers(gpu):
    gpu.metal = False

    assert fused_sparse_attention.fused(*_question()) is None


def test_ac3_when_metal_refuses_the_model_still_answers(gpu, caplog):
    gpu.fails = True

    with caplog.at_level(logging.WARNING):
        assert fused_sparse_attention.fused(*_question()) is None
    gpu.fails = False
    assert fused_sparse_attention.fused(*_question()) is None, "it is not tried again"
    assert "ordinary speed" in caplog.text


def test_the_origin_of_the_program_is_in_the_repository():
    folder = Path(engine_fused.__file__).parent / "vendor" / "gpu_programs"
    source = (folder / "sparse_attention.py").read_text()

    assert "NOTICE" in source and "Changed for Nadir-MLX" in source
    assert "sparse_attention.py" in (folder / "NOTICE").read_text()


# The groups of words, with numpy in place of the GPU.


@pytest.fixture
def table(monkeypatch):
    monkeypatch.setattr(word_groups, "mx", types.SimpleNamespace(array=np.asarray, concatenate=np.concatenate))
    lines = np.arange(20 * 3).reshape(20, 3)
    starts = (0, 8, 14, 20)
    shards = [lambda some, first=first, last=last: lines[first:last][some] for first, last in zip(starts, starts[1:], strict=False)]
    return types.SimpleNamespace(shards=shards, shard_offsets=starts, dims=3, lines=lines)


@pytest.mark.parametrize("indices", [
    [[[19, 0, 7], [8, 13, 14]]], [[[5]]], [[[8, 8, 8]]], [[[14, 3, 14, 3]]],
], ids=["every part, and their limits", "one", "one part", "twice the same"])
def test_ac2_each_line_comes_back_in_its_place(table, indices):
    indices = np.array(indices)

    assert np.array_equal(word_groups.gather(table, indices), table.lines[indices])


def test_ac2_nothing_asked_gives_nothing(table):
    assert word_groups.gather(table, np.zeros((1, 0, 4), dtype=np.int64)).shape == (1, 0, 4, 3)


@pytest.mark.parametrize("wrong", [-1, 20])
def test_ac2_a_line_outside_the_table_is_refused_as_before(table, wrong):
    with pytest.raises(IndexError, match="outside the sharded vocabulary"):
        word_groups.gather(table, np.array([[[3, wrong]]]))


def _parts(count, lines=2):
    table = np.arange(count * lines * 3).reshape(-1, 3)
    parts = [Part({name: table[at : at + lines] + more for more, name in enumerate(("weight", "scales", "biases"))}) for at in range(0, len(table), lines)]
    return types.SimpleNamespace(shards=parts, shard_offsets=tuple(range(0, len(table) + 1, lines))), table


class Part(dict):
    parameters = dict.items


@pytest.mark.ticket("MLX-281")
@pytest.mark.parametrize(("count", "left"), [(8, 8), (9, 5), (16, 8), (128, 8), (130, 8)])
def test_a_table_in_many_parts_is_joined_and_keeps_its_lines(monkeypatch, count, left):
    done = []
    monkeypatch.setattr(word_groups, "mx", types.SimpleNamespace(
        concatenate=np.concatenate, eval=lambda _part: done.append("copied"), clear_cache=lambda: done.append("freed")))
    table, lines = _parts(count)
    word_groups._join(table)

    assert len(table.shards) == left and len(table.shard_offsets) == left + 1
    assert all(np.array_equal(part["weight"], lines[first:last]) and np.array_equal(part["biases"], lines[first:last] + 2)
               for part, first, last in zip(table.shards, table.shard_offsets, table.shard_offsets[1:], strict=False))
    # One part after the other: two full tables never are in memory.
    assert done == ([] if count == left else ["copied", "freed"] * left)


# The real program, against a computation in 32 bits. It needs a Mac with M5.


@pytest.fixture
def real():
    mx = pytest.importorskip("mlx.core")
    if not isinstance(mx, types.ModuleType) or not hasattr(mx, "__file__") or fused_sparse_attention.has_tensor_units() is not True:
        pytest.skip("needs the tensor units of M5")
    return mx


@pytest.mark.parametrize("heads, groups", [(16, 2), (24, 2), (8, 1), (64, 4)], ids=["Qwen4-35B", "Qwen3.8", "one group", "four groups"])
@pytest.mark.parametrize("before", [0, 3001], ids=["start of the text", "later"])
def test_ac2_the_numbers_are_as_exact_as_those_of_the_engine(real, heads, groups, before):
    mx = real
    engine = pytest.importorskip("mlx_vlm.models.qwen4_exp.qsa_kernel")
    mx.random.seed(280)
    tokens, chosen = 70, 512
    length = before + tokens
    q = mx.random.normal((1, heads, tokens, 256)).astype(mx.bfloat16)
    k, v = (mx.random.normal((1, groups, length, 256)).astype(mx.bfloat16) for _ in range(2))
    ends = before + mx.arange(tokens)[None] + 1
    complete = ends[0] // 4
    luck = mx.where(mx.arange(max(length // 4, chosen))[None] < complete[:, None], mx.random.uniform(shape=(tokens, max(length // 4, chosen))), -1)
    blocks = mx.argsort(-luck, axis=-1)[:, :chosen].astype(mx.int32)
    blocks = mx.where(blocks < complete[:, None], blocks, -1)[None]

    done = fused_sparse_attention.fused(q, k, v, blocks, ends, 1 / 16, 4)
    ordinary = engine.qsa_sparse_attention(q, k, v, blocks, ends, scale=1 / 16, block_size=4)

    place = mx.arange(length)
    seen = (place[None, :, None] // 4 == blocks[0][:, None, :]).any(-1) | (place[None] >= (complete * 4)[:, None])
    seen = seen & (place[None] < ends[0][:, None])
    k32, v32 = (mx.repeat(one.astype(mx.float32), heads // groups, axis=1) for one in (k, v))
    scores = mx.where(seen, q.astype(mx.float32) @ k32.swapaxes(-1, -2) / 16, -mx.inf)
    exact = mx.softmax(scores, axis=-1, precise=True) @ v32

    def error(y):
        return mx.abs(y.astype(mx.float32) - exact).max().item()

    assert done is not None and done.shape == ordinary.shape
    assert error(done) <= 1.05 * error(ordinary) + 1e-6
