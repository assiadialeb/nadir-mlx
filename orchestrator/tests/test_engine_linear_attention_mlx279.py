"""MLX-279: the linear attention of a layer is computed in one GPU program, for each family that shares it."""

import copy
import importlib
import logging
import types
from functools import partial

import pytest

from orchestrator import engine_fused, fused_linear_attention
from orchestrator.tests import tiny_models

pytestmark = pytest.mark.ticket("MLX-279")

EVERY_FAMILY = [*engine_fused._LINEAR_IN_MLX_LM, *engine_fused._LINEAR_IN_MLX_VLM]
# They share the correction of the state, and prepare it in another way. Take one out when it gets the program.
ORDINARY = {
    "mlx_lm": {"bailing_moe_v3", "olmo_hybrid"},
    "mlx_vlm": {"bailing_hybrid", "omoikane"},
}


# Where the program is used, with engines that are replaced.


@pytest.fixture
def engines(monkeypatch):
    """Each family of the two engines. `answers` says if the program accepts."""
    fake = types.SimpleNamespace(answers=True, asked=[], modules={})

    def program(reader, _net, *_given, **more):
        fake.asked.append((reader, *sorted(more)))
        return "fused" if fake.answers else None

    readers = {reader: partial(program, reader) for _module, _layer, reader, _last in EVERY_FAMILY}
    fake.modules[engine_fused._LINEAR] = types.SimpleNamespace(**readers)
    for module, layer, _reader, last in EVERY_FAMILY:
        fake.modules[module] = types.SimpleNamespace(
            linear=lambda projection, x: f"linear {projection(x)}", **{layer: _engine_layer(last)},
        )

    class Invariant:
        _linears = "its own way"

        def _gated_delta(self, layer, inputs, mask, cache):
            return "engine, checked"

        def _linear(self, projection, x):
            return f"checked {projection(x)}"

        @staticmethod
        def _normalize_gated_delta_qk(layer, q, k):
            raise AssertionError("it is inside the program")

    fake.invariant = Invariant
    fake.modules[engine_fused._VERIFIER] = types.SimpleNamespace(Qwen3_5BatchInvariantForward=Invariant)
    monkeypatch.setattr(engine_fused.importlib, "import_module", fake.modules.__getitem__)
    return fake


def _engine_layer(last):
    class Layer(dict):
        head_k_dim = 128
        out_proj = property(lambda self: self["out_proj"])

        def __init__(self):
            super().__init__({last: lambda x: f"projected {x}"})

        def __call__(self, x, mask=None, cache=None):
            return "engine", x, mask, cache

    return Layer


def _install(verifier=engine_fused._VERIFIER):
    engine_fused._install_linear_attention(engine_fused._LINEAR_IN_MLX_LM)
    engine_fused._install_linear_attention(engine_fused._LINEAR_IN_MLX_VLM, verifier)


@pytest.mark.parametrize("module, layer, reader, _last", EVERY_FAMILY)
def test_ac1_every_family_uses_the_program(engines, module, layer, reader, _last):
    _install()

    answer = getattr(engines.modules[module], layer)()("x", cache="c")

    assert answer == ("linear projected fused" if reader == "fused_glm5" else "projected fused")
    assert engines.asked[0][0] == reader


def test_ac1_fast_generation_uses_the_program_and_keeps_its_own_projections(engines):
    _install()
    layer = engines.modules["mlx_vlm.models.qwen3_5.language"].Qwen3_5GatedDeltaNet()

    assert engines.invariant()._gated_delta(layer, "x", None, "c") == "checked projected fused"


def test_ac3_the_engine_answers_when_the_program_does_not_fit(engines):
    _install()
    engines.answers = False

    for module, layer, _reader, _last in EVERY_FAMILY:
        assert getattr(engines.modules[module], layer)()("x", "m", "c") == ("engine", "x", "m", "c")
    net = engines.modules["mlx_vlm.models.qwen3_5.language"].Qwen3_5GatedDeltaNet()
    assert engines.invariant()._gated_delta(net, "x", None, "c") == "engine, checked"


@pytest.mark.parametrize("changed", ["layer", "checked", "gone"])
def test_ac3_another_engine_is_left_as_it_is(engines, changed, caplog):
    language = engines.modules["mlx_vlm.models.qwen3_5.language"]
    if changed == "layer":
        language.Qwen3_5GatedDeltaNet.__call__ = lambda self, x, more=None: "new"
    elif changed == "checked":
        engines.invariant._gated_delta = lambda self, x: "new"
    else:
        del language.Qwen3_5GatedDeltaNet
    checked = engines.invariant._gated_delta

    with caplog.at_level(logging.WARNING):
        _install()

    assert "mlx_vlm.models.qwen3_5.language answers at its ordinary speed" in caplog.text
    assert engines.invariant._gated_delta is checked
    others = engines.modules["mlx_vlm.models.kimi_k3.language"]
    assert others.KimiK3DeltaAttention()("x") == "projected fused"


# When the program is chosen, with a GPU that is replaced.


class _Numbers:
    def __init__(self, *shape, dtype="bf16"):
        self.shape, self.dtype, self.ndim = shape, dtype, len(shape)

    def reshape(self, *shape):
        return _Numbers(*shape[:2], self.shape[-1] if len(self.shape) == 3 else self.shape[-1] * self.shape[-2])

    def __getitem__(self, _kept):
        return _Numbers(self.shape[0], 3, self.shape[2], dtype=self.dtype)


def _concatenate(arrays, axis):
    shape = list(arrays[0].shape)
    shape[axis] = sum(array.shape[axis] for array in arrays)
    return _Numbers(*shape, dtype=arrays[0].dtype)


def _split(array, parts, axis):
    sizes = [array.shape[-1] // parts] * parts if isinstance(parts, int) else [
        end - start for start, end in zip((0, *parts), (*parts, array.shape[-1]), strict=True)
    ]
    return [_Numbers(*array.shape[:-1], size) for size in sizes]


@pytest.fixture
def gpu(monkeypatch):
    fake = types.SimpleNamespace(launched=[], sources=[], checked=0, refuses=False)

    def program(source, **_given):
        fake.sources.append(source)

        def launch(output_shapes, output_dtypes, grid, threadgroup, inputs, **_more):
            if fake.refuses:
                raise RuntimeError("Metal")
            assert all(whole % part == 0 for whole, part in zip(grid, threadgroup, strict=True))
            fake.launched.append(inputs)
            return [_Numbers(*shape, dtype=kind) for shape, kind in zip(output_shapes, output_dtypes, strict=True)]
        return launch

    def check(*_arrays):
        fake.checked += 1

    fake.mx = types.SimpleNamespace(
        bfloat16="bf16", float16="f16", float32="f32", eval=check, gpu="gpu", default_device=lambda: "gpu",
        concatenate=_concatenate, split=_split, contiguous=lambda array: array,
        metal=types.SimpleNamespace(is_available=lambda: True), fast=types.SimpleNamespace(metal_kernel=program),
    )
    monkeypatch.setattr(fused_linear_attention, "mx", fake.mx)
    monkeypatch.setattr(fused_linear_attention, "_state", {"broken": False})
    monkeypatch.setattr(fused_linear_attention, "_proven", set())
    fused_linear_attention._program.cache_clear()
    yield fake
    fused_linear_attention._program.cache_clear()


HEADS, WIDTH, HIDDEN = 4, 64, 512
CHANNELS = 3 * HEADS * WIDTH


class _Net(dict):
    """A layer with what the readers ask for. Its projections give numbers of the right size."""

    training = False

    def __getattr__(self, name):
        if name in self:
            return self[name]
        if "proj" not in name or name.startswith("_"):
            raise AttributeError(name)
        return partial(_projection, name)


def _projection(name, x):
    width = {
        "in_proj_qkv": CHANNELS, "qkv_proj": CHANNELS, "in_proj_a": HEADS, "in_proj_b": HEADS, "b_proj": HEADS,
        "fbg_a_proj": 2 * WIDTH + HEADS, "f_a_proj": WIDTH, "g_a_proj": WIDTH,
    }.get(name, HEADS * WIDTH)
    return _Numbers(*x.shape[:2], width)


def _qwen(**changes):
    return _Net({
        "conv1d": types.SimpleNamespace(weight=_Numbers(CHANNELS, 4, 1)),
        "norm": types.SimpleNamespace(eps=1e-6, weight="n"),
        "num_k_heads": HEADS, "num_v_heads": HEADS, "head_k_dim": WIDTH, "head_v_dim": WIDTH, "conv_kernel_size": 4,
        "A_log": "A", "dt_bias": "d", "sharding_group": None, "_project_gates": lambda x: (_projection("b_proj", x),) * 2,
    } | changes)


def _kimi(**changes):
    def conv(channels):
        return types.SimpleNamespace(conv=types.SimpleNamespace(weight=_Numbers(channels, 4, 1)))

    part = conv(HEADS * WIDTH)
    return _Net({
        "qkv_conv": conv(CHANNELS), "q_conv": part, "k_conv": part, "v_conv": part, "num_heads": HEADS, "head_dim": WIDTH,
        "conv_kernel": 4, "o_norm": types.SimpleNamespace(eps=1e-6, weight="n"), "lower_bound": -5.0, "A_log": "A",
        "dt_bias": "d", "use_full_rank_gate": False,
    } | changes)


class _ListCache(list):
    """As the one of mlx-lm."""

    lengths = None
    advanced = 0

    def advance(self, tokens):
        self.advanced += tokens


class _RichCache(_ListCache):
    """As the one of mlx-vlm, that can go back."""

    history_capacity = 0

    def update_window(self, index, window, width):
        self[index] = window[:, -width:, :]

    def update_recurrent(self, index, _tokens, update):
        self.states = update(None, None)[1:]
        self[index] = self.states[0]


def _cache(kind=_RichCache, requests=1, parts=1):
    pasts = [_Numbers(requests, 3, CHANNELS // parts) for _ in range(parts)]
    return kind([*pasts, _Numbers(requests, HEADS, WIDTH, WIDTH, dtype="f32")])


READERS = {
    "qwen": (fused_linear_attention.fused_qwen, _qwen, 1),
    "k3": (fused_linear_attention.fused_kimi_k3, _kimi, 1),
    "glm5": (partial(fused_linear_attention.fused_glm5, linear=lambda projection, x: projection(x)), _kimi, 1),
    "kimi": (partial(fused_linear_attention.fused_kimi_linear, is_mean=True), _kimi, 3),
}


@pytest.mark.parametrize("family", READERS)
@pytest.mark.parametrize("kind", [_ListCache, _RichCache])
@pytest.mark.parametrize("requests, tokens", [(1, 1), (8, 1), (4, 3)])
def test_ac1_one_program_answers_and_the_cache_goes_on(gpu, family, kind, requests, tokens):
    fused, make, parts = READERS[family]
    net, cache = make(), _cache(kind, requests, parts)

    answers = [fused(net, _Numbers(requests, tokens, HIDDEN), None, cache) for _ in range(2)]

    assert [answer.shape for answer in answers] == [(requests, tokens, HEADS * WIDTH)] * 2
    assert len(gpu.launched) == 2 and gpu.checked == 1 and cache.advanced == 2 * tokens
    assert [part.shape for part in cache] == [part.shape for part in _cache(kind, requests, parts)]


def test_ac1_the_gate_of_kimi_k3_may_have_one_projection(gpu):
    net = _kimi(use_full_rank_gate=True, g_a_proj=lambda _x: pytest.fail("not this one"))

    assert fused_linear_attention.fused_kimi_k3(net, _Numbers(1, 1, HIDDEN), None, _cache()) is not None


def test_ac1_qwen3_next_puts_its_projections_in_order(gpu):
    split = _Numbers(1, 1, HEADS, WIDTH)
    gate, small = _Numbers(1, 1, HEADS * WIDTH), _Numbers(1, 1, HEADS)
    net = _qwen(in_proj_qkvz=lambda _x: "qkvz", in_proj_ba=lambda _x: "ba")
    net["fix_query_key_value_ordering"] = lambda _qkvz, _ba: (split, split, split, gate, small, small)

    assert fused_linear_attention.fused_qwen(net, _Numbers(1, 1, HIDDEN), None, _cache()) is not None
    assert [given.shape for given in gpu.launched[0][:2]] == [(1, 3, CHANNELS), (1, 1, CHANNELS)]


def test_ac1_the_projections_of_fast_generation_are_used(gpu):
    def linears(projections, x):
        return [projection(x) for projection in projections]

    net = _qwen(_project_gates=lambda _x: pytest.fail("not this one"))

    assert fused_linear_attention.fused_qwen(net, _Numbers(1, 2, HIDDEN), None, _cache(), linears, 1e-4) is not None
    assert "1.000000000e-04f" in gpu.sources[0]


def test_ac4_fast_generation_gets_the_state_after_each_token(gpu):
    cache = _cache()
    cache.history_capacity = 3

    fused_linear_attention.fused_qwen(_qwen(), _Numbers(1, 3, HIDDEN), None, cache)

    assert [state.shape for state in cache.states] == [(1, HEADS, WIDTH, WIDTH), (1, 2, HEADS, WIDTH, WIDTH)]


def test_ac1_what_else_the_cache_holds_stays_there(gpu):
    """Some layers of Qwen3.8 keep the memory of their word groups after the state."""
    cache = _cache()
    cache.extend(["words", None])

    assert fused_linear_attention.fused_qwen(_qwen(), _Numbers(1, 1, HIDDEN), None, cache) is not None
    assert cache[2:] == ["words", None] and cache[1].shape == (1, HEADS, WIDTH, WIDTH)


def test_ac3_kimi_linear_does_not_go_back(gpu):
    cache = _cache(parts=3)
    cache.history_capacity = 3

    assert READERS["kimi"][0](_kimi(), _Numbers(1, 3, HIDDEN), None, cache) is None


@pytest.mark.parametrize(
    "case",
    [
        "mask", "no cache", "empty cache", "lengths", "between", "many", "training", "sharded", "dtype", "flat",
        "other requests", "odd width", "no metal",
    ],
)
def test_ac3_what_does_not_fit_is_left_to_the_engine(gpu, case):
    shape = {"between": (9, 4, HIDDEN), "many": (33, 1, HIDDEN), "flat": (1, HIDDEN)}.get(case, (1, 1, HIDDEN))
    x = _Numbers(*shape, dtype="f32" if case == "dtype" else "bf16")
    net = _qwen(**({"sharding_group": "g"} if case == "sharded" else {"head_k_dim": 48} if case == "odd width" else {}))
    net.training = case == "training"
    cache = _cache(requests={"many": 33, "between": 9, "other requests": 2}.get(case, 1))
    if case == "empty cache":
        cache[0] = None
    elif case == "lengths":
        cache.lengths = "l"
    elif case == "no metal":
        gpu.mx.metal.is_available = lambda: False

    mask, given = "m" if case == "mask" else None, None if case == "no cache" else cache
    answer = fused_linear_attention.fused_qwen(net, x, mask, given)

    assert answer is None and not gpu.launched and not cache.advanced


def test_ac3_a_program_that_fails_leaves_the_cache_and_is_not_tried_again(gpu, caplog):
    gpu.refuses = True
    cache = _cache()
    before = list(cache)

    with caplog.at_level(logging.WARNING):
        assert fused_linear_attention.fused_qwen(_qwen(), _Numbers(1, 1, HIDDEN), None, cache) is None
    gpu.refuses = False

    assert "ordinary speed" in caplog.text and list(cache) == before and not cache.advanced
    assert fused_linear_attention.fused_qwen(_qwen(), _Numbers(1, 1, HIDDEN), None, cache) is None and not gpu.launched


# The numbers, on the GPU of a Mac.


@pytest.fixture
def mx():
    core = pytest.importorskip("mlx.core")
    if getattr(core, "__file__", None) is None or not core.metal.is_available():
        pytest.skip("needs the GPU of a Mac")
    return core


@pytest.mark.parametrize("library", ["mlx_lm", "mlx_vlm"])
def test_ac1_the_families_left_to_their_engine_are_known(mx, library):
    served = {module.split(".")[2] for module, *_ in EVERY_FAMILY if module.startswith(library + ".")}
    found = {
        family for family, code in tiny_models._codes(library).items()
        if " gated_delta_update(" in code and family != "gated_delta"
    }

    # qwen4_exp takes the layer of qwen3_5.
    assert found - {"qwen4_exp"} == served | ORDINARY[library]


NETS = [(module, layer, reader) for module, layer, reader, _last in EVERY_FAMILY]
NETS.append(("mlx_vlm.models.qwen4_exp.language", "Qwen4ExpGatedDeltaNet", "fused_qwen"))


def _tiny_layer(module, layer):
    language, library, family = importlib.import_module(module), module.split(".")[0], module.split(".")[2]
    kind = getattr(language, layer)
    if (library, family) == ("mlx_lm", "qwen3_5"):  # Its text model has settings of its own.
        return tiny_models._ready(kind(tiny_models._settings(language.TextModelArgs, "qwen3_5_moe")))
    model = tiny_models.tiny_model(library, "qwen3_5_moe" if family == "qwen3_5" else family)
    return next(one for _, one in model.named_modules() if type(one) is kind)


@pytest.mark.parametrize("module, layer, reader", NETS)
@pytest.mark.parametrize("requests, tokens", [(1, 1), (2, 3)])
def test_ac2_the_numbers_are_at_least_as_exact_as_those_of_the_engine(mx, module, layer, reader, requests, tokens):
    """Both are compared to the same computation of the engine in 32 bits."""
    from mlx.utils import tree_map

    language, library = importlib.import_module(module), module.split(".")[0]
    mx.random.seed(279)
    net = _tiny_layer(module, layer)
    more = {
        "fused_glm5": {"linear": getattr(language, "linear", None)}, "fused_kimi_linear": {"is_mean": library == "mlx_vlm"},
    }
    fused = partial(getattr(fused_linear_attention, reader), **more.get(reader, {}))
    last = net["out_proj" if "out_proj" in net else "o_proj"]
    exact = copy.deepcopy(net)
    exact.update(tree_map(lambda part: part.astype(mx.float32) if part.dtype == mx.bfloat16 else part, net.parameters()))
    caches = importlib.import_module(f"{library}.models.cache").ArraysCache

    def cache_of(parts):
        cache = caches(len(parts))
        cache.cache = list(parts)
        return cache

    engine_errors, program_errors = [], []
    for _ in range(6):
        start = caches(4 if reader == "fused_kimi_linear" else 2)
        x = mx.random.normal((requests, 9 + tokens, last.weight.shape[0])).astype(mx.bfloat16)
        net(x[:, :9], cache=start)
        of_engine, of_program = cache_of(start.cache), cache_of(start.cache)
        of_exact = cache_of([part.astype(mx.float32) for part in start.cache])
        right = exact(x[:, 9:].astype(mx.float32), cache=of_exact)
        by_engine, by_program = net(x[:, 9:], cache=of_engine), last(fused(net, x[:, 9:], None, of_program))
        for errors, answer, cache in ((engine_errors, by_engine, of_engine), (program_errors, by_program, of_program)):
            errors.append([_error(mx, answer, right), _error(mx, cache.cache[-1], of_exact.cache[-1])])
            assert _error(mx, cache[0], of_exact[0]) < 0.01

    for engine_error, program_error in zip(zip(*engine_errors), zip(*program_errors), strict=True):
        assert sum(program_error) <= sum(engine_error)
        assert max(program_error) < 0.05


def _error(mx, answer, right):
    return (mx.linalg.norm(answer.astype(mx.float32) - right) / mx.linalg.norm(right)).item()


def test_ac4_tokens_get_the_same_numbers_alone_or_together(mx):
    """Fast generation checks several tokens at once, and may go back to the state after one of them."""
    net = _tiny_layer("mlx_vlm.models.qwen4_exp.language", "Qwen4ExpGatedDeltaNet")
    caches = importlib.import_module("mlx_vlm.models.cache").ArraysCache
    start = caches(2)
    x = mx.random.normal((2, 12, net.hidden_size)).astype(mx.bfloat16)
    net(x[:, :9], cache=start)

    def ask(rows, tokens, speculates=False):
        cache = caches(2)
        cache.cache = [part[rows] for part in start.cache]
        if speculates:
            cache.start_speculation(3)
        answers = [fused_linear_attention.fused_qwen(net, x[rows, one], None, cache) for one in tokens]
        return mx.concatenate(answers, axis=1), cache

    one_by_one = [slice(9, 10), slice(10, 11), slice(11, 12)]
    together, cache = ask(slice(0, 2), [slice(9, 12)], speculates=True)
    alone, last = ask(slice(0, 2), one_by_one)
    first_row, _ = ask(slice(0, 1), one_by_one)
    _, after_two = ask(slice(0, 2), one_by_one[:2])

    # The projections before the program round a little when several tokens share them.
    assert _error(mx, together, alone.astype(mx.float32)) < 0.01
    assert _error(mx, first_row, alone[:1].astype(mx.float32)) < 0.01
    cache.commit_speculation([2, 3])  # The first request refuses its last token.
    for part in (0, 1):
        assert _error(mx, cache[part][:1], after_two[part][:1].astype(mx.float32)) < 0.01
        assert _error(mx, cache[part][1:], last[part][1:].astype(mx.float32)) < 0.01
