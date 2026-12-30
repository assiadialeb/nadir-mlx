"""MLX-283: the experts of a layer are computed in two GPU programs, for every family that has some."""

import importlib
import logging
import sys
import types
from pathlib import Path

import pytest

from orchestrator import engine_fused, fused_experts, mlx_launcher

pytestmark = pytest.mark.ticket("MLX-283")

LM, VLM = "mlx_lm.models.switch_layers", "mlx_vlm.models.switch_layers"


# Where the programs are used, with engines that are replaced.


@pytest.fixture
def engines(monkeypatch):
    """The blocks of mlx-lm and mlx-vlm. `answers` says if the programs accept."""
    fake = types.SimpleNamespace(answers=True)

    class Plain:
        def __call__(self, x, indices):
            return "mlx-lm"

    class Rich:
        def __call__(self, x, indices, weights=None, shared=None, residual=None):
            return "mlx-vlm", weights, shared, residual

        @staticmethod
        def _combine(routed, weights, shared, residual=None):
            return routed, weights, shared, residual

    class Invariant:
        def _switch_glu(self, switch_mlp, x, indices):
            return "mlx-vlm, checked"

    fake.plain, fake.rich, fake.invariant = Plain, Rich, Invariant
    fake.modules = {
        LM: types.SimpleNamespace(SwitchGLU=Plain), VLM: types.SimpleNamespace(SwitchGLU=Rich),
        engine_fused._VERIFIER: types.SimpleNamespace(Qwen3_5BatchInvariantForward=Invariant),
        engine_fused._EXPERTS: types.SimpleNamespace(fused=lambda _block, _x, _indices: "fused" if fake.answers else None),
        engine_fused._QWEN4: types.SimpleNamespace(), engine_fused._CONNECTIONS: types.SimpleNamespace(fused=None),
    }
    monkeypatch.setattr(engine_fused, "_fuse_hyper_connections", lambda *_given: None)  # test_engine_fused.py
    monkeypatch.setattr(engine_fused, "_install_linear_attention", lambda *_given: None)  # its test: mlx279
    monkeypatch.setattr(engine_fused, "_install_long_texts", lambda: None)  # test_engine_long_texts_mlx280.py
    for name in ("_install_expert_blocks", "_install_qwen4_layers"):
        monkeypatch.setattr(engine_fused, name, lambda *_given: None)  # test_engine_blocks_mlx287.py
    monkeypatch.setattr(engine_fused.importlib, "import_module", fake.modules.__getitem__)
    return fake


@pytest.mark.parametrize("model_type", ["glm4_moe", "qwen4_moe", "deepseek_v4", None])
def test_ac1_every_family_of_mlx_vlm_uses_them_with_and_without_fast_generation(engines, model_type):
    engine_fused.install_in_mlx_vlm(model_type)

    assert engines.rich()("x", "i") == "fused"
    assert engines.invariant()._switch_glu("block", "x", "i") == "fused"


def test_ac1_the_sum_of_the_experts_stays_the_one_of_mlx_vlm(engines):
    engine_fused.install_in_mlx_vlm(None)

    assert engines.rich()("x", "i", "w", "s", residual="r") == ("fused", "w", "s", "r")


def test_ac1_every_family_of_mlx_lm_uses_them(engines):
    engine_fused.install_in_mlx_lm()

    assert engines.plain()("x", "i") == "fused"


def test_ac1_the_text_server_installs_them(monkeypatch):
    class Installed(Exception):
        pass

    def install():
        raise Installed

    for name in ("refuse_model_code", "answer_before_background_work", "install_auto_fix_mistral_regex"):
        monkeypatch.setattr(mlx_launcher, name, lambda *_argv: None)
    monkeypatch.setattr("orchestrator.json_format.install_in_mlx_lm", lambda _server: None)
    monkeypatch.setattr(mlx_launcher.engine_fused, "install_in_mlx_lm", install)
    monkeypatch.setattr(sys, "argv", ["server"])

    with pytest.raises(Installed):
        mlx_launcher.main()


def test_ac3_the_ordinary_computation_stays_when_the_programs_do_not_fit(engines):
    engine_fused.install_in_mlx_vlm(None)
    engine_fused.install_in_mlx_lm()
    engines.answers = False

    assert engines.plain()("x", "i") == "mlx-lm"
    assert engines.rich()("x", "i", "w", residual="r") == ("mlx-vlm", "w", None, "r")
    assert engines.invariant()._switch_glu("block", "x", "i") == "mlx-vlm, checked"


@pytest.mark.parametrize("changed", ["block", "checked", "gone"])
def test_ac3_another_mlx_vlm_is_left_as_it_is(engines, changed, caplog):
    if changed == "block":
        engines.rich.__call__ = lambda self, x, indices, more=None: "new"
    elif changed == "checked":
        engines.invariant._switch_glu = lambda self, x: "new"
    else:
        del engines.modules[VLM].SwitchGLU
    block = engines.rich.__call__

    with caplog.at_level(logging.WARNING):
        engine_fused.install_in_mlx_vlm(None)

    assert engines.rich.__call__ is block and "ordinary speed" in caplog.text


def test_ac5_the_license_and_the_origin_are_in_the_repository():
    folder = Path(engine_fused.__file__).parent / "vendor" / "gpu_programs"

    assert "experts.py" in (folder / "NOTICE").read_text()
    assert "Changed for Nadir-MLX" in (folder / "experts.py").read_text()


# When the programs are chosen, with a GPU that is replaced.


class QuantizedSwitchLinear(dict):
    __getattr__ = dict.__getitem__

    def __init__(self, inputs, outputs, **changes):
        numbers = types.SimpleNamespace(dtype="bf16")
        weight = types.SimpleNamespace(shape=(8, outputs, inputs // 8))
        super().__init__(
            {"mode": "affine", "bits": 4, "group_size": 64, "weight": weight, "scales": numbers, "biases": numbers,
             "input_dims": inputs, "output_dims": outputs} | changes
        )


class SwiGLU:
    def __call__(self, up, gate):
        raise AssertionError("it is inside the program")


class SwitchGLU(dict):
    training = False
    activation = property(lambda self: self["activation"])

    def __init__(self, **changes):
        super().__init__({
            "gate_proj": QuantizedSwitchLinear(512, 128), "up_proj": QuantizedSwitchLinear(512, 128),
            "down_proj": QuantizedSwitchLinear(128, 512), "activation": SwiGLU(),
        } | changes)


class _Numbers:
    def __init__(self, *shape, dtype="bf16"):
        self.shape, self.dtype = shape, dtype
        self.size = 1
        for length in shape:
            self.size *= length

    def reshape(self, *shape):
        return _Numbers(*[self.size if length == -1 else length for length in shape], dtype=self.dtype)

    def astype(self, dtype):
        return _Numbers(*self.shape, dtype=dtype)


@pytest.fixture
def gpu(monkeypatch):
    fake = types.SimpleNamespace(launched=[], checked=0, refuses=False)

    def program(name, **_source):
        def launch(output_shapes, grid, threadgroup, **_given):
            if fake.refuses:
                raise RuntimeError("Metal")
            assert all(whole % part == 0 for whole, part in zip(grid, threadgroup, strict=True))
            fake.launched.append(name)
            return [_Numbers(*shape) for shape in output_shapes]
        return launch

    def check(*_arrays):
        fake.checked += 1

    fake.mx = types.SimpleNamespace(
        bfloat16="bf16", float16="f16", uint32="u32", eval=check,
        metal=types.SimpleNamespace(is_available=lambda: True), fast=types.SimpleNamespace(metal_kernel=program),
    )
    monkeypatch.setattr(fused_experts, "mx", fake.mx)
    monkeypatch.setattr(fused_experts, "_first", lambda _layer: ("w", "s", "b"))
    monkeypatch.setattr(fused_experts, "_state", {"broken": False})
    monkeypatch.setattr(fused_experts, "_proven", set())
    fused_experts._program.cache_clear()
    yield fake
    fused_experts._program.cache_clear()


def _ask(block, *shape, routes=4, dtype="bf16"):
    return fused_experts.fused(block, _Numbers(*shape, dtype=dtype), _Numbers(*shape[:-1], routes))


@pytest.mark.parametrize("shape", [(1, 1, 512), (1, 4, 512), (8, 1, 512), (3, 512)])
def test_ac1_a_few_tokens_take_two_programs(gpu, shape):
    block = SwitchGLU()

    answers = [_ask(block, *shape) for _ in range(2)]

    assert [answer.shape for answer in answers] == [(*shape[:-1], 4, 512)] * 2
    assert gpu.launched == ["nadir_gate_and_up_4_64_1", "nadir_down_4_64_0"] * 2 and gpu.checked == 1


def test_ac3_other_tokens_are_left_to_the_engine(gpu):
    block = SwitchGLU()

    assert _ask(block, 1, 9, 512) is None and _ask(block, 1, 0, 512) is None
    assert _ask(block, 1, 1, 256) is None and _ask(block, 1, 1, 512, dtype="f32") is None
    assert fused_experts.fused(block, _Numbers(1, 2, 512), _Numbers(1, 1, 4)) is None
    block.training = True
    assert _ask(block, 1, 1, 512) is None and not gpu.launched


@pytest.mark.parametrize(
    "change",
    [
        {"activation": object()}, {"up_proj": None}, {"up_proj": dict(weight="w")},
        {"up_proj": QuantizedSwitchLinear(512, 128, bits=8)}, {"down_proj": QuantizedSwitchLinear(256, 512)},
        {"down_proj": QuantizedSwitchLinear(128, 512, mode="nvfp4")}, {"down_proj": QuantizedSwitchLinear(128, 512, bits=2)},
        {"down_proj": QuantizedSwitchLinear(128, 512, bias="b")}, {"down_proj": QuantizedSwitchLinear(128, 512, global_scale="s")},
        {"down_proj": QuantizedSwitchLinear(128, 512, group_size=16)},
    ],
)
def test_ac3_other_blocks_are_left_to_the_engine(gpu, change):
    assert _ask(SwitchGLU(**change), 1, 1, 512) is None and not gpu.launched


def test_ac3_a_derived_block_and_a_mac_without_metal_are_left_to_the_engine(gpu, monkeypatch):
    elsewhere = type("Derived", (SwitchGLU,), {"__module__": "logging"})
    assert _ask(elsewhere(), 1, 1, 512) is None

    gpu.mx.metal.is_available = lambda: False
    assert _ask(SwitchGLU(), 1, 1, 512) is None


def test_ac3_weights_that_are_replaced_are_looked_at_again(gpu):
    block = SwitchGLU()
    assert _ask(block, 1, 1, 512) is not None

    block["up_proj"] = QuantizedSwitchLinear(512, 128, bits=8)

    assert _ask(block, 1, 1, 512) is None


def test_ac3_a_program_that_fails_is_not_tried_again(gpu, caplog):
    gpu.refuses = True
    with caplog.at_level(logging.WARNING):
        assert _ask(SwitchGLU(), 1, 1, 512) is None
    gpu.refuses = False

    assert "ordinary speed" in caplog.text and _ask(SwitchGLU(), 1, 1, 512) is None and not gpu.launched


def _limited(up, gate):
    return _Numbers(*up.shape)


@pytest.mark.ticket("MLX-286")
def test_mlx286_ac1_a_family_computes_its_own_activation_between_the_programs(gpu):
    given = []
    block = SwitchGLU(activation=lambda up, gate: given.append((up.shape, gate.shape)) or _limited(up, gate))

    assert _ask(block, 2, 3, 512).shape == (2, 3, 4, 512)
    assert gpu.launched == ["nadir_gate_then_up_4_64_1", "nadir_down_4_64_0"]
    assert given == [((2, 3, 4, 1, 128), (2, 3, 4, 1, 128))]


@pytest.mark.ticket("MLX-286")
@pytest.mark.parametrize("answer", [_Numbers(1, 1, 4, 1, 128, dtype="f32"), _Numbers(1, 1, 4, 1, 64)])
def test_mlx286_ac4_an_activation_that_does_not_fit_is_left_to_the_engine(gpu, answer):
    assert _ask(SwitchGLU(activation=lambda _up, _gate: answer), 1, 1, 512) is None
    assert gpu.launched == ["nadir_gate_then_up_4_64_1"] and not fused_experts._state["broken"]


@pytest.mark.ticket("MLX-286")
@pytest.mark.parametrize("kind, fits", [("bf16", True), ("f32", False)])
def test_mlx286_ac1_ac4_the_constants_of_gpt_oss(gpu, kind, fits):
    constants = types.SimpleNamespace(dtype=kind)
    sizes = {"gate_proj": (512, 128), "up_proj": (512, 128), "down_proj": (128, 512)}
    block = SwitchGLU(**{name: QuantizedSwitchLinear(*size, bias=constants) for name, size in sizes.items()})

    assert (_ask(block, 1, 1, 512) is not None) is fits
    assert gpu.launched == (["nadir_gate_and_up_4_64_1_c", "nadir_down_4_64_0_c"] if fits else [])


def _wide(**changes):
    sizes = {"gate_proj": (4096, 2048), "up_proj": (4096, 2048), "down_proj": (2048, 4096)}
    return SwitchGLU(**{name: QuantizedSwitchLinear(*size, **changes) for name, size in sizes.items()})


@pytest.mark.ticket("MLX-286")
def test_mlx286_ac5_large_experts_are_left_to_the_engine_that_is_as_fast(gpu):
    assert _ask(_wide(), 1, 1, 4096) is None and not gpu.launched


@pytest.mark.ticket("MLX-286")
def test_mlx286_ac5_large_experts_with_constants_win_for_a_few_at_once(gpu):
    block = _wide(bias=types.SimpleNamespace(dtype="bf16"))

    assert _ask(block, 4, 1, 4096) is not None
    assert _ask(block, 5, 1, 4096) is None


def _in_mxfp4(**changes):
    sizes, powers = {"gate_proj": (512, 128), "up_proj": (512, 128), "down_proj": (128, 512)}, types.SimpleNamespace(dtype="u8")
    mxfp4 = {"mode": "mxfp4", "group_size": 32, "scales": powers, "biases": None} | changes
    return {name: QuantizedSwitchLinear(*size, **mxfp4) for name, size in sizes.items()}


@pytest.mark.ticket("MLX-291")
@pytest.mark.ac("MLX-291:AC1")
def test_mlx291_ac1_experts_in_mxfp4_take_two_programs(gpu):
    assert _ask(SwitchGLU(**_in_mxfp4()), 1, 4, 512) is not None
    assert _ask(SwitchGLU(**_in_mxfp4(bias=types.SimpleNamespace(dtype="bf16"))), 1, 1, 512) is not None
    assert gpu.launched == [
        "nadir_gate_and_up_4_32_1_f", "nadir_down_4_32_0_f", "nadir_gate_and_up_4_32_1_f_c", "nadir_down_4_32_0_f_c",
    ]


@pytest.mark.ticket("MLX-291")
@pytest.mark.ac("MLX-291:AC3")
def test_mlx291_ac3_other_floats_are_left_to_the_engine(gpu):
    mixed = _in_mxfp4() | {"gate_proj": QuantizedSwitchLinear(512, 128, group_size=32)}

    assert _ask(SwitchGLU(**mixed), 1, 1, 512) is None  # The gate and the up weights share one program.
    assert _ask(SwitchGLU(**_in_mxfp4()), 1, 1, 512, dtype="f16") is None
    for mode in ("nvfp4", "mxfp8"):
        assert _ask(SwitchGLU(**_in_mxfp4(mode=mode)), 1, 1, 512) is None
    assert not gpu.launched


class _Array(bytearray):
    """Weights whose first expert is a view, or a copy."""

    copies = False

    def __getitem__(self, some):
        return bytearray(memoryview(self)[some]) if self.copies else memoryview(self)[some]


def test_ac1_the_programs_receive_the_first_expert_only(monkeypatch):
    monkeypatch.setattr(fused_experts.mx, "eval", lambda *_arrays: None, raising=False)
    layer = QuantizedSwitchLinear(512, 128, weight=_Array(8), scales=_Array(8), biases=_Array(8))

    assert [len(array) for array in fused_experts._first(layer)] == [1, 1, 1]
    layer["bias"] = _Array(8)
    assert [len(array) for array in fused_experts._first(layer)] == [1, 1, 1, 1]
    layer |= {"mode": "mxfp4", "biases": None}
    assert [len(array) for array in fused_experts._first(layer)] == [1, 1, 1]


def test_ac3_a_first_expert_that_is_a_copy_is_not_used(monkeypatch):
    monkeypatch.setattr(fused_experts.mx, "eval", lambda *_arrays: None, raising=False)
    weight = _Array(8)
    weight.copies = True

    assert fused_experts._first_of(weight) is weight


# On a Mac: the real programs against the engine.


@pytest.fixture(params=[LM, VLM])
def real(request):
    mx = pytest.importorskip("mlx.core")
    if getattr(mx, "__file__", None) is None or not mx.metal.is_available():
        pytest.skip("needs the GPU of a Mac")
    return types.SimpleNamespace(mx=mx, nn=importlib.import_module("mlx.nn"), layers=importlib.import_module(request.param))


def _block(real, hidden=512, inner=128, bits=4, group=64, dtype="bfloat16", mode="affine"):
    real.mx.random.seed(283)
    block = real.layers.SwitchGLU(hidden, inner, 12)
    block.set_dtype(getattr(real.mx, dtype))
    real.nn.quantize(block, group, bits, mode=mode)
    block.eval()
    return block


def _tokens(real, count, hidden=512, dtype="bfloat16"):
    x = (real.mx.random.normal((1, count, hidden)) * 3).astype(getattr(real.mx, dtype))
    return x, real.mx.random.randint(0, 12, (1, count, 5))


@pytest.mark.parametrize("bits", [3, 4, 5, 6, 8])
@pytest.mark.parametrize("inner", [128, 512])
@pytest.mark.parametrize("tokens", [1, 3, 8])
def test_ac2_the_numbers_are_those_of_the_engine(real, bits, inner, tokens):
    block = _block(real, inner=inner, bits=bits)
    x, indices = _tokens(real, tokens)

    # Token by token: what the engine computes for a token alone.
    expected = real.mx.concatenate([block(x[:, i:i + 1], indices[:, i:i + 1]) for i in range(tokens)], axis=1)

    assert real.mx.array_equal(fused_experts.fused(block, x, indices), expected).item()


@pytest.mark.ticket("MLX-286")
@pytest.mark.parametrize("usual", [True, False])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("inner", [128, 512])
def test_mlx286_ac2_ac3_constants_and_another_activation_give_the_numbers_of_the_engine(real, usual, bits, inner):
    mx, block = real.mx, _block(real, inner=inner, bits=bits)
    for layer in (block.gate_proj, block.up_proj, block.down_proj):
        layer.bias = mx.random.normal((12, layer.output_dims)).astype(mx.bfloat16)
    if not usual:
        block.activation = lambda up, gate: mx.clip(up, -1, 1) * mx.tanh(gate)
    x, indices = _tokens(real, 3)

    expected = mx.concatenate([block(x[:, i:i + 1], indices[:, i:i + 1]) for i in range(3)], axis=1)

    assert mx.array_equal(fused_experts.fused(block, x, indices), expected).item()


@pytest.mark.ticket("MLX-291")
@pytest.mark.ac("MLX-291:AC2")
@pytest.mark.parametrize("constants", [True, False])
@pytest.mark.parametrize("inner", [128, 512, 352])
def test_mlx291_ac2_mxfp4_gives_the_numbers_of_the_engine(real, inner, constants):
    mx, block = real.mx, _block(real, inner=inner, group=32, mode="mxfp4")
    for layer in (block.gate_proj, block.up_proj, block.down_proj) * constants:
        layer.bias = mx.random.normal((12, layer.output_dims)).astype(mx.bfloat16)
    x, indices = _tokens(real, 3)

    expected = mx.concatenate([block(x[:, i:i + 1], indices[:, i:i + 1]) for i in range(3)], axis=1)

    assert mx.array_equal(fused_experts.fused(block, x, indices), expected).item()


def test_ac2_other_16_bit_numbers_differ_by_their_rounding_only(real):
    mx, block = real.mx, _block(real, dtype="float16", group=32)
    x, indices = _tokens(real, 4, dtype="float16")

    ours, before = fused_experts.fused(block, x, indices), block(x, indices)

    assert mx.abs(ours - before).max().item() <= 0.002 * mx.abs(before).max().item()


def test_ac2_a_token_gets_the_same_numbers_alone_or_in_a_group(real):
    block = _block(real)
    x, indices = _tokens(real, 8)

    together = fused_experts.fused(block, x, indices)

    for size in (1, 2, 5):
        assert real.mx.array_equal(fused_experts.fused(block, x[:, :size], indices[:, :size]), together[:, :size]).item()
