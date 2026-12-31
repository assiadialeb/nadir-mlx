"""MLX-278, MLX-284: the hyper-connections of Qwen3.8 and Qwen4 are computed in two GPU programs."""

import importlib
import logging
import os
import sys
import types
from pathlib import Path

import pytest

from orchestrator import engine_fused, fused_connections, mlx_vlm_launcher

pytestmark = pytest.mark.ticket("MLX-278")


class _Residual:
    def __call__(self, hyper_input):
        return "mlx-vlm", hyper_input


class _Invariant:
    def _hyper_connection(self, module, hidden_states):
        return "mlx-vlm, checked", hidden_states


@pytest.fixture
def engine(monkeypatch):
    """mlx-vlm and the programs, replaced: they need a Mac. `answers` says if the programs accept."""
    fake = types.SimpleNamespace(answers=True)
    fake.residual = type("Residual", (), {"__call__": _Residual.__call__})
    fake.invariant = type("Invariant", (), {"_hyper_connection": _Invariant._hyper_connection})
    modules = {
        engine_fused._QWEN4: types.SimpleNamespace(Qwen4ExpGatedResidual=fake.residual, Qwen4ExpBatchInvariantForward=fake.invariant),
        engine_fused._CONNECTIONS: types.SimpleNamespace(fused=lambda _module, streams: ("fused", streams) if fake.answers else None),
    }
    monkeypatch.setattr(engine_fused.importlib, "import_module", modules.__getitem__)
    monkeypatch.setattr(engine_fused, "_install_experts", lambda *_modules: None)  # test_engine_experts_mlx283.py
    monkeypatch.setattr(engine_fused, "_install_linear_attention", lambda *_given: None)  # its test: mlx279
    monkeypatch.setattr(engine_fused, "_install_long_texts", lambda: None)  # test_engine_long_texts_mlx280.py
    for name in ("_install_expert_blocks", "_install_qwen4_layers"):
        monkeypatch.setattr(engine_fused, name, lambda *_given: None)  # test_engine_blocks_mlx287.py
    return fake


def _both(engine):
    module = engine.residual()
    return module("x")[0], engine.invariant()._hyper_connection(module, "x")[0]


def test_ac1_both_paths_use_the_programs(engine):
    engine_fused.install_in_mlx_vlm("qwen4_exp")

    assert _both(engine) == ("fused", "fused")


@pytest.mark.ticket("MLX-302")
@pytest.mark.ac("MLX-302:AC4")
def test_ac1_the_server_installs_them_for_its_model(monkeypatch, settings, tmp_path):
    class Installed(Exception):
        pass

    def install(model_type):
        raise Installed(model_type)

    settings.MODELS_DIR = tmp_path.parent
    (tmp_path / "config.json").write_text('{"model_type": "qwen4_exp"}')
    for name in ("refuse_model_code", "answer_before_background_work", "install_auto_fix_mistral_regex", "_install_json_format"):
        monkeypatch.setattr(mlx_vlm_launcher, name, lambda *_argv: None)
    monkeypatch.setattr(mlx_vlm_launcher, "_install_model_alias_patch", lambda *_names: None)
    for module in (mlx_vlm_launcher.engine_talks, mlx_vlm_launcher.engine_memory):
        monkeypatch.setattr(module, "install_in_mlx_vlm", lambda: None)
    monkeypatch.setattr(mlx_vlm_launcher.engine_fused, "install_in_mlx_vlm", install)
    monkeypatch.setattr(sys, "argv", ["server", "--model", str(tmp_path)])
    monkeypatch.setenv("MLX_VLM_PRELOAD_MODEL", "")
    monkeypatch.setenv("APC_ENABLED", "0")
    monkeypatch.setenv("APC_DISK_ENABLED", "0")
    for name in ("PREFILL_STEP_SIZE", "APC_CHECKPOINT_INTERVAL_TOKENS"):
        monkeypatch.setenv(name, "")

    with pytest.raises(Installed, match="qwen4_exp"):
        mlx_vlm_launcher.main()
    assert os.environ["PREFILL_STEP_SIZE"] == os.environ["APC_CHECKPOINT_INTERVAL_TOKENS"] == "4096"


def test_ac3_the_computation_of_mlx_vlm_stays_when_the_programs_do_not_fit(engine):
    engine_fused.install_in_mlx_vlm("qwen4_exp")
    engine.answers = False

    assert _both(engine) == ("mlx-vlm", "mlx-vlm, checked")


@pytest.mark.parametrize("changed", ["residual", "invariant", "gone"])
def test_ac3_another_mlx_vlm_is_left_as_it_is(engine, changed, caplog):
    if changed == "residual":
        engine.residual.__call__ = lambda self, hyper_input, more=None: ("new", more)
    elif changed == "invariant":
        engine.invariant._hyper_connection = lambda self, module, hidden_states, more=None: ("new", more)
    else:
        del engine.invariant._hyper_connection
    before = dict(vars(engine.residual)), dict(vars(engine.invariant))

    with caplog.at_level(logging.WARNING):
        engine_fused.install_in_mlx_vlm("qwen4_exp")

    assert (dict(vars(engine.residual)), dict(vars(engine.invariant))) == before
    assert "ordinary speed" in caplog.text


@pytest.mark.ticket("MLX-284")
@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_moe_text", "qwen4", "qwen4_text"])
def test_mlx284_ac1_every_model_of_qwen4_uses_the_programs(engine, model_type):
    engine_fused.install_in_mlx_vlm(model_type)

    assert _both(engine) == ("fused", "fused")


@pytest.mark.parametrize("model_type", ["qwen3_5_moe", "gemma4", None])
def test_ac4_the_other_families_are_not_touched(engine, model_type):
    engine_fused.install_in_mlx_vlm(model_type)

    assert _both(engine) == ("mlx-vlm", "mlx-vlm, checked")


def test_ac6_the_license_and_the_origin_are_in_the_repository():
    folder = Path(engine_fused.__file__).parent / "vendor" / "gpu_programs"
    source = (folder / "hyper_connections.py").read_text()

    assert "Apache License" in (folder / "LICENSE").read_text()
    assert "Copyright" in (folder / "NOTICE").read_text()
    assert "NOTICE" in source and "Changed for Nadir-MLX" in source and "MIT License" in source


# The choice of the programs, with a GPU that is replaced.


class _Layer(dict):
    """A compressed layer: a dictionary whose values are also attributes, as in mlx."""

    __getattr__ = dict.__getitem__

    def __init__(self, outputs, **changes):
        scales = types.SimpleNamespace(dtype="bf16", shape=(outputs, 32))
        super().__init__(**{"mode": "affine", "bits": 4, "group_size": 64, "weight": "w", "scales": scales, "biases": "b"} | changes)


class _Connection(dict):
    def __init__(self, **layers):
        super().__init__({"input_mix_weight_down": _Layer(320), "input_mix_weight_up": _Layer(10240), "block_inject_weight": _Layer(4)} | layers)
        self.hc_count, self.hidden_size = 4, 2560
        self.hc_norm = types.SimpleNamespace(weight=types.SimpleNamespace(dtype="bf16"), group_size=2560, eps=1e-6)


class _Numbers:
    def __init__(self, *shape, dtype="bf16"):
        self.shape, self.ndim, self.dtype = shape, len(shape), dtype

    def reshape(self, *shape):
        return _Numbers(shape[0] if shape[0] > 0 else self.shape[0] * self.shape[1], *shape[1:], dtype=self.dtype)


@pytest.fixture
def gpu(monkeypatch):
    """Notes each program that is launched, and can refuse them."""
    fake = types.SimpleNamespace(launched=[], checked=0, refuses=False, chip="applegpu_g17d")

    def program(name, output_names, **_source):
        def launch(output_shapes, output_dtypes, grid, threadgroup, **_given):
            if fake.refuses:
                raise RuntimeError("Metal")
            assert all(whole % part == 0 for whole, part in zip(grid, threadgroup, strict=True))
            fake.launched.append(name)
            return [_Numbers(*shape, dtype=dtype) for shape, dtype in zip(output_shapes, output_dtypes, strict=True)]
        return launch

    def check(*_arrays):
        fake.checked += 1

    fake.mx = types.SimpleNamespace(
        bfloat16="bf16", float16="f16", float32="f32", eval=check, array=lambda *_given, **_options: "eps",
        metal=types.SimpleNamespace(is_available=lambda: True), fast=types.SimpleNamespace(metal_kernel=program),
        device_info=lambda: {"architecture": fake.chip},
    )
    monkeypatch.setattr(fused_connections, "mx", fake.mx)
    monkeypatch.setattr(fused_connections, "nn", types.SimpleNamespace(QuantizedLinear=_Layer))
    monkeypatch.setattr(fused_connections, "_state", {"broken": False})
    monkeypatch.setattr(fused_connections, "_proven", set())
    kept = fused_connections._program, fused_connections._is_max_chip
    for one in kept:
        one.cache_clear()
    yield fake
    for one in kept:
        one.cache_clear()


@pytest.mark.parametrize("chip", ["applegpu_g17d", "applegpu_g17s"])
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 16])
def test_ac1_a_few_tokens_take_two_programs(gpu, chip, tokens):
    gpu.chip = chip
    connection, streams = _Connection(), _Numbers(1, tokens, 10240)

    mixed, kept, injection = fused_connections.fused(connection, streams)
    again = fused_connections.fused(connection, streams)

    assert (mixed.shape, kept, injection.shape) == ((1, tokens, 2560), streams, (1, tokens, 4)) and again is not None
    assert gpu.launched == ["nadir_norm_and_down", "nadir_up_and_mix"] * 2 and gpu.checked == 1


def test_ac1_the_last_connection_only_mixes(gpu):
    connection = _Connection()
    del connection["block_inject_weight"]

    assert fused_connections.fused(connection, _Numbers(2, 3, 10240)).shape == (2, 3, 2560)


@pytest.mark.parametrize(
    "streams", [_Numbers(1, 17, 10240), _Numbers(1, 0, 10240), _Numbers(4, 10240), _Numbers(1, 1, 10240, dtype="f32"), _Numbers(1, 1, 5120)],
)
def test_ac3_other_numbers_are_left_to_mlx_vlm(gpu, streams):
    assert fused_connections.fused(_Connection(), streams) is None and not gpu.launched


@pytest.mark.parametrize("change", [{"bits": 3}, {"group_size": 128}, {"mode": "mxfp4"}, {"bias": "b"}])
def test_ac3_other_formats_are_left_to_mlx_vlm(gpu, change):
    assert fused_connections.fused(_Connection(input_mix_weight_up=_Layer(10240, **change)), _Numbers(1, 1, 10240)) is None


def test_ac3_other_sizes_and_layers_are_left_to_mlx_vlm(gpu):
    small, plain, streams = _Connection(input_mix_weight_down=_Layer(96)), _Connection(), _Numbers(1, 1, 10240)
    plain["input_mix_weight_down"] = object()
    three = _Connection()
    three.hc_count = 3

    assert [fused_connections.fused(one, streams) for one in (small, plain, three)] == [None] * 3
    gpu.mx.metal.is_available = lambda: False
    assert fused_connections.fused(_Connection(), streams) is None


@pytest.mark.ticket("MLX-284")
@pytest.mark.parametrize(("weights", "accepted"), [("f32", True), ("f16", False)])
def test_mlx284_ac2_the_weights_of_the_norm_may_have_32_bits(gpu, weights, accepted):
    connection = _Connection()
    connection.hc_norm.weight.dtype = weights

    assert (fused_connections.fused(connection, _Numbers(1, 1, 10240)) is not None) is accepted


def test_ac3_a_layer_that_is_replaced_is_looked_at_again(gpu):
    connection, streams = _Connection(), _Numbers(1, 1, 10240)
    assert fused_connections.fused(connection, streams) is not None

    connection["input_mix_weight_up"] = _Layer(10240, bits=3)

    assert fused_connections.fused(connection, streams) is None


def test_ac3_a_program_that_fails_is_not_tried_again(gpu, caplog):
    gpu.refuses = True

    with caplog.at_level(logging.WARNING):
        assert fused_connections.fused(_Connection(), _Numbers(1, 1, 10240)) is None
    gpu.refuses = False

    assert "ordinary speed" in caplog.text
    assert fused_connections.fused(_Connection(), _Numbers(1, 1, 10240)) is None and not gpu.launched


# On a Mac: the real programs, against the same computation made with 32-bit numbers.


@pytest.fixture
def real():
    mx = pytest.importorskip("mlx.core")
    if getattr(mx, "__file__", None) is None or not mx.metal.is_available():
        pytest.skip("needs the GPU of a Mac")
    return types.SimpleNamespace(mx=mx, nn=importlib.import_module("mlx.nn"), qwen4=importlib.import_module(engine_fused._QWEN4))


def _connection(real, combine, bits=4):
    """A connection as in the model: 4 streams of 512 numbers, compressed to 4 bits."""
    mx = real.mx
    mx.random.seed(278)
    module = real.qwen4.Qwen4ExpGatedResidual(
        types.SimpleNamespace(hc_count=4, hidden_size=512, rms_norm_eps=1e-6, hc_lowrank=64), use_combine=combine,
    )
    module.set_dtype(mx.bfloat16)
    real.nn.quantize(module, 64, bits)
    return module


def _exact(real, module, streams):
    """Every step with 32-bit numbers: what both computations try to be."""
    mx = real.mx

    def through(layer, x):
        weight = mx.dequantize(layer.weight, layer.scales, layer.biases, layer.group_size, layer.bits)
        return x @ weight.astype(mx.float32).T

    x = streams.astype(mx.float32).reshape(-1, 4, 512)
    x = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6) * (1 + module.hc_norm.weight.astype(mx.float32).reshape(4, 512))
    flat = x.reshape(-1, 2048)
    low = through(module.input_mix_weight_down, flat) / 4
    mixed = mx.mean(mx.sigmoid(through(module.input_mix_weight_up, low * mx.sigmoid(low))).reshape(-1, 4, 512) * x, axis=1)
    return [mixed, *([2 * mx.sigmoid(through(module.block_inject_weight, flat) / 4)] if "block_inject_weight" in module else [])]


def _parts(real, result):
    parts = [result] if isinstance(result, real.mx.array) else [result[0], result[2]]
    return [part.astype(real.mx.float32).reshape(-1, part.shape[-1]) for part in parts]


def _error(real, module, streams, result):
    mx = real.mx
    return [mx.sqrt(mx.mean((a - b) ** 2)).item() for a, b in zip(_parts(real, result), _exact(real, module, streams), strict=True)]


@pytest.mark.parametrize("combine", [True, False])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("tokens", [1, 2, 3, 6, 7, 16])
def test_ac2_the_programs_are_as_exact_as_mlx_vlm(real, combine, bits, tokens):
    mx, module = real.mx, _connection(real, combine, bits)
    streams = (mx.random.normal((1, tokens, 2048)) * 3).astype(mx.bfloat16)

    ours, before = _error(real, module, streams, fused_connections.fused(module, streams)), _error(real, module, streams, module(streams))

    assert all(a <= b * 1.05 + 1e-6 for a, b in zip(ours, before, strict=True)), (ours, before)


@pytest.mark.ticket("MLX-284")
@pytest.mark.parametrize("tokens", [1, 4, 16])
def test_mlx284_ac2_weights_of_32_bits_are_as_exact_as_mlx_vlm(real, tokens):
    mx, module = real.mx, _connection(real, True)
    module.hc_norm.weight = mx.random.normal((2048,)) / 10
    streams = (mx.random.normal((1, tokens, 2048)) * 3).astype(mx.bfloat16)

    ours, before = _error(real, module, streams, fused_connections.fused(module, streams)), _error(real, module, streams, module(streams))

    assert all(a <= b * 1.05 + 1e-6 for a, b in zip(ours, before, strict=True)), (ours, before)


def test_ac2_a_token_gets_the_same_numbers_alone_or_in_a_group(real):
    mx, module = real.mx, _connection(real, True)
    streams = (mx.random.normal((1, 16, 2048)) * 3).astype(mx.bfloat16)

    together = fused_connections.fused(module, streams)

    for size in (1, 3, 8):
        some = fused_connections.fused(module, streams[:, :size])
        assert mx.array_equal(some[0], together[0][:, :size]).item() and mx.array_equal(some[2], together[2][:, :size]).item()
