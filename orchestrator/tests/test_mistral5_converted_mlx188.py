"""MLX-188: the compressed versions of Mistral 5, named mistral_large5, run in Nadir."""

from __future__ import annotations

import json
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from orchestrator import engine_mistral5
from orchestrator.model_utils import MISTRAL5_CONVERTED, _mlx_vlm_has_model, _mlx_vlm_supports_config
from orchestrator.native_mtp import folder_includes_mtp
from orchestrator.perf_profiles import resolve_perf_profiles_for_model
from orchestrator.reasoning_levels import reasoning_levels

pytestmark = pytest.mark.ticket("MLX-188")
needs_mlx = pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("NADIR_CI_STUB_MLX", "").strip().lower() in ("1", "true", "yes", "on"),
    reason="needs MLX",
)

NAME = "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
LAYER, DRAFTER = "language_model.model.layers.0.", "language_model.mtp.layers.0."
TEXT = {
    "vocab_size": 256, "hidden_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128,
    "intermediate_size": 256, "rms_norm_eps": 1e-5, "max_position_embeddings": 4096, "hybrid_layer_pattern": "M-M*E",
    "activation_tanh_clamp_scale": 16.0, "num_residual_streams": 3, "wide_residual_max_forget": 0.1,
    "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4, "linear_num_householder": 3, "linear_decay_lower_bound": None,
    "n_routed_experts": 16, "num_experts_per_tok": 2, "moe_intermediate_size": 128, "moe_latent_size": 64,
    "routed_scaling_factor": 3.16, "router_bias_space": "score", "index_topk": 2048, "index_n_heads": 2,
    "index_head_dim": 32, "indexer_norm_eps": 1e-6,
    "mtp_config": {
        "n_layers": 1, "depth": 3, "shortcut_moe": True,
        "dsa": {"topk": 2048, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6, "fp8_indexer": True},
    },
}
VISION = {
    "model_type": "pixtral", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1,
    "num_attention_heads": 2, "head_dim": 32, "num_channels": 3, "image_size": 1540, "patch_size": 14,
    "rope_theta": 10000.0, "rms_norm_eps": 1e-5,
}
CONFIG = {
    "model_type": MISTRAL5_CONVERTED, "eos_token_id": 2, "text_config": TEXT, "vision_config": VISION,
    "spatial_merge_size": 2, "image_token_index": 10,
}
EIGHT, EXPERTS = {"bits": 8, "group_size": 64}, {"bits": 4, "group_size": 32, "mode": "mxfp4"}


@pytest.fixture
def folder(tmp_path, settings, monkeypatch) -> Path:
    monkeypatch.setenv("NADIR_MODELS_DIR", str(tmp_path))
    settings.MODELS_DIR = tmp_path
    path = tmp_path / NAME
    path.mkdir()
    (path / "config.json").write_text(json.dumps(CONFIG))
    names = {f"{DRAFTER}mlp.gate.weight": "model.safetensors", f"{LAYER}mlp.w1.weight": "model.safetensors"}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
    return path


@pytest.mark.ac("MLX-188:AC1")
def test_nadir_knows_that_it_can_read_them(monkeypatch) -> None:
    from orchestrator import model_utils

    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", types.SimpleNamespace(get_model_type=lambda config: config["model_type"]))
    monkeypatch.setattr(model_utils, "find_spec", lambda name: name == "mlx_vlm.models.mistral5" or None)

    assert _mlx_vlm_supports_config(CONFIG) and _mlx_vlm_has_model(CONFIG)
    # Some conversions only have the text part, written in another way.
    assert not _mlx_vlm_supports_config({"model_type": MISTRAL5_CONVERTED})


@pytest.mark.ac("MLX-188:AC2")
@pytest.mark.ac("MLX-188:AC3")
def test_the_levels_and_the_fast_generation_are_offered(folder) -> None:
    assert reasoning_levels(NAME) == ("low", "high", "max")
    assert folder_includes_mtp(NAME)
    [profile] = resolve_perf_profiles_for_model(NAME, "MULTIMODAL")
    assert profile["server_config"]["advanced"]["draft_model"] == NAME


@pytest.mark.ac("MLX-188:AC1")
def test_the_tables_in_one_are_cut_as_mistral_has_them() -> None:
    text = engine_mistral5.translate_config(CONFIG)["text_config"]
    # Questions and keys and values: 2 x (32 + 3 x 32 + 3 x 32) rows. The gate: 2 x 32.
    rows = np.arange(448 + 64)[:, None]
    new = engine_mistral5.translate(
        {
            f"{LAYER}self_attn.wqkv_gate.weight": rows, f"{LAYER}self_attn.wqkv_gate.scales": rows,
            f"{LAYER}self_attn.w_decay_beta.weight": rows[:8], f"{LAYER}self_attn.o_norm.weight": 1,
            "language_model.model.layers.2.self_attn.qkv_proj.weight": rows,
            f"{LAYER}mlp.switch_mlp.w2.scales": 2, f"{LAYER}mlp.shortcut_wide_residual.read_logit": 3,
            "multi_modal_projector.linear_2.weight": 4, "language_model.lm_head.weight": 5,
        },
        text,
    )

    ranges = {name: (int(value[0, 0]), len(value)) for name, value in new.items() if hasattr(value, "shape")}
    assert ranges == {
        f"{LAYER}attention.qkv.weight": (0, 448), f"{LAYER}attention.wo_gate.weight": (448, 64),
        f"{LAYER}attention.qkv.scales": (0, 448), f"{LAYER}attention.wo_gate.scales": (448, 64),
        f"{LAYER}attention.w_decay.weight": (0, 2), f"{LAYER}attention.w_beta.weight": (2, 6),
        "language_model.model.layers.2.attention.wq.weight": (0, 256),
        "language_model.model.layers.2.attention.wk.weight": (256, 128),
        "language_model.model.layers.2.attention.wv.weight": (384, 128),
    }
    assert {name: value for name, value in new.items() if name not in ranges} == {
        f"{LAYER}attention.o_norm": 1, f"{LAYER}ffn.experts.fc2.scales": 2, f"{LAYER}shortcut_moe_reader.read_logit": 3,
        "vision_language_adapter.w_out.weight": 4, "language_model.lm_head.weight": 5,
    }
    # The settings of the compression follow, and the names of mlx-vlm stay.
    assert engine_mistral5.translate({"bits": 4, f"{LAYER}self_attn.wqkv_gate": EIGHT}, text) == {
        "bits": 4, f"{LAYER}attention.qkv": EIGHT, f"{LAYER}attention.wo_gate": EIGHT,
    }
    assert list(engine_mistral5.translate(new, text)) == list(new)


@pytest.fixture
def engine(monkeypatch):
    """An mlx-vlm that notes what it receives."""

    class Processor:
        @staticmethod
        def from_pretrained(folder, **_options):
            return f"reader of {Path(folder).name}"

    class Experts:
        def __init__(self):
            self.weight, self.input_dims = np.zeros((2, 4, 8)), 64
            self.group_size, self.bits, self.mode, self.biases = 32, 4, "mxfp4", None

    class Head:
        def __call__(self, x):
            return x.dtype

        @classmethod
        def from_linear(cls, *_options):
            return cls()

    mx = types.SimpleNamespace(
        float32=np.float32, zeros=np.zeros,
        quantize=lambda table, bits, mode, **_: (table.shape, bits) + (("biases",) if mode == "affine" else ()),
    )
    modules = {
        "mlx.core": mx, "mlx.nn": types.SimpleNamespace(QuantizedLinear=Head),
        "mlx_vlm.utils": types.SimpleNamespace(
            load_config=lambda folder: json.loads((Path(folder) / "config.json").read_text()), AutoProcessor=Processor,
        ),
        "mlx_vlm.speculative.drafters.mtp_split": types.SimpleNamespace(MTPSplitter=object, MTP_SPLITTERS={"mistral5": "its own"}),
        "mlx_vlm.models.mistral5.mistral5": types.SimpleNamespace(sanitize_consolidated=lambda weights, _config: weights),
        "mlx_vlm.models.mistral5.language": types.SimpleNamespace(
            QuantizedSwitchLinear=Experts, ExpertLinear=type("ExpertLinear", (Experts,), {}), OutputProjection=type("Out", (), {}),
        ),
        "mlx_vlm.models.mistral5.weights": types.SimpleNamespace(partition_experts=lambda weights, _experts: weights),
    }
    monkeypatch.setattr(engine_mistral5.importlib, "import_module", modules.__getitem__)
    return types.SimpleNamespace(**{name.rsplit(".", 1)[-1]: module for name, module in modules.items()})


@pytest.mark.ac("MLX-188:AC4")
def test_the_version_of_mistral_changes_nothing(folder, engine) -> None:
    (folder / "config.json").write_text('{"model_type": "mistral5"}')
    before = dict(vars(engine.utils))

    engine_mistral5.install_in_mlx_vlm(folder)

    assert vars(engine.utils) == before
    assert engine.mtp_split.MTP_SPLITTERS == {"mistral5": "its own"}


@pytest.mark.ac("MLX-188:AC1")
def test_mlx_vlm_receives_its_own_names(folder, engine) -> None:
    engine_mistral5.install_in_mlx_vlm(folder)

    config = engine.utils.load_config(folder)
    assert (config["model_type"], config["image_token_id"], "quantization" in config) == ("mistral5", 10, False)
    weights = {f"{DRAFTER}mlp.gate.weight": 1, f"{LAYER}mlp.gate.weight": 2}
    text = types.SimpleNamespace(**config["text_config"])
    received = engine.mistral5.sanitize_consolidated(weights, types.SimpleNamespace(text_config=text))
    assert received == {f"{LAYER}ffn.gate.weight": 2}
    other = folder.parent / "Another"
    other.mkdir()
    (other / "config.json").write_text('{"model_type": "qwen4"}')
    assert engine.utils.load_config(other) == {"model_type": "qwen4"}
    assert engine.utils.AutoProcessor.from_pretrained(other) == "reader of Another"


@pytest.mark.ac("MLX-188:AC1")
def test_other_compressions_of_the_experts_are_accepted(folder, engine) -> None:
    engine_mistral5.install_in_mlx_vlm(folder)

    experts = engine.language.QuantizedSwitchLinear()
    assert experts.to_quantized(**EXPERTS) is experts and experts.biases is None
    experts.to_quantized(group_size=64, bits=3)
    assert (experts.weight, experts.scales, experts.biases) == ((2, 4, 64), 3, "biases")
    assert (experts.group_size, experts.bits, experts.mode) == (64, 3, "affine")
    # The scores of the words keep 32 bits.
    assert engine.language.OutputProjection().to_quantized(64, 8)(np.zeros(2, np.float16)) == np.float32


@pytest.mark.ac("MLX-188:AC3")
def test_the_accelerator_is_read_from_the_same_files(folder, engine) -> None:
    engine_mistral5.install_in_mlx_vlm(folder)
    module, name = engine.mtp_split.MTP_SPLITTERS["mistral5"].split(":")
    splitter = getattr(sys.modules[module], name)()
    config = engine_mistral5.translate_config(CONFIG | {"quantization": {"bits": 4, f"{DRAFTER}mlp.shared_experts.w1": EIGHT}})
    text = config["text_config"]

    assert splitter.depth(text) == 3
    assert splitter.select_keys(f"{DRAFTER}mlp.gate.weight", text) and not splitter.select_keys(f"{LAYER}mlp.w1.weight", text)
    start = "language_model.mtp."
    assert splitter.run_sanitize({f"{start}norm_e.weight": 1, f"{start}norm.weight": 2, f"{DRAFTER}mlp.gate.weight": 3}, text) == {
        "pre_fc_norm_embedding.weight": 1, "norm.weight": 2, "layers.0.ffn.gate.weight": 3,
    }
    assert splitter.quantization_from_source({}, config) == {"bits": 4, "layers.0.ffn.shared_experts.w1": EIGHT}
    assert splitter.quantization_from_source({}, {"text_config": text}) is None


def _as_converted(weights: dict, text: dict, mx) -> dict:
    """The data of a model, with the names and the tables in one of a converted version."""
    layers, new, tables = "language_model.model.layers.", {}, {}
    for name, value in weights.items():
        if not name.startswith(layers):
            new[next((old + name[len(own):] for old, own in engine_mistral5._OTHER_NAMES if name.startswith(own)), name)] = value
            continue
        number, _, rest = name.removeprefix(layers).partition(".")
        found = re.fullmatch(r"attention\.(\w+)\.weight", rest)
        table = found and next(
            (table for table, parts in engine_mistral5._parts(text).items() if found[1] in [part[0] for part in parts]), None
        )
        if table:
            tables.setdefault(f"{layers}{number}.{table.replace('attention', 'self_attn')}.weight", {})[found[1]] = (table, value)
        else:
            own_names = ((old, own) for old, own in engine_mistral5._NAMES if rest.startswith(own))
            new[f"{layers}{number}." + next(old + rest[len(own):] for old, own in own_names)] = value
    for name, found in tables.items():
        order = [part for part, *_ in engine_mistral5._parts(text)[next(iter(found.values()))[0]]]
        new[name] = mx.concatenate([found[part][1] for part in order])
    return new


@needs_mlx
@pytest.mark.ac("MLX-188:AC1")
@pytest.mark.ac("MLX-188:AC4")
def test_both_versions_give_the_same_scores(folder, monkeypatch) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_vlm import utils
    from mlx_vlm.models.mistral5 import Model, ModelConfig, language, mistral5
    from mlx_vlm.speculative.drafters import mtp_split

    for module, name in (
        (utils, "load_config"), (utils, "AutoProcessor"), (mistral5, "sanitize_consolidated"), (mtp_split, "load_config"),
        (language, "QuantizedSwitchLinear"),
    ):
        monkeypatch.setattr(module, name, getattr(module, name))
    for owner in (language.ExpertLinear, language.OutputProjection):
        monkeypatch.setattr(owner, "to_quantized", getattr(owner, "to_quantized", None), raising=False)
    monkeypatch.setitem(mtp_split.MTP_SPLITTERS, "mistral5", mtp_split.MTP_SPLITTERS["mistral5"])
    config = engine_mistral5.translate_config(CONFIG)
    model = Model(ModelConfig.from_dict(config))
    mx.random.seed(1)
    weights = {
        name: value if "experts.fc" in name else mx.random.normal(value.shape) * 0.1
        for name, value in tree_flatten(model.parameters())
    }
    model.load_weights(list(weights.items()))
    converted = _as_converted(weights, config["text_config"], mx)
    mx.save_safetensors(str(folder / "model.safetensors"), converted, metadata={"format": "mlx"})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(converted, "model.safetensors")}))
    words = mx.random.randint(20, 250, (1, 40))

    engine_mistral5.install_in_mlx_vlm(folder)

    assert mx.array_equal(model(words).logits, utils.load_model(folder)(words).logits)
