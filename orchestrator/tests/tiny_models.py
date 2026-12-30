"""A tiny model of each family with experts, with random weights and nothing to download (MLX-285).

The sizes come from the names of the settings: families call them in many ways, but not without limit.
What a family needs beyond that is in ``_OWN_SETTINGS``.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import re
import sys
import types
from pathlib import Path
from typing import Any

LAYERS = 4
# In this order: the first name that fits gives the value.
_SIZES: tuple[tuple[str, Any], ...] = (
    (r"^(padded_)?vocab_size$", 512),
    (r"^hidden_size$", 256),
    (r"intermediate_size|moe_hidden|ffn_hidden_size", 128),
    (r"^num_hidden_layers$", LAYERS),
    (r"num_key_value_heads|num_attention_groups", 2),
    (r"num_attention_heads$", 4),
    (r"head_dim", 64),
    (r"lora_rank|lowrank", 64),
    (r"per_tok|moe_k$|moe_topk$|top_k_experts", 2),
    (r"n_routed_experts|num_local_experts|num_experts$|moe_num_experts", 8),
    (r"shared_experts", 1),
    (r"first_k_dense|num_dense_layers", 1),
    (r"moe_layer_freq|decoder_sparse_step", 1),
    (r"max_position", 2048),
    (r"n_group$|topk_group|num_expert_group", 1),
    (r"eps$", 1e-6),
    (r"rope_theta$", 10000.0),
    (r"partial_rotary", 1.0),
    (r"rope_scaling$", None),
    (r"scaling|multiplier|factor|coef", 1.0),
    (r"sliding_window$", 16),
    (r"topk_method", "noaux_tc"),
)
_FULL = ["full_attention"] * LAYERS
_LINEAR = {"kda_layers": [1, 2, 3], "full_attn_layers": [4], "num_heads": 4, "head_dim": 64, "short_conv_kernel_size": 4}
_ROPE = {"rope_theta": 1e4, "rope_type": "default"}
_GROUPS = {"n_group": 4, "topk_group": 2, "num_expert_group": 4}
_HC = {"o_groups": 2, "o_lora_rank": 64, "index_n_heads": 2, "index_topk": 16}
_MROPE = {"type": "default", "mrope_section": [8, 12, 12], "rope_theta": 1e4, "partial_rotary_factor": 1.0}
_GATED = {
    "linear_key_head_dim": 64, "linear_value_head_dim": 64, "linear_num_key_heads": 4, "linear_num_value_heads": 4,
    "linear_conv_kernel_dim": 4, "head_dim": 64, "rope_parameters": _MROPE,
}
_MLA = {"q_lora_rank": 64, "kv_lora_rank": 64, "qk_nope_head_dim": 64, "qk_rope_head_dim": 32, "v_head_dim": 64}
_QWEN4 = _GATED | {"hc_lowrank": 64, "indexer_head_dim": 64, "num_experts": 8, "num_experts_per_tok": 2}
_GEMMA = {
    "enable_moe_block": True, "layer_types": _FULL, "num_experts": 8, "top_k_experts": 2, "num_kv_shared_layers": 0,
}
_OWN_SETTINGS: dict[str, dict[str, Any]] = {
    "afmoe": {"layer_types": _FULL},
    "bailing_moe_v3": _GROUPS,
    "deepseek_v2": {"rope_scaling": {
        "type": "yarn", "mscale_all_dim": 1.0, "mscale": 1.0, "factor": 1.0, "beta_fast": 32, "beta_slow": 1,
        "original_max_position_embeddings": 2048,
    }},
    "deepseek_v4": _HC,
    "deepseek_v41": _HC,
    "ernie5_5_moe": {"o_groups": 2, "compress_ratios": [128, 128, -2, 128], "moe_latent_size": 256, "vha_rank": 16},
    "ernie4_5_moe_vl": {"mrope_section": [11, 11, 10]},
    "exaone_moe": {"layer_types": _FULL, "is_moe_layer": [False, True, True, True]},
    "gemma4": _GEMMA,
    "gemma4_text": _GEMMA,
    "glm4v_moe": {"rope_theta": 1e4, "rope_parameters": _MROPE, "rope_scaling": _MROPE},
    "glm5_next": {
        "num_key_value_heads": 4, "linear_head_dim": 64, "linear_num_heads": 4, "index_n_heads": 2, "qk_rope_head_dim": 0,
        "qk_nope_head_dim": 64, "v_head_dim": 64, "index_topk": 16,
    },
    "granitemoehybrid": {"layer_types": ["attention"] * LAYERS, "num_local_experts": 8, "shared_intermediate_size": 128},
    "hunyuan": {"rope_scaling": {"alpha": 1.0, "factor": 1.0, "type": "dynamic"}},
    "jamba": {"layers_block_type": ["attention", "mamba"] * 2, "expert_layer_offset": 0, "expert_layer_period": 1},
    "kimi_k3": _MLA | {
        "linear_attn_config": _LINEAR, "num_experts": 8, "num_experts_per_token": 2, "num_key_value_heads": 4,
        "activation_situ_beta": 4.0,
    },
    "kimi_linear": _MLA | {"linear_attn_config": _LINEAR, "num_experts_per_token": 2, "num_key_value_heads": 4},
    "kimi_vl": _GROUPS | {"n_group": 1, "topk_group": 1},
    "kolibri1": {"layer_types": _FULL},
    "laguna": {"layer_types": _FULL},
    "lfm2": {
        "layer_types": ["conv", "full_attention"] * 2, "conv_L_cache": 3, "block_dim": 256, "block_ff_dim": 256,
        "block_multiple_of": 64,
    },
    "lfm2_moe": {"layer_types": ["conv", "full_attention"] * 2, "conv_L_cache": 3},
    "llada2_moe": _GROUPS,
    "llama4": {"interleave_moe_layer_step": 1, "attention_chunk_size": 64, "num_experts_per_tok": 1},
    "longcat_flash": {"zero_expert_type": "identity", "mla_scale_q_lora": True, "mla_scale_kv_lora": True},
    "longcat_flash_sparse": _MLA | {"index_n_heads": 2, "index_head_dim": 64, "index_topk": 16},
    "mellum": {"layer_types": _FULL, "rope_parameters": {"full_attention": _ROPE}},
    "mimo_v2_flash": {"moe_layer_freq": [0, 1, 1, 1], "hybrid_layer_pattern": [0, 1, 0, 1]},
    "minimax_m3_vl": {"moe_layer_freq": [0, 1, 1, 1], "pack_shared_expert": False},
    "mistral4": _MLA | {
        "model_type": "mistral4", "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2,
        "moe_intermediate_size": 128, "first_k_dense_replace": 1,
        "rope_parameters": _ROPE | {"llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 2048},
    },
    "muse_spark": {
        "rope_parameters": _ROPE, "layer_rope_theta": [1e4] * LAYERS, "layer_types": _FULL, "num_shared_experts": 0,
        "moe_hidden_size": 256, "final_logit_softcapping": 30.0,
    },
    "omoikane": {
        "moe_config": {
            "n_routed_experts": 16, "moe_intermediate_size": 128, "group_limited_routing": {"n_group": 4, "topk_group": 2},
        },
        "dense_layer_indices": [0], "mla_layer_indices": [3],
    },
    "qwen3_5_moe": _GATED,
    "qwen4": _QWEN4, "qwen4_text": _QWEN4, "qwen4_exp": _QWEN4, "qwen4_moe": _QWEN4, "qwen4_moe_text": _QWEN4,
    "raon1_mini": {
        "rda_config": {"rda_layers": [1, 2, 3], "mla_layers": [4]}, "rda_decay_rank": 32, "num_experts_per_token": 2,
    },
}
_SHARED_BLOCK = re.compile(r"(?m)^(?!class ).*SwitchGLU\(")
_OTHER_BLOCK = re.compile(r"\bSwitchMLP\(|SwitchLinear\(|class (Experts|SparseMoeBlock)\(")
_IMAGES = types.SimpleNamespace(
    vision_config=types.SimpleNamespace(spatial_merge_size=2), image_token_id=500, video_token_id=501,
    vision_start_token_id=502,
)


def families(library: str) -> list[str]:
    """The families of this engine whose code makes the shared block of experts, or one derived from it."""
    return sorted(family for family, code in _codes(library).items() if _SHARED_BLOCK.search(code))


def other_families(library: str) -> list[str]:
    """Those that make their experts in another way."""
    return sorted(
        family for family, code in _codes(library).items() if _OTHER_BLOCK.search(code) and not _SHARED_BLOCK.search(code)
    )


def _codes(library: str) -> dict[str, str]:
    folder = Path(importlib.import_module(f"{library}.models").__file__).parent
    codes: dict[str, str] = {}
    for path in sorted(folder.rglob("*.py")):
        family = path.relative_to(folder).parts[0].removesuffix(".py")
        codes[family] = codes.get(family, "") + path.read_text(encoding="utf-8")
    del codes["switch_layers"]  # The shared blocks themselves.
    return codes


def tiny_model(library: str, family: str) -> Any:
    """Raises: RuntimeError, with what each way to build it answered."""
    home = "mistral3" if (library, family) == ("mlx_vlm", "mistral4") else family  # It has no class of its own there.
    package = f"{library}.models.{home}"
    modules = [importlib.import_module(package)]
    if library == "mlx_vlm":
        modules = [_module(f"{package}.language"), *modules, _module(f"{package}.config")]
    # In mlx-lm "Model" makes the cache; in mlx-vlm it adds the images.
    order = ("Model", "LanguageModel") if library == "mlx_lm" else ("LanguageModel", "Model")
    problems = []
    kinds = ("ModelArgs", "TextArgs") if library == "mlx_lm" else ("TextConfig", "ModelConfig")
    for config in _classes(modules, kinds, dataclasses.is_dataclass):
        for model in _classes(modules, order, inspect.isclass):
            for more in ((_IMAGES,), ()):
                try:
                    return _ready(model(_settings(config, family), *more))
                except Exception as error:  # Another pair of classes may be the right one.
                    problems.append(f"{config.__name__}, {model.__name__}: {type(error).__name__} {error}")
    raise RuntimeError(f"{library} {family}: {problems}")


def _module(name: str) -> Any:
    """Some families have no file of this name."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        return None


def _classes(modules: list[Any], names: tuple[str, ...], is_right: Any) -> list[Any]:
    found = [getattr(module, name, None) for name in names for module in modules]
    return list(dict.fromkeys(one for one in found if one is not None and is_right(one)))


def _settings(config: Any, family: str) -> Any:
    own = _OWN_SETTINGS.get(family, {})
    given = {}
    for field in dataclasses.fields(config):
        needed = field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
        size = next((value for name, value in _SIZES if re.search(name, field.name)), ...)
        is_number = type(field.default) in (int, float) or "int" in str(field.type)
        if field.name == "text_config":
            text = getattr(importlib.import_module(config.__module__), "TextArgs", None)
            given[field.name] = dataclasses.asdict(_settings(text, family)) if text else None
        elif field.name in own:
            given[field.name] = own[field.name]
        elif size is not ... and (needed or is_number and size is not None):
            given[field.name] = size
        elif needed:
            given[field.name] = _any_value(str(field.type), field.name)
    return config(**given)


def _any_value(kind: str, name: str) -> Any:
    if "bool" in kind:
        return False
    if "Optional" in kind or "None" in kind:
        return None
    for word, value in (("ict", {}), ("ist", []), ("float", 1.0), ("int", 2)):
        if word in kind:
            return value
    return "silu" if "act" in name else "sigmoid"


def _can_shrink(path: str, layer: Any) -> bool:
    # Ernie 5.5 reads the weights of its "compressor" itself. Qwen models keep the scores of their experts whole.
    return hasattr(layer, "to_quantized") and layer.weight.shape[-1] % 64 == 0 and "compressor" not in path and not path.endswith("mlp.gate")


def _ready(model: Any) -> Any:
    """Compressed to 4 bits, as the models that people download."""
    import mlx.core as mx
    import mlx.nn as nn

    model.set_dtype(mx.bfloat16)
    # One small layer has a format of its own, as in many models.
    nn.quantize(model, 64, 4, class_predicate=lambda path, layer: _can_shrink(path, layer) and (
        {"group_size": 32, "bits": 8} if path.endswith("shared_expert_gate") else True
    ))
    model.eval()
    return model


def write_one_token(library: str, model: Any, seen: dict[str, Any]) -> None:
    """Read a short question, then write one token. Only what the token used stays in `seen`."""
    import mlx.core as mx

    owner = next((one for one in (model, getattr(model, "language_model", None)) if hasattr(one, "make_cache")), None)
    if owner is not None:
        cache = owner.make_cache()
    else:
        cache = [importlib.import_module(f"{library}.models.cache").KVCache() for _ in range(LAYERS)]
    for tokens in ([[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]], [[7]]):
        seen.clear()
        answer = model(mx.array(tokens), cache=cache)
        mx.eval(getattr(answer, "logits", answer))


def look(library: str, also: list[str]) -> dict[str, dict[str, Any]]:
    """What each family does for one token. To run in a process of its own: it changes the engine."""
    from orchestrator import engine_fused, fused_connections, fused_expert_blocks, fused_experts

    seen: dict[str, Any] = {}
    shared, program = importlib.import_module(f"{library}.models.switch_layers").SwitchGLU, fused_experts.fused
    ordinary = shared.__call__
    listed = engine_fused._BLOCKS_IN_MLX_LM if library == "mlx_lm" else engine_fused._BLOCKS_IN_MLX_VLM
    whole = [getattr(importlib.import_module(module), name) for module, name, _names in listed]
    whole = {block: block.__call__ for block in whole}
    for part, module in (("experts", fused_experts), ("connections", fused_connections), ("whole", fused_expert_blocks)):
        module.fused = _noted(module.fused, part, seen)
    if library == "mlx_lm":
        engine_fused.install_in_mlx_lm()
    else:
        engine_fused.install_in_mlx_vlm("qwen4_moe")  # Not qwen4_exp: this one was forgotten once (MLX-284).
    report = {}
    for family in dict.fromkeys([*families(library), *also]):
        try:
            model = tiny_model(library, family)
            write_one_token(library, model, seen)
        except Exception as error:  # The report says it, and the other families are still looked at.
            report[family] = {"error": f"{type(error).__name__}: {error}"}
            continue
        blocks = [one for _, one in model.named_modules() if isinstance(one, shared)]
        report[family] = {"blocks": len(blocks), **{part: [*done] for part, done in seen.items()}}
        if blocks and all(seen.get("experts", seen.get("whole", [False]))):
            report[family]["same"] = _is_same(program, ordinary, blocks[0])
        if "whole" in seen:
            kind, block = next((kind, one) for _, one in model.named_modules() for kind in whole if isinstance(one, kind))
            seen["whole"].clear()
            report[family]["difference"] = _difference(block, whole[kind])
            report[family]["every length"] = all(seen["whole"])  # The long texts too (MLX-288).
    return report


def _is_same(program: Any, ordinary: Any, block: Any) -> bool:
    """The numbers of the programs are those of the engine, to the last bit."""
    import mlx.core as mx

    mx.random.seed(286)
    x = (mx.random.normal((1, 1, block.gate_proj.input_dims)) * 30).astype(mx.bfloat16)
    chosen = mx.array([[[1, 0, 3]]])
    return mx.array_equal(program(block, x, chosen), ordinary(block, x, chosen)).item()


def _difference(block: Any, ordinary: Any) -> float:
    """The largest one between the whole block of experts and what the engine answers, next to the largest number."""
    import mlx.core as mx

    mx.random.seed(287)
    found = []
    for shape in ((1, 1), (1, 2), (4, 1), (2, 4), (1, 64), (3, 40)):
        x = mx.random.normal((*shape, 256)).astype(mx.bfloat16)
        expected, answer = ordinary(block, x).astype(mx.float32), block(x).astype(mx.float32)
        apart = mx.abs(expected - answer).max(axis=-1) * _is_clear(block, x)
        found.append((apart.max() / mx.abs(expected).max()).item())
    return max(found)


def _is_clear(block: Any, x: Any) -> Any:
    """False where the last chosen expert and the next one have the same score, but for a rounding: both are right."""
    import mlx.core as mx

    scores = mx.sort(block["router" if "router" in block else "gate"](x).astype(mx.float32), axis=-1)
    routes = next(getattr(block, name) for name in ("top_k", "num_experts_per_tok") if hasattr(block, name))
    return scores[..., -routes] - scores[..., -routes - 1] > 0.02


def _noted(program: Any, part: str, seen: dict[str, Any]) -> Any:
    def _call(block: Any, x: Any, *more: Any, **named: Any) -> Any:
        done = program(block, x, *more, **named)
        seen.setdefault(part, []).append(done is not None)
        return done

    return _call


if __name__ == "__main__":
    print(json.dumps(look(sys.argv[1], sys.argv[2:])))
