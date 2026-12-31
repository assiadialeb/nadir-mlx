"""The compressed versions of Mistral 5 (MLX-188).

mlx-vlm reads Mistral 5 as Mistral publishes it. The converted versions, named ``mistral_large5``, have the same data
with other names, and several tables in one. They are read here with the model of mlx-vlm, which stays the only one.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any

from orchestrator.model_utils import MISTRAL5_CONVERTED, get_model_type
from orchestrator.native_mtp import INNER_PREFIX

logger = logging.getLogger(__name__)

_LAYERS = "language_model.model.layers."
_NAMES = (
    ("input_layernorm.", "attention_norm."), ("post_attention_layernorm.", "ffn_norm."),
    ("attention_wide_residual.", "attention_connection."), ("ffn_wide_residual.", "ffn_connection."),
    ("mlp.shortcut_wide_residual.", "shortcut_moe_reader."), ("mlp.shortcut_norm.", "ffn.shortcut_moe_pre_norm."),
    ("mlp.switch_mlp.w1.", "ffn.experts.fc1."), ("mlp.switch_mlp.w2.", "ffn.experts.fc2."), ("mlp.", "ffn."),
    ("self_attn.o_proj.", "attention.wo."), ("self_attn.o_norm.weight", "attention.o_norm"),
    ("self_attn.conv1d.", "attention.conv."), ("self_attn.", "attention."),
)
_OTHER_NAMES = (
    ("vision_tower.", "vision_tower.vision_model."), ("multi_modal_projector.norm.", "pre_mm_projector_norm."),
    ("multi_modal_projector.patch_merger.", "patch_merger."),
    ("multi_modal_projector.linear_1.", "vision_language_adapter.w_in."),
    ("multi_modal_projector.linear_2.", "vision_language_adapter.w_out."),
)
_DRAFTER_NAMES = (("norm_e.", "pre_fc_norm_embedding."), ("norm_h.", "pre_fc_norm_hidden."), ("eagle_linear.", "fc."))


def install_in_mlx_vlm(folder: Path) -> None:
    if get_model_type(folder) != MISTRAL5_CONVERTED:
        return
    utils = importlib.import_module("mlx_vlm.utils")
    split = importlib.import_module("mlx_vlm.speculative.drafters.mtp_split")
    load_config = utils.load_config

    def _load_config(model_path: Any, **options: Any) -> dict[str, Any]:
        config = load_config(model_path, **options)
        return translate_config(config) if config.get("model_type") == MISTRAL5_CONVERTED else config

    utils.load_config = split.load_config = _load_config
    utils.AutoProcessor = _processor_reader(utils.AutoProcessor)
    model = importlib.import_module("mlx_vlm.models.mistral5.mistral5")
    sanitize = model.sanitize_consolidated

    def _sanitize(weights: dict[str, Any], config: Any) -> dict[str, Any]:
        without_drafter = {name: value for name, value in weights.items() if not name.startswith(INNER_PREFIX)}
        return sanitize(translate(without_drafter, vars(config.text_config)), config)

    model.sanitize_consolidated = _sanitize
    _accept_compressed_tables()
    globals()["ConvertedSplitter"] = _splitter(split.MTPSplitter)
    split.MTP_SPLITTERS["mistral5"] = f"{__name__}:ConvertedSplitter"


def translate_config(config: dict[str, Any]) -> dict[str, Any]:
    """The settings, as mlx-vlm writes them for Mistral 5."""
    old, vision = config["text_config"], config["vision_config"]
    same = (
        "hidden_size", "intermediate_size", "vocab_size", "num_attention_heads", "num_key_value_heads", "head_dim",
        "hybrid_layer_pattern", "rms_norm_eps", "max_position_embeddings",
    )
    text = {name: old[name] for name in same} | {
        "model_type": "mistral5",
        "num_residuals": old["num_residual_streams"],
        "max_forget": old["wide_residual_max_forget"],
        "squared_relu_tanh_clamp_scale": old["activation_tanh_clamp_scale"],
        "mtp": old.get("mtp_config"),
        "gdp": {
            "n_qk_heads": old["linear_num_key_heads"], "n_v_heads": old["linear_num_value_heads"],
            "qk_head_dim": old["linear_key_head_dim"], "v_head_dim": old["linear_value_head_dim"],
            "num_householder": old["linear_num_householder"], "conv_kernel_size": old["linear_conv_kernel_dim"],
            "decay": {"lower_bound": old["linear_decay_lower_bound"]},
        },
        "dsa": {
            "topk": old["index_topk"], "n_heads": old["index_n_heads"], "head_dim": old["index_head_dim"],
            "norm_eps": old["indexer_norm_eps"], "fp8_indexer": True, "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": old["n_routed_experts"], "num_experts_per_tok": old["num_experts_per_tok"],
            "expert_hidden_dim": old["moe_intermediate_size"], "expert_latent_dim": old["moe_latent_size"],
            "routed_scale": old["routed_scaling_factor"], "router_bias_space": old["router_bias_space"],
        },
    }
    new = {
        "model_type": "mistral5", "text_config": text, "vision_config": vision,
        "spatial_merge_size": config["spatial_merge_size"], "image_token_id": config["image_token_index"],
        "eos_token_id": config["eos_token_id"],
    }
    if "quantization" in config:
        new["quantization"] = translate(config["quantization"], text)
    return new


def _rename(name: str, names: tuple[tuple[str, str], ...]) -> str:
    for old, new in names:
        if name.startswith(old):
            return new + name[len(old):]
    return name


def _parts(text: dict[str, Any]) -> dict[str, tuple[tuple[str, int | None, int | None], ...]]:
    """The tables that hold several ones: the name of each, and its rows."""
    heads, queries = text["gdp"]["n_qk_heads"], text["num_attention_heads"] * text["head_dim"]
    gate = text["gdp"]["n_v_heads"] * text["gdp"]["v_head_dim"]
    return {
        "attention.wqkv_gate": (("qkv", None, -gate), ("wo_gate", -gate, None)),
        "attention.w_decay_beta": (("w_decay", None, heads), ("w_beta", heads, None)),
        "attention.qkv_proj": (
            ("wq", None, queries), ("wk", queries, queries + text["head_dim"]), ("wv", queries + text["head_dim"], None),
        ),
    }


def translate(items: dict[str, Any], text: dict[str, Any], layers: str = _LAYERS) -> dict[str, Any]:
    """Data, or settings of the compression, with the names of mlx-vlm. Its own names stay as they are."""
    parts, new = _parts(text), {}
    for name, value in items.items():
        if not name.startswith(layers):
            new[_rename(name, _OTHER_NAMES)] = value
            continue
        number, _, rest = name.removeprefix(layers).partition(".")
        rest = _rename(rest + ".", _NAMES).removesuffix(".")
        table = next((table for table in parts if rest == table or rest.startswith(f"{table}.")), None)
        if table is None:
            new[f"{layers}{number}.{rest}"] = value
            continue
        for part, start, end in parts[table]:
            piece = value if isinstance(value, (dict, bool)) else value[start:end]
            new[f"{layers}{number}.attention.{part}{rest.removeprefix(table)}"] = piece
    return new


def _accept_compressed_tables() -> None:
    """Mistral only publishes one compression, for the experts. The others are found here."""
    mx, nn = importlib.import_module("mlx.core"), importlib.import_module("mlx.nn")
    language = importlib.import_module("mlx_vlm.models.mistral5.language")

    def _with_compression(self: Any, group_size: int, bits: int, mode: str = "affine", **_options: Any) -> Any:
        if (group_size, bits, mode) != (self.group_size, self.bits, self.mode):
            count, rows, _ = self.weight.shape
            empty = mx.zeros((count, rows, self.input_dims))
            self.weight, self.scales, *biases = mx.quantize(empty, group_size=group_size, bits=bits, mode=mode)
            self.biases = biases[0] if biases else None
            self.group_size, self.bits, self.mode = group_size, bits, mode
        return self

    class CompressedExperts(language.QuantizedSwitchLinear):
        to_quantized = _with_compression

    class PreciseHead(nn.QuantizedLinear):
        """The scores of the words need 32 bits, like in the version of Mistral."""

        def __call__(self, x: Any) -> Any:
            return super().__call__(x.astype(mx.float32))

    language.QuantizedSwitchLinear = CompressedExperts
    language.ExpertLinear.to_quantized = _with_compression
    language.OutputProjection.to_quantized = lambda self, group_size, bits, mode="affine", **_options: (
        PreciseHead.from_linear(self, group_size, bits, mode)
    )


def _splitter(base: Any) -> Any:
    """The accelerator, which these versions carry with the text part."""

    def _names(items: dict[str, Any], text: dict[str, Any]) -> dict[str, Any]:
        """Without the start, and without what is not in the accelerator. The general settings have no start."""
        renamed = translate(items, text, f"{INNER_PREFIX}layers.").items()
        own = {name.removeprefix(INNER_PREFIX): value for name, value in renamed if not name.startswith(_LAYERS)}
        return {_rename(name, _DRAFTER_NAMES): value for name, value in own.items()}

    class ConvertedSplitter(base):
        output_model_type = "mistral5_mtp"

        def select_keys(self, key: str, text_config: dict[str, Any]) -> bool:
            return key.startswith(INNER_PREFIX)

        def depth(self, text_config: dict[str, Any]) -> int:
            return text_config["mtp"]["depth"]

        def run_sanitize(self, tensors: dict[str, Any], text_config: dict[str, Any]) -> dict[str, Any]:
            weights = importlib.import_module("mlx_vlm.models.mistral5.weights")
            return weights.partition_experts(_names(tensors, text_config), text_config["moe"])

        def quantization_from_source(self, tensors: dict[str, Any], source_config: dict[str, Any]) -> Any:
            bits = source_config.get("quantization")
            return bits and _names(bits, source_config["text_config"])

    return ConvertedSplitter


def _processor_reader(original: Any) -> Any:
    """How mlx-vlm writes the messages and the images of Mistral 5, with the words of the converted version."""

    class Reader(original):
        @classmethod
        def from_pretrained(cls, folder: Any, **options: Any) -> Any:
            if get_model_type(folder) != MISTRAL5_CONVERTED:
                return original.from_pretrained(folder, **options)
            return _processor(Path(folder))

    return Reader


def _processor(folder: Path) -> Any:
    from tokenizers import Tokenizer, normalizers
    from transformers import PreTrainedTokenizerFast

    mistral5 = importlib.import_module("mlx_vlm.models.mistral5.processing_mistral5")
    config = importlib.import_module("mlx_vlm.utils").load_config(folder)
    words = Tokenizer.from_file(str(folder / "tokenizer.json"))
    # The template of mlx-vlm hides the marks that a user writes. They come back here, as plain text.
    words.normalizer = normalizers.Sequence([normalizers.Replace(f"{mark}\u2060", mark) for mark in ("[", "<")])
    vision, merge = config["vision_config"], config["spatial_merge_size"]
    template = {"chat_template": mistral5.CHAT_TEMPLATE}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=words, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>",
        padding_side="left", model_input_names=["input_ids", "attention_mask"], **template,
    )
    images = mistral5.Mistral5ImageProcessor(
        size={"longest_edge": vision["image_size"]}, patch_size=vision["patch_size"] * merge,
    )
    processor = mistral5.Mistral5Processor(
        image_processor=images, tokenizer=tokenizer, patch_size=vision["patch_size"], spatial_merge_size=merge, **template,
    )
    processor.config = mistral5.ModelConfig.from_dict(config)
    return processor
