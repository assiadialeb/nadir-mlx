"""The accelerator (MTP) that some models carry inside, where mlx-vlm does not look for it (MLX-277).

mlx-vlm expects it under ``mtp.``. Some models have it under ``language_model.mtp.``, with the rest of their text part.
For Gemma 4, mlx-vlm only knows an accelerator with a folder of its own, and refuses the model that has one inside.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any

from orchestrator.native_mtp import INNER_PREFIX, has_gemma4_drafter, has_inner_drafter, model_type_of

logger = logging.getLogger(__name__)

_TEXT_PART = "language_model."
_MTP = "mtp."


def install_in_mlx_vlm(folder: Path) -> None:
    if not has_inner_drafter(folder):
        return
    try:
        split = importlib.import_module("mlx_vlm.speculative.drafters.mtp_split")
        model_type = model_type_of(folder)
        if has_gemma4_drafter(folder):
            _leave_it_out(importlib.import_module(f"mlx_vlm.models.{model_type}").Model)
            splitter = _gemma4(split.MTPSplitter)
        else:
            module, reader = split.MTP_SPLITTERS[model_type].split(":")
            splitter = _inner(getattr(importlib.import_module(module), reader))
        globals()["InnerSplitter"] = splitter
        # mlx-vlm looks for the name of the text part first.
        for name in {f"{model_type}_text"} & set(split.MTP_SPLITTERS) | {model_type}:
            split.MTP_SPLITTERS[name] = f"{__name__}:InnerSplitter"
    except (ImportError, AttributeError, KeyError):
        logger.warning("This model carries an accelerator that this mlx-vlm cannot read: it may not start.")


def _leave_it_out(model: Any) -> None:
    sanitize = model.sanitize

    def _sanitize(self: Any, weights: dict[str, Any]) -> Any:
        return sanitize(self, {name: value for name, value in weights.items() if not name.startswith(INNER_PREFIX)})

    model.sanitize = _sanitize


def _shorter(names: dict[str, Any] | None, start: str) -> dict[str, Any]:
    return {name.removeprefix(start): value for name, value in (names or {}).items()}


def _inner(base: Any) -> Any:
    """The reader of mlx-vlm, with the names that it expects."""

    class InnerSplitter(base):
        def select_keys(self, key: str, text_config: dict[str, Any]) -> bool:
            return key.startswith(INNER_PREFIX)

        def rename(self, tensors: dict[str, Any], text_config: dict[str, Any]) -> dict[str, Any]:
            return super().rename(_shorter(tensors, _TEXT_PART), text_config)

        def quantization_from_source(self, tensors: dict[str, Any], source_config: dict[str, Any]) -> Any:
            bits = _shorter(source_config.get("quantization"), _TEXT_PART)
            return super().quantization_from_source(tensors, source_config | {"quantization": bits or None})

    return InnerSplitter


def _gemma4(base: Any) -> Any:
    class Gemma4Splitter(base):
        output_model_type = "gemma4_assistant"

        def rename(self, tensors: dict[str, Any], text_config: dict[str, Any]) -> dict[str, Any]:
            return _shorter(tensors, _MTP)

        def quantization_from_source(self, tensors: dict[str, Any], source_config: dict[str, Any]) -> Any:
            is_compressed = any(name.endswith(".scales") for name in tensors)
            return _shorter(source_config.get("quantization"), _MTP) if is_compressed else None

        def prepare(self, source_path: Path, **options: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            config, weights = super().prepare(source_path, **options)
            compression = {key: config[key] for key in ("quantization", "quantization_config") if key in config}
            return config["text_config"]["mtp_assistant_config"] | compression, weights

    return _inner(Gemma4Splitter)
