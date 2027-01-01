"""The Gemma 3 models published without their image part, in the server of mlx-vlm (MLX-319).

mlx-vlm knows the text part alone under another name, ``gemma3_text``. Four things are missing for the published files:
this name, the stretch of the positions, that mlx-vlm only reads under its old name, a compressed table of words shared
with the output, and the mark that ends an answer, that some of these models do not declare.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from orchestrator.model_utils import get_model_type

_COMPLETE = "gemma3"
_END = "<end_of_turn>"
_WORDS, _OUTPUT = "language_model.model.embed_tokens.", "language_model.lm_head."


def install_in_mlx_vlm(folder: Path) -> None:
    if get_model_type(folder) != _COMPLETE:
        return
    utils = importlib.import_module("mlx_vlm.utils")
    language = importlib.import_module("mlx_vlm.models.gemma3.language").LanguageModel
    load_config, sanitize = utils.load_config, language.sanitize

    def _load_config(model_path: Any, **options: Any) -> dict[str, Any]:
        config = load_config(model_path, **options)
        return readable_config(config) if config.get("model_type") == _COMPLETE else config

    utils.load_config = _load_config
    language.sanitize = lambda self, weights: with_output(sanitize(self, weights))
    # Without images, the words are enough: the files for the images are not there.
    reads_images = _load_config(folder).get("vision_config")
    words = utils.AutoProcessor if reads_images else importlib.import_module("transformers").AutoTokenizer
    utils.AutoProcessor = _with_end(words)


def readable_config(config: dict[str, Any]) -> dict[str, Any]:
    """The settings of a Gemma 3, as mlx-vlm reads them."""
    text = dict(config.get("text_config") or {})
    stretch = (text.get("rope_parameters") or {}).get("full_attention")
    if stretch and not text.get("rope_scaling"):
        text["rope_scaling"] = stretch
    if config.get("vision_config"):
        return {**config, "text_config": text}
    return {**{key: value for key, value in config.items() if key != "text_config"}, **text, "model_type": "gemma3_text"}


def with_output(weights: dict[str, Any]) -> dict[str, Any]:
    """A compressed table has three parts. The output uses them all, or has its own."""
    shared = {_OUTPUT + name.removeprefix(_WORDS): value for name, value in weights.items() if name.startswith(_WORDS)}
    return {**shared, **weights}


def _with_end(original: Any) -> Any:
    class Reader(original):
        @classmethod
        def from_pretrained(cls, *names: Any, **options: Any) -> Any:
            reader = original.from_pretrained(*names, **options)
            words = getattr(reader, "tokenizer", reader)
            reader.additional_eos_token_ids = (words.convert_tokens_to_ids(_END),)
            return reader

    return Reader
