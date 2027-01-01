"""Launch mlx_vlm.server with local model aliases for OpenAI-compatible clients."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

from orchestrator import (
    engine_awake,
    engine_checks,
    engine_copies,
    engine_fused,
    engine_gemma3,
    engine_guesses,
    engine_inner_drafter,
    engine_known_question,
    engine_light_head,
    engine_memory,
    engine_mistral5,
    engine_mtp,
    engine_prompts,
    engine_sampling,
    engine_talks,
    engine_translation,
    experts_on_disk,
    tables_on_disk,
)
from orchestrator.model_utils import get_model_type, requires_relaxed_weight_loading
from orchestrator.engine_priority import answer_before_background_work
from orchestrator.model_code import refuse_model_code
from orchestrator.tokenizer_compat import install_auto_fix_mistral_regex


def _parse_cli_arg(argv: list[str], flag: str) -> str | None:
    for index, arg in enumerate(argv):
        if arg == flag and index + 1 < len(argv):
            value = argv[index + 1].strip()
            return value or None
    return None


def _strip_cli_flag(flag: str) -> None:
    """Remove a custom orchestrator flag before delegating to mlx_vlm CLI parsing."""
    index = 1
    while index < len(sys.argv):
        if sys.argv[index] != flag:
            index += 1
            continue
        del sys.argv[index]
        if index < len(sys.argv) and not sys.argv[index].startswith("-"):
            del sys.argv[index]


def _parse_model_path(argv: list[str]) -> Path | None:
    for index, arg in enumerate(argv):
        if arg == "--model" and index + 1 < len(argv):
            return Path(argv[index + 1]).resolve()
    return None


def _install_relaxed_weight_loading_patch(model_path: Path) -> None:
    """Allow mlx_vlm to ignore redundant tensors on mlx-community Gemma 4 weights."""
    if not requires_relaxed_weight_loading(model_path):
        return

    import mlx.nn as nn
    import mlx_vlm.utils as utils

    if getattr(utils.load_model, "_nadir_relaxed_weights", False):
        return

    original_load_model = utils.load_model
    original_load_weights = nn.Module.load_weights

    def relaxed_load_weights(module: nn.Module, weights: Any, strict: bool = True) -> None:
        original_load_weights(module, weights, strict=False)

    def load_model_with_relaxed_weights(model_dir: Path, lazy: bool = False, **kwargs: Any):
        nn.Module.load_weights = relaxed_load_weights
        try:
            return original_load_model(model_dir, lazy, **kwargs)
        finally:
            nn.Module.load_weights = original_load_weights

    load_model_with_relaxed_weights._nadir_relaxed_weights = True
    utils.load_model = load_model_with_relaxed_weights


def _install_model_alias_patch(local_model_path: Path, api_model_id: str | None = None) -> None:
    """Map client-facing model names to the preloaded local directory."""
    resolved_path = str(local_model_path)
    folder_name = local_model_path.name
    aliases = {
        "default_model": resolved_path,
        folder_name: resolved_path,
    }
    if api_model_id:
        aliases[api_model_id] = resolved_path

    app_module = importlib.import_module("mlx_vlm.server.app")
    original_get_cached_model = app_module.get_cached_model
    inherit_adapter = app_module._INHERIT_ADAPTER

    def get_cached_model_with_aliases(
        model_path: str,
        adapter_path=inherit_adapter,
        *,
        model_kind: str = "auto",
        **kwargs: Any,
    ):
        resolved = aliases.get(model_path, model_path)
        if not Path(resolved).is_dir() and Path(model_path).is_dir():
            resolved = str(Path(model_path).resolve())
        return original_get_cached_model(
            resolved,
            adapter_path,
            model_kind=model_kind,
            **kwargs,
        )

    app_module.get_cached_model = get_cached_model_with_aliases

    server_module = importlib.import_module("mlx_vlm.server")
    server_module.get_cached_model = get_cached_model_with_aliases

    openai_module = importlib.import_module("mlx_vlm.server.openai")
    if openai_module.get_cached_model is not None:
        openai_module.get_cached_model = get_cached_model_with_aliases

    anthropic_module = importlib.import_module("mlx_vlm.server.anthropic")
    if anthropic_module.get_cached_model is not None:
        anthropic_module.get_cached_model = get_cached_model_with_aliases


def _install_json_format() -> None:
    from mlx_lm.tokenizer_utils import _infer_thinking

    from orchestrator.json_format import install_in_mlx_vlm

    generation = importlib.import_module("mlx_vlm.server.generation")
    engine_mtp.answer_json_without_draft_in_mlx_vlm(generation)
    install_in_mlx_vlm(
        importlib.import_module("mlx_vlm.server.app"),
        generation,
        importlib.import_module("mlx_vlm.tools"),
        _infer_thinking,
    )


def _configure_prompt_cache(max_bytes: str | None) -> None:
    """Set the prefix cache of mlx-vlm, in memory only. Without a size it stays off."""
    os.environ["APC_ENABLED"] = "1" if max_bytes else "0"
    # On by default in mlx-vlm: it would keep the conversations on the disk.
    os.environ["APC_DISK_ENABLED"] = "0"
    if max_bytes:
        os.environ["APC_MEMORY_MAX_GB"] = str(int(max_bytes) / 1024**3)
        os.environ.update(engine_talks.LIMITS)
        # The end of a prompt opens the answer, and changes in the next message. With 1, the default,
        # the state is kept after it and is lost: only the marks set every 2048 tokens are found again.
        os.environ["APC_CHECKPOINT_GUARD_TOKENS"] = "32"


def _set_reasoning_marks(model_type: str | None) -> None:
    """Tell mlx-vlm where the reasoning of Gemma 4 starts and ends: it looks for ``<think>``, and never limits it."""
    if (model_type or "").startswith("gemma4"):
        os.environ["MLX_VLM_THINKING_START_TOKEN"] = "<|channel>"
        os.environ["MLX_VLM_THINKING_END_TOKEN"] = "<channel|>"


def main() -> None:
    refuse_model_code(sys.argv)
    answer_before_background_work()
    install_auto_fix_mistral_regex()

    argv = sys.argv[1:]
    model_path = _parse_model_path(argv)
    if model_path is None:
        raise SystemExit("Missing required argument: --model <local_model_path>")

    model_path = model_path.resolve()
    api_model_id = (
        _parse_cli_arg(argv, "--model-id")
        or os.environ.get("NADIR_GATEWAY_ALIAS", "").strip()
        or None
    )
    _strip_cli_flag("--model-id")
    _configure_prompt_cache(_parse_cli_arg(argv, "--prompt-cache-bytes"))
    _strip_cli_flag("--prompt-cache-bytes")
    chosen = engine_sampling.take_flags(sys.argv, tuple(engine_sampling.FLAGS))

    for index, arg in enumerate(sys.argv[1:], start=1):
        if arg == "--model" and index + 1 < len(sys.argv):
            sys.argv[index + 1] = str(model_path)
            break

    os.environ["MLX_VLM_PRELOAD_MODEL"] = str(model_path)
    _install_relaxed_weight_loading_patch(model_path)
    _install_model_alias_patch(model_path, api_model_id)
    _install_json_format()
    _set_reasoning_marks(get_model_type(model_path))
    engine_gemma3.install_in_mlx_vlm(model_path)
    engine_mistral5.install_in_mlx_vlm(model_path)
    engine_talks.install_in_mlx_vlm()
    engine_translation.install_in_mlx_vlm(model_path)
    engine_inner_drafter.install_in_mlx_vlm(model_path)
    engine_prompts.install_in_mlx_vlm(get_model_type(model_path))
    engine_memory.install_in_mlx_vlm()
    os.environ.update(engine_prompts.choose_pieces(get_model_type(model_path), _parse_cli_arg(argv, "--prefill-step-size")))
    engine_checks.install_in_mlx_vlm(get_model_type(model_path))
    engine_fused.install_in_mlx_vlm(get_model_type(model_path))
    engine_guesses.install_in_mlx_vlm()
    engine_light_head.install_in_mlx_vlm()
    engine_known_question.install_in_mlx_vlm()
    engine_copies.install_in_mlx_vlm()
    engine_awake.install_in_mlx_vlm()
    tables_on_disk.install_in_mlx_vlm()
    experts_on_disk.install_in_mlx_vlm(model_path)
    engine_sampling.install_in_mlx_vlm(importlib.import_module("mlx_vlm.server.request_normalization"), chosen)

    from mlx_vlm.server.cli import main as server_main

    server_main()


if __name__ == "__main__":
    main()
