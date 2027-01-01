"""LoRA files of an image model: each one adds a style or a subject, with its strength (MLX-316)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

LORAS = "loras"
# Below zero, the engine does the opposite of the style.
_MOST = 4
# The families of images whose engine takes LoRA files.
FAMILIES = frozenset({"flux1", "flux2", "z_image", "qwen_image"})


def _one(given: Any, root: Path) -> dict[str, Any]:
    """A LoRA with its whole path."""
    lora = {"path": given} if isinstance(given, str) else given
    if not isinstance(lora, dict) or not isinstance(lora.get("path"), str) or lora.keys() - {"path", "scale"}:
        raise ValueError(f'{LORAS}: write each file as {{"path": "loras/style.safetensors", "scale": 1}}.')
    scale = lora.get("scale", 1)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not -_MOST <= scale <= _MOST:
        raise ValueError(f"{LORAS}: the scale of '{lora['path']}' must be a number from -{_MOST} to {_MOST}.")
    path = (root / lora["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{LORAS}: '{lora['path']}' must be in the models folder.")
    if path.suffix != ".safetensors" or not path.is_file():
        raise ValueError(f"{LORAS}: '{lora['path']}' is not a .safetensors file of the models folder.")
    return {"path": str(path), "scale": float(scale)}


def read_loras(given: Any, root: Path) -> list[dict[str, Any]]:
    """The LoRA files of the options, with their whole paths.

    Raises:
        ValueError: with a message for the user.
    """
    if not isinstance(given, list):
        raise ValueError(f"{LORAS}: write a list of files.")
    return [_one(lora, root.resolve()) for lora in given]
