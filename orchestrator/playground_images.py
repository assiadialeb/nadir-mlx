"""Images of the Playground: from the page to an Image model, through the gateway (MLX-176)."""

from __future__ import annotations

import base64
import struct
from collections.abc import Iterator
from typing import Any

import httpx

from orchestrator.models import InferenceInstance
from orchestrator.playground import model_alias
from orchestrator.playground_work import do_work

# Flux works on sides that are multiples of 16.
SIZES = [
    ("", "Auto"),
    ("512x512", "Small square, faster"),
    ("1024x1024", "Square"),
    ("1344x768", "Landscape"),
    ("768x1344", "Portrait"),
]
QUALITIES = [("fast", "Fast"), ("balanced", "Balanced"), ("quality", "Best, slower")]
_LONGEST_PROMPT = 4000
_TOO_LONG = "The image took too long. Choose a smaller size or a faster quality."


def image_request(data: dict[str, Any], instance: InferenceInstance) -> dict[str, Any]:
    """The request for the gateway, from what the page sent.

    Raises:
        ValueError: with a message for the user.
    """
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Describe the image first.")
    if len(prompt) > _LONGEST_PROMPT:
        raise ValueError(f"This description is too long: {_LONGEST_PROMPT} characters at most.")
    size, quality = data.get("size") or "", data.get("quality") or "balanced"
    if size not in dict(SIZES) or quality not in dict(QUALITIES):
        raise ValueError("The page sent an unexpected message. Reload it.")
    request = {"model": model_alias(instance), "prompt": prompt, "quality": quality, "response_format": "b64_json"}
    return {**request, "size": size} if size else request


def make_image(request: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Empty events while the model works, then ``image`` with ``done``, or ``error``."""
    return do_work("/v1/images/generations", {"json": request}, _image, _explain)


def _image(answer: httpx.Response) -> dict[str, Any]:
    encoded = answer.json()["data"][0]["b64_json"]
    width, height = _png_size(encoded)
    return {"image": f"data:image/png;base64,{encoded}", "done": {"width": width, "height": height}}


def _explain(answer: httpx.Response) -> str | None:
    return _TOO_LONG if answer.status_code == httpx.codes.GATEWAY_TIMEOUT else None


def _png_size(encoded: str) -> tuple[int, int]:
    """Width and height, written at the start of every PNG file."""
    start = base64.b64decode(encoded[:32])
    if not start.startswith(b"\x89PNG"):
        raise ValueError("not a PNG file")
    width, height = struct.unpack(">II", start[16:24])
    return width, height
