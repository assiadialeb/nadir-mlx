"""Images of the Playground: from the page to an Image model, through the gateway (MLX-176)."""

from __future__ import annotations

import base64
import struct
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpx

from orchestrator.batch_services import local_gateway_url
from orchestrator.gateway_client_auth import gateway_auth_headers
from orchestrator.models import InferenceInstance
from orchestrator.playground import CUT, UNREACHABLE, model_alias, refusal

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
# How often the page is told that work goes on. It also notices that the user stopped.
_BEAT_SECONDS = 1.0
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
    started = time.perf_counter()
    result: dict[str, Any] = {}
    # Alone in its thread: a stopped page must not wait for the end of the image.
    work = threading.Thread(target=lambda: result.update(_ask(request)), name="playground-image", daemon=True)
    work.start()
    while work.is_alive():
        yield {}
        work.join(_BEAT_SECONDS)
    if "image" in result:
        result["done"]["seconds"] = round(time.perf_counter() - started, 1)
    yield result or {"error": CUT}


def _ask(request: dict[str, Any]) -> dict[str, Any]:
    try:
        # The gateway has its own limit for the time of an image.
        with httpx.Client(timeout=httpx.Timeout(None, connect=5.0), trust_env=False) as client:
            answer = client.post(
                local_gateway_url("/v1/images/generations"), json=request, headers=gateway_auth_headers()
            )
    except httpx.ConnectError:
        return {"error": UNREACHABLE}
    except httpx.HTTPError:
        return {"error": CUT}
    if answer.is_error:
        return {"error": _TOO_LONG if answer.status_code == httpx.codes.GATEWAY_TIMEOUT else refusal(answer)}
    try:
        encoded = answer.json()["data"][0]["b64_json"]
        width, height = _png_size(encoded)
    except (ValueError, LookupError, TypeError, struct.error):
        return {"error": CUT}
    return {"image": f"data:image/png;base64,{encoded}", "done": {"width": width, "height": height}}


def _png_size(encoded: str) -> tuple[int, int]:
    """Width and height, written at the start of every PNG file."""
    start = base64.b64decode(encoded[:32])
    if not start.startswith(b"\x89PNG"):
        raise ValueError("not a PNG file")
    width, height = struct.unpack(">II", start[16:24])
    return width, height
