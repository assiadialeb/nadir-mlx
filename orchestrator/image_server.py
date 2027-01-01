"""OpenAI-compatible image generation server powered by mflux."""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Optional

import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from orchestrator.fastapi_openapi import (
    OPENAPI_IMAGE_GENERATION,
    OPENAPI_NOT_IMPLEMENTED,
    InferenceApiError,
    open_api_responses,
    to_http_exception,
)
from orchestrator.image_assets import build_generation_response_entry
from orchestrator.image_model_loader import (
    ImageRequest,
    generate_image_bytes,
    load_image_model,
    resolve_image_profile,
)
from orchestrator.image_model_profiles import ImageModelProfile, apply_quantize_override
from orchestrator.inference_auth import require_inference_api_key
from orchestrator.security_utils import public_error_message

logger = logging.getLogger(__name__)

app = FastAPI(title="MLX Image Server")
_state: dict[str, object] = {}
# MLX streams belong to one thread: load and run the model in this single worker,
# which also serves one generation request at a time.
_mlx_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-image")


def _default_image_quality() -> str:
    raw = os.environ.get("IMAGE_DEFAULT_QUALITY", "balanced")
    if raw in ("fast", "balanced", "quality"):
        return raw
    return "balanced"


class ImageGenerationRequest(BaseModel):
    prompt: str
    model: str = "default_model"
    n: int = Field(default=1, ge=1, le=4)
    size: Optional[str] = None
    response_format: Literal["url", "b64_json"] = "b64_json"
    quality: Literal["fast", "balanced", "quality"] = Field(default_factory=_default_image_quality)
    user: Optional[str] = None
    seed: Optional[int] = None
    num_inference_steps: Optional[int] = None
    guidance: Optional[float] = None
    negative_prompt: Optional[str] = None


def _get_profile() -> ImageModelProfile:
    profile = _state.get("profile")
    if profile is None:
        raise InferenceApiError(503, "Model not loaded.")
    return profile  # type: ignore[return-value]


def _parse_size(size: str | None, profile: ImageModelProfile) -> tuple[int, int]:
    if not size:
        return profile.default_width, profile.default_height

    try:
        width_str, height_str = size.lower().split("x", maxsplit=1)
        width, height = int(width_str), int(height_str)
    except (ValueError, AttributeError) as exc:
        raise InferenceApiError(400, "size must be WIDTHxHEIGHT.") from exc

    if width < 256 or height < 256 or width > 2048 or height > 2048:
        raise InferenceApiError(400, "size must be between 256 and 2048.")
    return width, height


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "model": str(_state.get("model_id", ""))}


@app.get("/v1/image/defaults", responses=open_api_responses(503))
def image_defaults() -> dict[str, object]:
    """Return recommended inference parameters for the loaded checkpoint."""
    try:
        profile = _get_profile()
    except InferenceApiError as exc:
        raise to_http_exception(exc) from exc
    return {"object": "image_generation_defaults", **profile.as_api_dict()}


@app.get("/v1/models")
def list_models() -> dict[str, object]:
    profile = _state.get("profile")
    metadata: dict[str, object] = {}
    if isinstance(profile, ImageModelProfile):
        metadata["image_defaults"] = profile.as_api_dict()

    return {
        "object": "list",
        "data": [
            {
                "id": _state.get("model_id", "default_model"),
                "object": "model",
                "created": int(_state.get("created", time.time())),
                **metadata,
            }
        ],
    }


@app.post(
    "/v1/images/generations",
    dependencies=[Depends(require_inference_api_key)],
    responses=OPENAPI_IMAGE_GENERATION,
)
def create_images(body: ImageGenerationRequest) -> dict[str, object]:
    try:
        return _create_images(body)
    except InferenceApiError as exc:
        raise to_http_exception(exc) from exc


def _create_images(body: ImageGenerationRequest) -> dict[str, object]:
    model = _state.get("model")
    profile = _get_profile()
    if model is None:
        raise InferenceApiError(503, "Model not loaded.")

    if not body.prompt.strip():
        raise InferenceApiError(400, "prompt must not be empty.")
    width, height = _parse_size(body.size, profile)
    steps = profile.resolve_steps(body.quality, body.num_inference_steps)
    guidance = profile.default_guidance if body.guidance is None else body.guidance

    def generate() -> list[dict[str, str]]:
        print(
            f"[image pid={os.getpid()}] generation started: quality={body.quality} "
            f"steps={steps} size={width}x{height} n={body.n}",
            flush=True,
        )
        data: list[dict[str, str]] = []
        for index in range(body.n):
            seed = body.seed if body.seed is not None else secrets.randbelow(2**31)
            png_bytes = generate_image_bytes(
                model,
                profile,
                ImageRequest(
                    prompt=body.prompt,
                    seed=seed,
                    num_inference_steps=steps,
                    width=width,
                    height=height,
                    guidance=guidance,
                    negative_prompt=body.negative_prompt,
                ),
            )
            data.append(build_generation_response_entry(png_bytes, body.response_format))
            print(f"[image] completed image {index + 1}/{body.n}", flush=True)
        return data

    try:
        data = _mlx_worker.submit(generate).result()
    except Exception as exc:
        logger.exception("Image generation failed")
        raise InferenceApiError(
            500,
            public_error_message(exc, fallback="Image generation failed."),
        ) from exc

    return {"created": int(time.time()), "data": data}


@app.post("/v1/images/edits", responses=OPENAPI_NOT_IMPLEMENTED)
def create_image_edits() -> dict[str, object]:
    raise HTTPException(
        status_code=501,
        detail=(
            "Image edits are not supported by local mflux txt2img in v1. "
            "Use POST /v1/images/generations or see ADR 003."
        ),
    )


@app.post("/v1/images/variations", responses=OPENAPI_NOT_IMPLEMENTED)
def create_image_variations() -> dict[str, object]:
    raise HTTPException(
        status_code=501,
        detail=(
            "Image variations are not supported by local mflux txt2img in v1. "
            "Use POST /v1/images/generations or see ADR 003."
        ),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLX image generation server")
    parser.add_argument("--model", required=True, help="Local path to the image model")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=11400)
    parser.add_argument("--model-id", default=None, help="Model ID exposed via /v1/models")
    parser.add_argument(
        "--quantize-override",
        type=int,
        default=None,
        help="Override mflux quantize bits (from server_config advanced.quantize_override)",
    )
    parser.add_argument("--loras", type=json.loads, default=[], help="LoRA files with their scales, in JSON")
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("TQDM_DISABLE", "1")
    args = _parse_args()
    model_path = Path(args.model).resolve()
    if not model_path.is_dir():
        raise SystemExit(f"Model path not found: {model_path}")

    profile = resolve_image_profile(model_path)
    profile = apply_quantize_override(profile, args.quantize_override)
    print(f"Resolved image profile: {json.dumps(profile.as_api_dict(), indent=2)}")
    print(f"Loading image model ({profile.family}/{profile.config_attr}) from {model_path} ...")
    try:
        model = _mlx_worker.submit(load_image_model, model_path, profile, args.loras).result()
    except ValueError as error:
        if not args.loras:
            raise
        # The engine says which file, and why.
        raise SystemExit(f"The model did not start with its LoRA files: {error}") from error

    _state["model"] = model
    _state["profile"] = profile
    _state["model_id"] = args.model_id or model_path.name
    _state["created"] = time.time()

    print(f"MLX image server PID {os.getpid()} ready on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
