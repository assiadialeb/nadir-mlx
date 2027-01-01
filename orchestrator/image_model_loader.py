"""Load mflux models and run image generation."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orchestrator.image_loras import FAMILIES
from orchestrator.image_model_profiles import ImageModelProfile, resolve_image_profile
from orchestrator.image_progress import register_progress_logger


def resolve_image_model_spec(model_path: Path) -> ImageModelProfile:
    """Backward-compatible alias for profile resolution."""
    return resolve_image_profile(model_path)


def _register_model_callbacks(model: Any) -> Any:
    register_progress_logger(model)
    return model


def _lora_options(profile: ImageModelProfile, loras: list[dict[str, Any]]) -> dict[str, Any]:
    if not loras:
        return {}
    if profile.family not in FAMILIES:
        raise ValueError(f"The image models of this family ({profile.family}) do not take LoRA files.")
    return {
        "lora_paths": [lora["path"] for lora in loras],
        "lora_scales": [lora["scale"] for lora in loras],
    }


def load_image_model(model_path: Path, profile: ImageModelProfile, loras: list[dict[str, Any]] | None = None) -> Any:
    """Load an mflux model instance from a local checkpoint directory, with its LoRA files.

    Raises:
        ValueError: this family does not take LoRA files, or one of them is not for this model.
    """
    from mflux.models.common.config import ModelConfig

    options = {
        "quantize": profile.quantize,
        "model_path": str(model_path.resolve()),
        **_lora_options(profile, loras or []),
    }

    if profile.family == "flux1":
        from mflux.models.flux.variants.txt2img.flux import Flux1

        if not profile.flux_base_model:
            raise ValueError(f"Profile '{profile.profile_id}' is missing flux_base_model.")

        model_config = ModelConfig.from_name(
            model_path.name,
            base_model=profile.flux_base_model,
        )
        return _register_model_callbacks(Flux1(model_config=model_config, **options))

    options["model_config"] = getattr(ModelConfig, profile.config_attr)()

    if profile.family == "z_image":
        from mflux.models.z_image import ZImageTurbo

        return _register_model_callbacks(ZImageTurbo(**options))
    if profile.family == "flux2":
        from mflux.models.flux2.variants import Flux2Klein

        return _register_model_callbacks(Flux2Klein(**options))
    if profile.family == "qwen_image":
        from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage

        return _register_model_callbacks(QwenImage(**options))
    if profile.family == "fibo":
        from mflux.models.fibo.variants.txt2img.fibo import FIBO

        return _register_model_callbacks(FIBO(**options))

    raise ValueError(f"Unknown image model family: {profile.family}")


@dataclass(frozen=True)
class ImageRequest:
    """What to draw, once the defaults of the model are applied."""

    prompt: str
    seed: int
    num_inference_steps: int
    width: int
    height: int
    guidance: float
    negative_prompt: str | None = None


def generate_image_bytes(model: Any, profile: ImageModelProfile, request: ImageRequest) -> bytes:
    """Run inference and return PNG bytes."""
    kwargs: dict[str, Any] = {
        "seed": request.seed,
        "prompt": request.prompt,
        "num_inference_steps": request.num_inference_steps,
        "width": request.width,
        "height": request.height,
        "scheduler": profile.scheduler,
    }
    if profile.use_guidance and request.guidance > 0:
        kwargs["guidance"] = request.guidance
    if request.negative_prompt:
        kwargs["negative_prompt"] = request.negative_prompt

    generated = model.generate_image(**kwargs)
    generation_time = getattr(generated, "generation_time", None)
    if generation_time is not None:
        print(
            f"[image] inference finished in {generation_time:.1f}s "
            f"({request.num_inference_steps} steps)",
            flush=True,
        )
    buffer = io.BytesIO()
    generated.image.save(buffer, format="PNG")
    return buffer.getvalue()
