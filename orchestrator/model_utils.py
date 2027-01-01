import json
import os
import re
import shutil
from contextlib import suppress
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal, Optional

from django.conf import settings

from orchestrator.security_utils import assert_path_under_directory, models_root_path

LaunchMode = Literal["TEXT", "MULTIMODAL", "EMBEDDING", "RERANKER", "IMAGE", "TTS", "STT"]

CONFIG_JSON = "config.json"
CONFIG_JSON_ORIG = "config.json.orig"
# Mistral's native snapshot layout (e.g. Mistral 5 NemoChonk): no config.json (MLX-144).
MISTRAL_PARAMS_JSON = "params.json"
MISTRAL5_CONVERTED = "mistral_large5"  # The converted versions of Mistral 5: read by engine_mistral5 (MLX-188).
MISTRAL_CONSOLIDATED_INDEX = "consolidated.safetensors.index.json"

# One part of the weights: model-00001-of-00014.safetensors.
NUMBERED_SHARD_PATTERN = re.compile(r"^(.*)-(\d+)-of-(\d+)\.safetensors$")

SAFE_MODEL_FOLDER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
HF_REPO_ID_PATTERN = re.compile(r"^[\w.-]+/[\w.-]+$")

INVALID_MODEL_FOLDER_NAME = "Invalid model folder name."

EMBEDDING_NAME_PATTERN = re.compile(
    r"(embedding|embed|e5|bge|nomic|gte|retrieval)",
    re.IGNORECASE,
)

RERANK_NAME_PATTERN = re.compile(
    r"(rerank|reranker|jina-reranker|bge-reranker)",
    re.IGNORECASE,
)

IMAGE_NAME_PATTERN = re.compile(
    r"(flux|schnell|z-image|z_image|qwen-image|qwen_image|klein|fibo|text-to-image)",
    re.IGNORECASE,
)

EMBEDDING_MODEL_TYPES = {
    "bert",
    "xlm_roberta",
    "modernbert",
    "llama_bidirec",
    "lfm2",
    "gemma3_text",
    "colqwen2_5",
    "colidefics3",
    "siglip",
    "qwen3_vl",
    "llama_nemotron_vl",
}

# The parts of a config that are not about text.
_MEDIA_KEYS = re.compile(r"vision|visual|image|img|video|audio|speech|(?:^|_)vit(?:_|$)", re.I)
_AUDIO_MODEL_TYPES = frozenset({"whisper", "parakeet", "kokoro"})

VLM_MODEL_TYPES = {
    "gemma4_unified",
    "gemma4",
    "gemma3",
    "gemma3n",
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3_vl",
    "llava",
    "llava_baichuan",
    "idefics2",
    "idefics3",
    "mllama",
    "pixtral",
    "smolvlm",
    "paligemma",
    "aya_vision",
    "internvl",
    "deepseek_vl",
    "deepseek_vl_v2",
    "kimi_vl",
    "molmo",
    "lfm2_vl",
}


def validate_model_folder_name(folder_name: str) -> str:
    """Reject path traversal and unsafe characters in a local model folder name."""
    name = folder_name.strip()
    if not name or name in {".", ".."}:
        raise ValueError(INVALID_MODEL_FOLDER_NAME)
    if "/" in name or "\\" in name or ".." in name:
        raise ValueError(INVALID_MODEL_FOLDER_NAME)
    if not SAFE_MODEL_FOLDER_PATTERN.fullmatch(name):
        raise ValueError(INVALID_MODEL_FOLDER_NAME)
    return name


def validate_hf_repo_id(repo_id: str) -> str:
    """Validate a Hugging Face repo id before download (org/model format)."""
    cleaned = repo_id.strip()
    if not cleaned or ".." in cleaned or cleaned.startswith(("/", "\\")):
        raise ValueError("Invalid Hugging Face repo id.")
    if not HF_REPO_ID_PATTERN.fullmatch(cleaned):
        raise ValueError("Invalid Hugging Face repo id.")
    validate_model_folder_name(cleaned.split("/")[-1])
    return cleaned


def resolve_model_dir(folder_name: str) -> Path:
    """Return a model directory path constrained under MODELS_DIR."""
    name = validate_model_folder_name(folder_name)
    models_root = Path(settings.MODELS_DIR).resolve()
    resolved = (models_root / name).resolve()
    if not resolved.is_relative_to(models_root):
        raise ValueError("Invalid model folder path.")
    return resolved


def validated_optional_model_filesystem_ref(value: Any) -> str | None:
    """Resolve adapter/draft paths for CLI use, confined under MODELS_DIR."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    if "/" not in raw and "\\" not in raw:
        return str(resolve_model_dir(validate_model_folder_name(raw)))
    resolved = Path(raw).expanduser().resolve()
    return str(assert_path_under_directory(resolved, models_root_path()))


def coerce_model_path(model_path: os.PathLike[str] | str) -> Path:
    """Resolve a model directory and ensure it remains under MODELS_DIR."""
    raw = str(model_path).strip()
    if not raw:
        raise ValueError(INVALID_MODEL_FOLDER_NAME)
    path = Path(raw)
    if path.is_absolute() or "/" in raw or "\\" in raw:
        return assert_path_under_directory(path.expanduser().resolve(), models_root_path())
    return resolve_model_dir(raw)


def resolve_log_file_path(model_name: str, port: int) -> Path:
    """Return a log file path constrained under LOGS_DIR."""
    if port < 1 or port > 65535:
        raise ValueError("Invalid port.")
    name = validate_model_folder_name(model_name)
    logs_root = Path(settings.LOGS_DIR).resolve()
    resolved = (logs_root / f"{name}_{port}.log").resolve()
    if not resolved.is_relative_to(logs_root):
        raise ValueError("Invalid log file path.")
    return resolved


def get_folder_name(repo_id: str) -> str:
    """Extract the local folder name from a Hugging Face repo id."""
    return validate_model_folder_name(repo_id.split("/")[-1])


def get_model_path(folder_name: str) -> Path:
    """Return the absolute path to a model folder."""
    return resolve_model_dir(folder_name)


def _read_model_config(model_path: Path) -> dict[str, Any]:
    """Read config.json, preferring the original backup when available."""
    safe_path = assert_path_under_directory(model_path.resolve(), models_root_path())
    backup_path = safe_path / CONFIG_JSON_ORIG
    config_path = backup_path if backup_path.is_file() else safe_path / CONFIG_JSON
    if not config_path.is_file():
        return {}
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _has_diffusion_weights(path: Path) -> bool:
    """Return True when a diffusion checkpoint contains usable safetensors."""
    safetensors = list(path.rglob("*.safetensors"))
    return bool(safetensors) and any(file.stat().st_size > 0 for file in safetensors)


def _has_npz_weights(path: Path) -> bool:
    """Return True for MLX checkpoints that ship weights as .npz (legacy Whisper, etc.)."""
    weight_npz = path / "weights.npz"
    if weight_npz.is_file() and weight_npz.stat().st_size > 0:
        return True

    config = _read_model_config(path)
    if config.get("model_type", "").lower() != "whisper":
        return False

    npz_files = list(path.glob("*.npz"))
    return bool(npz_files) and all(file.stat().st_size > 0 for file in npz_files)


def _model_file(path: Path, name: str) -> Path:
    """Return ``path / name`` normalised, refusing anything outside MODELS_DIR.

    ``abspath`` collapses ``..`` without following symlinks, so a shard linked to a cache
    elsewhere still counts; ``path`` itself is already resolved under MODELS_DIR.
    """
    root = os.path.realpath(settings.MODELS_DIR)
    candidate = os.path.abspath(os.path.join(path, name))
    if not candidate.startswith(root + os.sep):
        raise ValueError("Path escapes the allowed directory.")
    return Path(candidate)


def _is_non_empty_model_file(path: Path, name: str) -> bool:
    """Return True when ``name`` is a non-empty file under ``path`` (and under MODELS_DIR)."""
    try:
        file_path = _model_file(path, name)
    except ValueError:
        return False
    return file_path.is_file() and file_path.stat().st_size > 0


def _index_shards_complete(path: Path, index_name: str) -> bool:
    """Return True when every shard listed in a safetensors index exists and is non-empty."""
    try:
        index_path = _model_file(path, index_name)
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, ValueError):
        return False
    shard_files = set(index.get("weight_map", {}).values())
    if not shard_files:
        return False
    return all(_is_non_empty_model_file(path, shard) for shard in shard_files)


def _numbered_shards_complete(files: list[Path]) -> bool:
    """Return False while a part is missing. Useful before the index comes: files arrive in any order."""
    parts: dict[tuple[str, int], set[int]] = {}
    for file in files:
        if match := NUMBERED_SHARD_PATTERN.match(file.name):
            name, number, total = match.groups()
            parts.setdefault((name, int(total)), set()).add(int(number))
    return all(len(numbers) >= total for (_name, total), numbers in parts.items())


def _read_native_mistral_params(path: Path) -> dict[str, Any]:
    """Read params.json of a native Mistral snapshot, or {} when absent or invalid."""
    params_path = _model_file(path, MISTRAL_PARAMS_JSON)
    if not params_path.is_file():
        return {}
    try:
        params = json.loads(params_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return params if isinstance(params, dict) else {}


def _is_native_mistral_checkpoint(path: Path) -> bool:
    """Return True for a complete native Mistral snapshot (params.json + consolidated shards)."""
    if _model_file(path, CONFIG_JSON).is_file():
        return False
    if not _model_file(path, MISTRAL_PARAMS_JSON).is_file():
        return False
    return _index_shards_complete(path, MISTRAL_CONSOLIDATED_INDEX)


def is_native_mistral_vision_model(model_path: os.PathLike[str] | str) -> bool:
    """Return True for a native Mistral snapshot with a vision encoder (served by mlx_vlm)."""
    path = coerce_model_path(model_path)
    if not _is_native_mistral_checkpoint(path):
        return False
    return bool(_read_native_mistral_params(path).get("vision_encoder"))


def is_mistral5_model(model_path: os.PathLike[str] | str) -> bool:
    """Return True for Mistral 5, native or converted. Native files do not name it: mlx_vlm looks at these keys."""
    path = coerce_model_path(model_path)
    if get_model_type(path) in ("mistral5", MISTRAL5_CONVERTED):
        return True
    params = _read_native_mistral_params(path)
    return all(params.get(key) for key in ("gdp", "hybrid_layer_pattern", "vision_encoder"))


def is_model_complete(model_path: os.PathLike[str] | str) -> bool:
    """Check whether a model directory contains all required weight files."""
    path = coerce_model_path(model_path)
    if _looks_like_image_model_folder(path.name):
        return _has_diffusion_weights(path)

    config_path = path / CONFIG_JSON
    if not config_path.is_file():
        return _is_native_mistral_checkpoint(path)

    single_weight = path / "model.safetensors"
    if single_weight.is_file() and single_weight.stat().st_size > 0:
        return True

    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        return _index_shards_complete(path, index_path.name)

    safetensors = list(path.glob("*.safetensors"))
    if safetensors and all(file.stat().st_size > 0 for file in safetensors):
        return _numbered_shards_complete(safetensors)

    return _has_npz_weights(path)


def get_model_type(model_path: os.PathLike[str] | str) -> Optional[str]:
    """Read the native model_type from the model config."""
    config = _read_model_config(coerce_model_path(model_path))
    return config.get("model_type")


@lru_cache(maxsize=64)
def chat_template(folder: str) -> str:
    """How the messages are written for the model in this folder; empty when it does not say."""
    try:
        return (Path(folder) / "chat_template.jinja").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        pass
    for name in ("chat_template.json", "tokenizer_config.json"):
        try:
            template = json.loads((Path(folder) / name).read_text(encoding="utf-8")).get("chat_template")
        except (OSError, ValueError, AttributeError):
            continue
        if template:
            return template if isinstance(template, str) else json.dumps(template, ensure_ascii=False)
    return ""


def translates_only(folder: str | Path) -> bool:
    """Return True for a model made to translate: its template wants the codes of two languages (MLX-319)."""
    template = chat_template(str(folder))
    return "source_lang_code" in template and "target_lang_code" in template


def _has_image_part(config: dict[str, Any]) -> bool:
    """Return True when the config describes a part that reads images, sound or video."""
    return any(_MEDIA_KEYS.search(key) and "token" not in key for key in config)


def writes_text_only(config: dict[str, Any]) -> bool:
    """Return True for the config of a model that reads and writes text, and nothing else."""
    names = tuple(str(name) for name in config.get("architectures") or ())
    is_writer = any(name.endswith("ForCausalLM") for name in names) or "text_config" in config
    return (is_writer or str(config.get("model_type")).endswith("_text")) and not _has_image_part(config)


def _reads_images(path: Path, config: dict[str, Any]) -> bool:
    """A model without its image part can still name the tokens of the images."""
    if not _is_multimodal_model(path, config):
        return False
    # Gemma 3 is also published without its image part, under the same name.
    is_known = config.get("model_type") in VLM_MODEL_TYPES - {"gemma3"} or not config
    return is_known or not ("text_config" in config and writes_text_only(config))


def model_reads_images(model_name: str) -> bool:
    """Return False for a text model that only mlx_vlm can serve."""
    try:
        path = resolve_model_dir(model_name)
    except ValueError:
        return True
    config = _read_model_config(path)
    return not config or _reads_images(path, config)


def instance_reads_images(instance: Any) -> bool:
    """Return True for a server that can answer about an image."""
    if instance.mac_id:
        return bool(instance.facts["reads_images"])
    return instance.launch_mode == "MULTIMODAL" and model_reads_images(instance.model_name)


def is_ocr_model(instance: Any) -> bool:
    """Return True for a model made to read the text of a page. Its name says it, or its architecture."""
    if not instance_reads_images(instance):
        return False
    names = instance.model_name
    if not instance.mac_id:
        with suppress(ValueError):
            names += str(get_model_type(resolve_model_dir(instance.model_name)))
    return "ocr" in names.lower()


def _is_multimodal_model(path: Path, config: dict[str, Any]) -> bool:
    """Return True when the checkpoint is one mlx_vlm is meant to serve."""
    model_type = config.get("model_type", "")

    if model_type == "gemma4_unified":
        return True
    if model_type in VLM_MODEL_TYPES and model_type != "gemma4":
        return True
    if config.get("vision_config") or config.get("image_token_id"):
        return True
    if model_type == "gemma4" and (path / "processor_config.json").is_file():
        return True
    return is_native_mistral_vision_model(path)


def _as_mlx_vlm_names_it(model_type: str, config: dict[str, Any]) -> str:
    """Nadir reads the converted versions of Mistral 5 that have both parts, text and images."""
    is_complete = config.get("text_config") and config.get("vision_config")
    return "mistral5" if model_type == MISTRAL5_CONVERTED and is_complete else model_type


def _mlx_vlm_supports_config(config: dict[str, Any]) -> bool:
    """Return True unless the installed mlx-vlm has no implementation for this architecture.

    Resolves the name like mlx-vlm does, but only looks the module up: importing it would
    load the model code in the web process. Without mlx-vlm or a model_type, or with
    custom model code, nothing is ruled out.
    """
    if not config.get("model_type") or config.get("model_file"):
        return True
    try:
        from mlx_vlm.utils import get_model_type as resolve_vlm_model_type

        module_name = _as_mlx_vlm_names_it(resolve_vlm_model_type(config), config)
        return any(
            find_spec(f"{package}.{module_name}") is not None
            for package in ("mlx_vlm.models", "mlx_vlm.speculative.drafters")
        )
    except Exception:
        return True


def supports_multimodal_mode(model_path: os.PathLike[str] | str) -> bool:
    """Return True when the installed mlx_vlm can serve the model."""
    path = coerce_model_path(model_path)
    config = _read_model_config(path)
    if _reads_images(path, config):
        return _mlx_vlm_supports_config(config)
    # A text model: mlx_lm is the first choice, but it cannot give two languages to a model made to translate.
    if not writes_text_only(config) or (_mlx_lm_supports_config(config) and not translates_only(path)):
        return False
    # One that still names the tokens of the images was made for mlx_vlm.
    knows = _mlx_vlm_supports_config if _is_multimodal_model(path, config) else _mlx_vlm_has_model
    return knows(config)


def _mlx_vlm_has_model(config: dict[str, Any]) -> bool:
    """Like ``_mlx_vlm_supports_config``, but only when it is sure. An accelerator is not a model."""
    if not config.get("model_type") or config.get("model_file"):
        return False
    try:
        from mlx_vlm.utils import get_model_type as resolve_vlm_model_type

        module_name = _as_mlx_vlm_names_it(resolve_vlm_model_type(config), config)
        return find_spec(f"mlx_vlm.models.{module_name}") is not None
    except Exception:
        return False


def engines_know(config: dict[str, Any]) -> list[str]:
    """The engines that know this architecture. An engine that is not installed rules nothing out."""
    checks = {
        "mlx-lm": _mlx_lm_supports_config,
        "mlx-vlm": _mlx_vlm_supports_config,
        "mlx-embeddings": _mlx_embeddings_supports_config,
        "mlx-audio": lambda item: item.get("model_type") in _AUDIO_MODEL_TYPES,
    }
    return [name for name, knows in checks.items() if knows(config)]


def unsupported_multimodal_message(model_path: os.PathLike[str] | str) -> str:
    """Explain why the model cannot be launched in Multimodal mode."""
    path = coerce_model_path(model_path)
    config = _read_model_config(path)
    if not _is_multimodal_model(path, config) or _mlx_vlm_supports_config(config):
        return "This model does not support multimodal inference."
    return (
        f"The installed mlx-vlm does not support model type '{config['model_type']}', "
        "so this model cannot run in Multimodal mode. Use a conversion in a supported format."
    )


def _mlx_lm_supports_config(config: dict[str, Any]) -> bool:
    """Return True unless the installed mlx-lm has no implementation for this architecture.

    Uses mlx-lm's own resolver, so remapped types work and a model becomes available as
    soon as mlx-lm is upgraded. Without mlx-lm or a model_type, nothing is ruled out.
    """
    if not config.get("model_type"):
        return True
    try:
        from mlx_lm.utils import _get_classes
    except Exception:
        return True
    try:
        _get_classes(config)
    except (ValueError, SystemExit):  # OLMo ends the program when its own package is not there.
        return False
    except Exception:
        return True
    return True


def supports_text_mode(model_path: os.PathLike[str] | str) -> bool:
    """Return True when the installed mlx_lm can load the model architecture."""
    return _mlx_lm_supports_config(_read_model_config(coerce_model_path(model_path)))


def _unsupported_text_message(model_path: Path) -> str:
    message = (
        f"The installed mlx-lm does not support model type '{get_model_type(model_path)}', "
        "so this model cannot run in Text mode."
    )
    if supports_multimodal_mode(model_path):
        message += " Use Multimodal (mlx_vlm) instead."
    return message


def _mlx_embeddings_supports_config(config: dict[str, Any]) -> bool:
    try:
        from mlx_embeddings.utils import _get_model_arch

        _get_model_arch(config)
        return True
    except Exception:
        return False


def _looks_like_image_model_folder(folder_name: str) -> bool:
    return bool(IMAGE_NAME_PATTERN.search(folder_name))


def is_image_focused_model(model_path: os.PathLike[str] | str) -> bool:
    """Return True when the model should be launched as image generation, not chat."""
    path = coerce_model_path(model_path)
    if not _looks_like_image_model_folder(path.name):
        return False
    return _has_diffusion_weights(path)


def supports_image_mode(model_path: os.PathLike[str] | str) -> bool:
    """Return True when the model can be served with mflux."""
    return is_image_focused_model(model_path)


def _is_audio_model(model_path: os.PathLike[str] | str, mode: str) -> bool:
    from orchestrator.audio_models import read_audio_model

    path = coerce_model_path(model_path)
    if not is_model_complete(path):
        return False
    model = read_audio_model(path)
    return model is not None and model.mode == mode


def is_tts_focused_model(model_path: os.PathLike[str] | str) -> bool:
    """Return True when the model should be launched as TTS, not chat."""
    return _is_audio_model(model_path, "TTS")


def supports_tts_mode(model_path: os.PathLike[str] | str) -> bool:
    """Return True for a voice model. ``audio_models.refusal`` says if Nadir can start it."""
    return is_tts_focused_model(model_path)


def is_stt_focused_model(model_path: os.PathLike[str] | str) -> bool:
    """Return True when the model should be launched as STT, not chat."""
    return _is_audio_model(model_path, "STT")


def supports_stt_mode(model_path: os.PathLike[str] | str) -> bool:
    """Return True for a transcription model. ``audio_models.refusal`` says if Nadir can start it."""
    from orchestrator.whisper_assets import is_stt_servable

    return is_stt_servable(str(coerce_model_path(model_path)))


def is_rerank_focused_model(model_path: os.PathLike[str] | str) -> bool:
    """Return True when the model should be launched as reranker, not chat/embed."""
    path = coerce_model_path(model_path)
    if not is_model_complete(path):
        return False

    if RERANK_NAME_PATTERN.search(path.name):
        return True

    config = _read_model_config(path)
    architectures = " ".join(config.get("architectures", [])).lower()
    return "rerank" in architectures


def rerank_engine(name: str, config: dict[str, Any]) -> Literal["jina", "qwen", ""]:
    """How Nadir ranks with this model. Empty: it cannot."""
    architectures = config.get("architectures") or []
    if "JinaForRanking" in architectures:
        return "jina"
    # A chat model has the same architecture: only the name tells them apart.
    is_qwen = "Qwen3ForCausalLM" in architectures and "qwen3-reranker" in name.lower()
    return "qwen" if is_qwen else ""


def supports_rerank_mode(model_path: os.PathLike[str] | str) -> bool:
    """Return True when Nadir can rank with the model."""
    path = coerce_model_path(model_path)
    return is_rerank_focused_model(path) and bool(rerank_engine(path.name, _read_model_config(path)))


def supports_embedding_mode(model_path: os.PathLike[str] | str) -> bool:
    """Return True when the model can be served with mlx-embeddings."""
    path = coerce_model_path(model_path)
    if not is_model_complete(path) or is_rerank_focused_model(path):
        return False

    config = _read_model_config(path)
    if not config:
        return False

    model_type = config.get("model_type", "").replace("-", "_")
    architectures = " ".join(config.get("architectures", [])).lower()
    looks_like_embedding = (
        EMBEDDING_NAME_PATTERN.search(path.name) is not None
        or model_type in EMBEDDING_MODEL_TYPES
        or "embed" in architectures
    )
    return looks_like_embedding and _mlx_embeddings_supports_config(config)


def is_embedding_focused_model(model_path: os.PathLike[str] | str) -> bool:
    """Return True when the model should be launched as embedding, not chat."""
    path = coerce_model_path(model_path)
    if not supports_embedding_mode(path):
        return False

    config = _read_model_config(path)
    model_type = config.get("model_type", "").replace("-", "_")
    if EMBEDDING_NAME_PATTERN.search(path.name):
        return True
    # A chat model and a search model can have the same type: Qwen3-VL. Only the name tells them apart (MLX-236).
    if model_type in EMBEDDING_MODEL_TYPES - VLM_MODEL_TYPES:
        return True
    return "embedding" in " ".join(config.get("architectures", [])).lower()


def get_model_capabilities(folder_name: str) -> dict[str, bool]:
    """Return launch capabilities for a downloaded model folder."""
    model_path = get_model_path(folder_name)
    embedding_focused = is_embedding_focused_model(model_path)
    rerank_focused = is_rerank_focused_model(model_path)
    image_focused = is_image_focused_model(model_path)
    tts_focused = is_tts_focused_model(model_path)
    stt_focused = is_stt_focused_model(model_path)
    # mlx_lm only reads config.json: native Mistral snapshots are mlx_vlm-only (MLX-144).
    native_mistral = _is_native_mistral_checkpoint(model_path)
    return {
        "supports_text": is_model_complete(model_path)
        and not native_mistral
        and not embedding_focused
        and not rerank_focused
        and not image_focused
        and not tts_focused
        and not stt_focused
        # Only the other engine gives it its two languages.
        and not translates_only(model_path)
        and supports_text_mode(model_path),
        "supports_multimodal": supports_multimodal_mode(model_path)
        and not embedding_focused
        and not image_focused
        and not tts_focused
        and not stt_focused,
        "supports_embedding": supports_embedding_mode(model_path),
        "supports_rerank": rerank_focused,
        "supports_image": supports_image_mode(model_path),
        "supports_tts": supports_tts_mode(model_path),
        "supports_stt": supports_stt_mode(model_path),
    }


def get_model_folder_size_bytes(folder_name: str) -> int:
    """Return total on-disk size for a model folder (bytes)."""
    model_path = assert_path_under_directory(get_model_path(folder_name), models_root_path())
    if not model_path.is_dir():
        return 0

    total = 0
    for root, _dirs, files in os.walk(model_path):
        current_root = assert_path_under_directory(Path(root), models_root_path())
        for file_name in files:
            file_path = assert_path_under_directory(current_root / file_name, models_root_path())
            try:
                total += file_path.stat().st_size
            except OSError:
                continue
    return total


def prepare_model_for_text_inference(model_path: os.PathLike[str] | str) -> None:
    """Reject architectures unknown to mlx_lm, then patch configs it cannot load natively."""
    path = coerce_model_path(model_path)
    if not supports_text_mode(path):
        raise ValueError(_unsupported_text_message(path))
    config_path = path / CONFIG_JSON
    if not config_path.is_file():
        return

    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_type = config.get("model_type")
    if model_type != "gemma4_unified":
        return

    backup_path = path / CONFIG_JSON_ORIG
    if not backup_path.is_file():
        shutil.copy2(config_path, backup_path)

    config["model_type"] = "gemma4"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def prepare_model_for_multimodal_inference(model_path: os.PathLike[str] | str) -> None:
    """Restore the original unified config required by mlx_vlm."""
    path = coerce_model_path(model_path)
    backup_path = path / CONFIG_JSON_ORIG
    config_path = path / CONFIG_JSON
    if backup_path.is_file():
        shutil.copy2(backup_path, config_path)


def _safetensors_metadata(model_path: Path) -> dict[str, str]:
    """Read safetensors header metadata from the primary weights file."""
    weight_path = model_path / "model.safetensors"
    if not weight_path.is_file():
        return {}
    try:
        from safetensors import safe_open
    except ImportError:
        return {}
    try:
        with safe_open(str(weight_path), framework="np") as handle:
            return dict(handle.metadata() or {})
    except (OSError, RuntimeError, ValueError):
        return {}


def _requires_relaxed_gemma4_kv_shared_weights(model_path: Path) -> bool:
    """Return True for mlx-community Gemma 4 E2B/E4B KV-shared checkpoints."""
    config = _read_model_config(model_path)
    if config.get("model_type") != "gemma4":
        return False

    text_config = config.get("text_config") or {}
    if not text_config.get("num_kv_shared_layers"):
        return False

    return _safetensors_metadata(model_path).get("format") == "mlx"


def requires_relaxed_weight_loading(model_path: os.PathLike[str] | str) -> bool:
    """Return True when mlx_lm / mlx_vlm must ignore extra weight tensors."""
    path = coerce_model_path(model_path)
    backup_path = path / CONFIG_JSON_ORIG
    if backup_path.is_file():
        return True
    if get_model_type(model_path) == "gemma4_unified":
        return True
    return _requires_relaxed_gemma4_kv_shared_weights(path)


def sync_model_download_status() -> None:
    """Accept a failed download whose files are all there now.

    A download in progress is left alone: only its own thread knows when it ends.
    """
    from .models import ModelDownload
    from .models_folder import folder_problem

    if folder_problem():
        return
    for record in ModelDownload.objects.exclude(status__in=("COMPLETED", "DOWNLOADING")):
        try:
            local_path = coerce_model_path(record.local_path)
        except ValueError:
            continue
        if is_model_complete(local_path):
            record.status = "COMPLETED"
            record.error_message = ""
            record.save(update_fields=["status", "error_message"])


def reconcile_stale_downloads() -> None:
    """Mark interrupted downloads as failed; promote completed ones after a restart."""
    from .instance_locks import is_downloading
    from .models import ModelDownload
    from .models_folder import folder_problem

    if folder_problem():
        return
    for record in ModelDownload.objects.filter(status="DOWNLOADING"):
        if is_downloading(record.repo_id):
            continue
        try:
            local_path = coerce_model_path(record.local_path)
        except ValueError:
            record.status = "FAILED"
            record.error_message = "Invalid local model path."
            record.save(update_fields=["status", "error_message"])
            continue
        if is_model_complete(local_path):
            record.status = "COMPLETED"
            record.error_message = ""
            record.save(update_fields=["status", "error_message"])
            continue

        record.status = "FAILED"
        record.error_message = "Download interrupted by server restart."
        record.save(update_fields=["status", "error_message"])
