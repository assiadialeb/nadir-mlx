"""What a chat model can really do, as checked after its first start (MLX-195).

``data/model-checks.json`` keeps the results. A result belongs to the files of the model, to the options
that matter and to the version of the engine: when one of them changes, the model has no result.
The results only inform: they never block a request. ``model_check_runner`` asks the questions.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from django.conf import settings
from django.utils import timezone

from mlx_orchestrator.user_settings import write_settings_file
from orchestrator.answer_defaults import CHAT_MODES
from orchestrator.env_utils import env_bool
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.instance_locks import runtime_state_dir
from orchestrator.model_utils import _read_model_config, instance_reads_images, resolve_model_dir
from orchestrator.models import InferenceInstance
from orchestrator.translation import instance_languages

logger = logging.getLogger(__name__)

ENABLED_SETTING = "NADIR_FIRST_CHECK_ENABLED"
MOST_SECONDS = 60.0
TEXT, TOOLS, JSON, IMAGES, THINKS, NO_THOUGHTS = "text", "tools", "json", "images", "thinks", "no_thoughts"
LABELS = {
    TEXT: "Answers a question",
    TOOLS: "Uses tools",
    JSON: "Answers in a JSON format",
    IMAGES: "Reads images",
    THINKS: "Thinks before it answers",
    NO_THOUGHTS: "Answers without thinking",
}
_MOST_KEPT = 200
_OPTIONS_THAT_MATTER = (
    "adapter_path", "draft_model", "draft_kind", "chat_template_args", "enable_thinking", "thinking_budget",
    "kv_bits", "kv_quant_scheme",
)
_ENGINES = {"TEXT": "mlx-lm", "MULTIMODAL": "mlx-vlm"}


# --- What a result belongs to ---


def check_key(instance: InferenceInstance) -> str:
    """Changes with the model, the options that matter and the engine. Empty for a model that is not there."""
    config = instance.server_config or {}
    advanced = config.get("advanced") or {}
    try:
        files = _files(resolve_model_dir(instance.model_name))
    except (OSError, ValueError):
        return ""
    options = [config.get("trust_remote_code"), config.get("max_kv_size"), *map(advanced.get, _OPTIONS_THAT_MATTER)]
    if advanced.get("draft_model") and instance.launch_mode == "MULTIMODAL":
        options.append("json")  # Nadir did not ask these models for JSON before MLX-257: ask them again.
    parts = [instance.model_name, instance.launch_mode, _engine(instance.launch_mode), files, options]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _files(folder: Path) -> list[Any]:
    """The settings of the model, then the size and the date of its other files."""
    found = [
        [path.name, path.stat().st_size, path.stat().st_mtime_ns]
        for path in sorted(folder.iterdir())
        # Nadir itself writes config.json for some models: only what it says counts.
        if path.suffix in (".safetensors", ".jinja", ".json") and path.name != "config.json"
    ]
    return [_read_model_config(folder), found]


def _engine(launch_mode: str) -> str:
    try:
        return version(_ENGINES[launch_mode])
    except (KeyError, PackageNotFoundError):
        return ""


# --- The file ---


def _file() -> Path:
    return Path(settings.NADIR_HOME) / "data" / "model-checks.json"


def read_checks() -> dict[str, dict[str, Any]]:
    """The checks by key. A file that cannot be read is the same as no result."""
    try:
        stored = json.loads(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {key: item for key, item in stored.items() if isinstance(item, dict)} if isinstance(stored, dict) else {}


def checks_stamp() -> int:
    """Changes with the file, for the pages that follow it."""
    try:
        return _file().stat().st_mtime_ns
    except OSError:
        return 0


@contextmanager
def _changing() -> Iterator[dict[str, dict[str, Any]]]:
    """Read, change and write the file: the page and the gateway are two programs."""
    with open(runtime_state_dir() / "model-checks.lock", "w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        checks = read_checks()
        yield checks
        latest = sorted(checks.items(), key=lambda item: str(item[1].get("at", "")))[-_MOST_KEPT:]
        write_settings_file(dict(latest), _file())


# --- Ask for a check ---


def is_automatic() -> bool:
    return env_bool(ENABLED_SETTING, True)


def ask_check(instance: InferenceInstance) -> bool:
    """Check this server as soon as it is quiet. The former result is forgotten.

    Returns:
        False for a server that cannot be checked: it does not chat, or it does not run.
    """
    key = check_key(instance) if _can_be_checked(instance) else ""
    if not key:
        return False
    with _changing() as checks:
        checks[key] = {
            "model": instance.model_name, "results": {}, "spent": 0.0, "at": timezone.now().isoformat(),
            # A check waits for this process only: a server that wakes up later is not a first start.
            "waiting": {"server": instance.pk, "pid": instance.pid},
        }
    return True


def _can_be_checked(instance: InferenceInstance) -> bool:
    return instance.launch_mode in CHAT_MODES and instance.status == "RUNNING"


def ask_after_start(instance: InferenceInstance, *, automatic: bool = False) -> None:
    """After a start, but not when a model wakes up: check a model that has no result. Never fails.

    After an automatic restart, only a model that was never asked: the former check may be what stopped it.
    """
    try:
        if not is_automatic() or not _can_be_checked(instance):
            return
        former = read_checks().get(check_key(instance))
        if former is None or not (automatic or former.get("is_done")):
            ask_check(instance)
    except Exception:
        logger.exception("The check of %s could not be asked", instance.model_name)


# --- For the check itself ---


def waiting_checks() -> dict[str, dict[str, Any]]:
    return {key: item for key, item in read_checks().items() if item.get("waiting")}


def forget_waiting(key: str) -> None:
    """The server stopped: what was found is kept."""
    with _changing() as checks:
        checks.get(key, {}).pop("waiting", None)


def save_check(key: str, results: dict[str, bool | None], *, spent: float, is_done: bool) -> None:
    with _changing() as checks:
        check = checks.get(key)
        if check is None:
            return
        check |= {"results": results, "spent": round(spent, 1), "is_done": is_done, "at": timezone.now().isoformat()}
        if is_done:
            check.pop("waiting", None)
    clear_gateway_route_cache()


# --- For the page and the apps ---


def check_of(instance: InferenceInstance, checks: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The result of a model of this Mac; None for a model that does not chat."""
    if instance.launch_mode not in CHAT_MODES:
        return None
    check = checks.get(check_key(instance), {})
    waiting = check.get("waiting") or {}
    return {
        "results": check.get("results") or {},
        "at": check.get("at"),
        "is_waiting": waiting == {"server": instance.pk, "pid": instance.pid} and instance.status == "RUNNING",
    }


def check_summary(instance: InferenceInstance, checks: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """What the page shows; None for a model that does not chat."""
    check = instance.facts.get("check") if instance.mac_id else check_of(instance, checks)
    if check is None:
        return None
    results = check["results"]
    labels = {TEXT: "Translates"} if instance_languages(instance) else LABELS
    words = {True: "Works", False: "Does not work"}
    return {
        "rows": [
            {"label": label, "word": words.get(results.get(name), "Not checked"), "result": results.get(name)}
            for name, label in labels.items()
            if name != IMAGES or instance_reads_images(instance)
        ],
        "at": datetime.fromisoformat(check["at"]) if results else None,
        "is_waiting": check["is_waiting"],
        "can_ask": instance.status == "RUNNING",
    }


def capabilities(instance: InferenceInstance, checks: dict[str, dict[str, Any]]) -> dict[str, bool | None] | None:
    """What the apps read in /v1/models: true, false, or null when it was not checked."""
    if instance.launch_mode not in CHAT_MODES:
        return None
    if instance.mac_id:
        return instance.facts["capabilities"]
    if instance_languages(instance):
        return {"tools": False, "json": False, "reasoning": False, "images": None}
    results = checks.get(check_key(instance), {}).get("results") or {}
    return {
        "tools": results.get(TOOLS),
        "json": results.get(JSON),
        "reasoning": results.get(THINKS),
        "images": results.get(IMAGES) if instance_reads_images(instance) else False,
    }
