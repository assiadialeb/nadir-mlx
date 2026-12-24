"""Settings changed in the interface, stored in ``data/settings.json``.

The file is read before Django starts and completes the environment, so the code
that reads environment variables needs no change. A value set in the environment or
in ``.env`` always wins. API keys are not stored here: see ``orchestrator.secret_store``.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

from mlx_orchestrator.paths import nadir_home

logger = logging.getLogger(__name__)

SETTINGS_FILE_ENV = "NADIR_SETTINGS_FILE"
# Names that come from the file, passed on to child processes: without it, a child
# would take the value of its parent for one set by the user in the environment.
APPLIED_ENV = "NADIR_APPLIED_USER_SETTINGS"

MODELS_DIR_KEY = "NADIR_MODELS_DIR"
MANAGED_KEYS = (
    MODELS_DIR_KEY,
    "DJANGO_HTTP_PORT",
    "NADIR_GATEWAY_HOST",
    "NADIR_GATEWAY_ALLOWED_HOSTS",
    "NADIR_GATEWAY_PORT",
    "NADIR_GATEWAY_MAX_CONCURRENT_GLOBAL",
    "NADIR_SERVE_WITH_MCP",
    "NADIR_MCP_PORT",
    "NADIR_MCP_CAN_CHANGE_OPTIONS",
    "NADIR_MEMORY_RESERVE_GB",
    "NADIR_IDLE_OFFLOAD_ENABLED",
    "NADIR_FIRST_CHECK_ENABLED",
    "IMAGE_OUTPUT_TTL_SECONDS",
    "HF_XET_HIGH_PERFORMANCE",
)
# Held while the file is read, changed and written back.
SETTINGS_LOCK = threading.RLock()
_PUBLIC_URL = "NADIR_GATEWAY_PUBLIC_BASE_URL"


def settings_file() -> Path:
    custom = os.environ.get(SETTINGS_FILE_ENV, "").strip()
    return Path(custom) if custom else nadir_home() / "data" / "settings.json"


def read_settings_file(path: Path | None = None) -> dict[str, Any]:
    """Return ``{"values": {...}, "secrets": {...}}``; empty when there is no file."""
    target = path or settings_file()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raw = {}
    except (OSError, ValueError) as exc:
        logger.warning("Cannot read %s, its settings are ignored: %s", target, exc)
        raw = {}
    data = raw if isinstance(raw, dict) else {}
    for section in ("values", "secrets"):
        content = data.get(section)
        data[section] = {
            str(key): str(value) for key, value in content.items()
        } if isinstance(content, dict) else {}
    return data


def write_settings_file(data: dict[str, Any], path: Path | None = None) -> None:
    """Replace the file in one step, readable by its owner only."""
    target = path or settings_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".settings-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def forget_applied_settings(environ: MutableMapping[str, str]) -> None:
    """Remove what a parent process took from the file; call before reading ``.env``."""
    for key in environ.pop(APPLIED_ENV, "").split(","):
        if key:
            environ.pop(key, None)


def apply_settings_file(environ: MutableMapping[str, str], path: Path | None = None) -> None:
    """Complete ``environ`` with the file, without replacing a value already there."""
    values = read_settings_file(path)["values"]
    applied = []
    for key in MANAGED_KEYS:
        if values.get(key) and not environ.get(key, "").strip():
            environ[key] = values[key]
            applied.append(key)
    # Links to images must use an address that other devices can reach.
    first_host = values.get("NADIR_GATEWAY_ALLOWED_HOSTS", "").split(",")[0].strip()
    if "NADIR_GATEWAY_HOST" in applied and first_host and not environ.get(_PUBLIC_URL, "").strip():
        port = environ.get("NADIR_GATEWAY_PORT", "").strip() or "11380"
        environ[_PUBLIC_URL] = f"http://{first_host}:{port}"
        applied.append(_PUBLIC_URL)
    if applied:
        environ[APPLIED_ENV] = ",".join(applied)
