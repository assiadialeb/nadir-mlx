"""The models of a helper, managed from the main Mac (MLX-242).

A fixed list of orders. The main Mac names a model by the number that the helper announced: no path and no command
travels. The helper does the work like its own page, with the same checks. Some settings are only changed there.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from typing import Any

import httpx
from pydantic import BaseModel

from orchestrator.instance_background import restart_instance_in_background
from orchestrator.instance_changes import change_lifecycle, change_options
from orchestrator.lifecycle_selectors import LIFECYCLE_MODE_MANUAL, is_on_demand_lifecycle
from orchestrator.macs import links
from orchestrator.macs.identity import LinkError
from orchestrator.model_lifecycle import delete_installed_model
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.mtp_draft_validation import resolve_draft_model_directory
from orchestrator.server_config_schema import validate_and_normalize_server_config
from orchestrator.server_manager import LaunchMode, request_instance_stop

logger = logging.getLogger(__name__)

# A model that stops frees its memory first.
_SECONDS = httpx.Timeout(60.0, connect=3.0)


class Order(StrEnum):
    START = "start"
    STOP = "stop"
    DELETE = "delete"


class Settings(BaseModel):
    mode: LaunchMode
    config: dict[str, Any]
    # Also starts a model that is off.
    restart: bool


# Settings that only the page of the helper changes: they open the network, run code of the model, or need its files.
KEPT = {"host": "Direct access", "trust_remote_code": "Allow the code of the model", "summarize": "Summarize long conversations"}

# --- On a helper ---


def obey(number: int, order: Order) -> None:
    """
    Raises:
        LookupError: no such model on this Mac.
        ValueError, RuntimeError: refused, with the reason for the user.
    """
    row = _row(number)
    logger.info("The main Mac asks: %s %s", order, row.model_name)
    if order == Order.DELETE:
        delete_installed_model(row.model_name)
    elif order == Order.START:
        _start(row)
    else:
        _stop(row)


def change(number: int, settings: Settings) -> None:
    """Same errors as ``obey``. A refused setting changes nothing."""
    row = _row(number)
    logger.info("The main Mac asks: settings %s", row.model_name)
    asked = _allowed(settings.config, row.server_config or {})
    config = validate_and_normalize_server_config(settings.mode, asked, row.model_name)
    if row.status in ("RUNNING", "LOADING") and not settings.restart:
        raise ValueError("The model is on: its settings change with a restart.")
    change_options(row, port=None, launch_mode=settings.mode, server_config=config, restart=settings.restart)


def _allowed(asked: dict[str, Any], stored: dict[str, Any]) -> dict[str, Any]:
    kept = {name: stored[name] for name in KEPT if name in stored}
    for name, label in KEPT.items():
        if asked.get(name, kept.get(name)) != kept.get(name):
            raise ValueError(f"{label}: only the page of this Mac can change it.")
    advanced, before = asked.get("advanced") or {}, stored.get("advanced") or {}
    if not isinstance(advanced, dict):
        raise ValueError("The advanced section must be a JSON object.")
    if advanced.get("adapter_path") not in (None, before.get("adapter_path")):
        raise ValueError("adapter_path: only the page of this Mac can change it.")
    draft = advanced.get("draft_model")
    if draft not in (None, "", before.get("draft_model")) and not _is_folder(draft):
        raise ValueError("draft_model: must be the folder of a model that this Mac has.")
    # Those of its own apps have their own page: ``change_options`` keeps them.
    return {**{name: value for name, value in asked.items() if name not in ("protection", "specialized")}, **kept}


def _is_folder(name: Any) -> bool:
    """Not a path, nor a name of Hugging Face: the engine would download it."""
    return isinstance(name, str) and not {"/", "\\"} & set(name) and resolve_draft_model_directory(name) is not None


def _row(number: int) -> InferenceInstance:
    row = InferenceInstance.objects.filter(pk=number).first()
    if row is None:
        raise LookupError(number)
    return row


def _start(row: InferenceInstance) -> None:
    if row.status not in ("RUNNING", "LOADING"):
        restart_instance_in_background(row)


def _stop(row: InferenceInstance) -> None:
    """A model that sleeps would wake at the next request: it becomes manual."""
    if row.status == "STOPPED" and is_on_demand_lifecycle(row.server_config):
        change_lifecycle(row, LIFECYCLE_MODE_MANUAL, "")
    else:
        request_instance_stop(row)


# --- On the main Mac ---


def ask(row: InferenceInstance, order: Order) -> None:
    """
    Raises:
        LinkError: with the reason for the user.
    """
    _post_to_model(row, order)


def ask_settings(row: InferenceInstance, settings: Settings) -> None:
    """Same errors as ``ask``."""
    _post_to_model(row, "settings", settings.model_dump())


def ask_install(mac: MacLink, repo_id: str) -> None:
    """Same errors as ``ask``."""
    _post(mac, "/downloads", {"repo_id": repo_id})


def _post_to_model(row: InferenceInstance, what: str, body: dict[str, Any] | None = None) -> None:
    _post(row.mac, f"/models/{row.elsewhere['id']}/{what}", body)


def _post(mac: MacLink, path: str, body: dict[str, Any] | None) -> None:
    try:
        with links.client(mac) as helper:
            answer = helper.post(path, json=body, timeout=_SECONDS)
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        raise LinkError(f"{mac.name} does not answer.") from error
    if answer.status_code != 200:
        raise LinkError(f"{mac.name}: {_reason(answer)}")


def _reason(answer: httpx.Response) -> str:
    try:
        said = answer.json()["detail"]
    except (ValueError, KeyError, TypeError):
        said = None
    return said[:300] if isinstance(said, str) else "it could not do it."
