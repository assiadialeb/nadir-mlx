"""The models of a helper, managed from the main Mac (MLX-242).

A fixed list of orders. The main Mac names a model by the number that the helper announced: no path and no command
travels. The helper does the work like its own page, with the same checks. Some settings are only changed there.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from typing import Any

import httpx
from django.db import connection
from django.db.models import F
from pydantic import BaseModel, Field

from orchestrator.gateway_aliases import validate_instance_gateway_aliases
from orchestrator.instance_background import restart_instance_in_background
from orchestrator.instance_changes import change_lifecycle, change_options, change_when_not_in_use, edit_specialized
from orchestrator.lifecycle_selectors import LIFECYCLE_MODE_MANUAL, is_on_demand_lifecycle
from orchestrator.macs import copies, files, links, parts
from orchestrator.macs.identity import LinkError
from orchestrator.model_check import ask_check
from orchestrator.model_lifecycle import delete_installed_model
from orchestrator.model_utils import get_folder_name
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.mtp_draft_validation import resolve_draft_model_directory
from orchestrator.protection import keep_protection
from orchestrator.server_config_schema import validate_and_normalize_server_config
from orchestrator.server_manager import LaunchMode, request_instance_stop
from orchestrator.specialized_models import MOST, checked_specialized, keep_tools, without_what_stays_here

logger = logging.getLogger(__name__)

# These change while the model works.
_WITHOUT_RESTART = {"ops", "protection", "specialized", "registry"}
# A model that stops frees its memory first.
_SECONDS = httpx.Timeout(60.0, connect=3.0)


class Refused(LinkError):
    """The Mac answered no."""


class Order(StrEnum):
    START = "start"
    STOP = "stop"
    DELETE = "delete"
    CHECK = "check"


class Specialized(BaseModel):
    items: list[dict[str, Any]] = Field(max_length=MOST)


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
    elif order == Order.CHECK:
        if not ask_check(row):
            raise ValueError("Turn this model on first. Only a model that chats can be checked.")
    else:
        _stop(row)


def change(number: int, settings: Settings) -> None:
    """Same errors as ``obey``. A refused setting changes nothing."""
    row = _row(number)
    logger.info("The main Mac asks: settings %s", row.model_name)
    stored = row.server_config or {}
    config = validate_and_normalize_server_config(settings.mode, allowed(settings.config, stored), row.model_name)
    if row.status in ("RUNNING", "LOADING") and not settings.restart:
        before = validate_and_normalize_server_config(settings.mode, stored, row.model_name)
        if settings.mode != row.launch_mode or _needs_restart(config, before):
            raise ValueError("The model is on: its settings change with a restart.")
        change_when_not_in_use(row, config.get("ops") or {})
        return
    change_options(row, port=None, launch_mode=settings.mode, server_config=config, restart=settings.restart)


def run_part(asked: parts.Part) -> dict[str, Any]:
    """Its part of a model that several Macs share. Same errors as ``obey``."""
    link = links.main_link()
    logger.info("The main Mac asks: part %s of %s", asked.rank, asked.model)
    if link is None:
        raise ValueError("This link has ended.")
    config = validate_and_normalize_server_config("TEXT", allowed(asked.config, {}), asked.model)
    return {"port": parts.start(asked, config, link.certificate)}


def specialize(number: int, asked: Specialized) -> None:
    """Same errors as ``obey``. The rules and the tools for its own apps, and the summaries, stay those of this Mac."""
    row = _row(number)
    logger.info("The main Mac asks: specialized models %s", row.model_name)

    def change(before: list[dict[str, Any]]) -> list[dict[str, Any]]:
        summarized = {item["name"].casefold() for item in before if item.get("summarize")}
        return [
            {**item, "summarize": str(item.get("was") or item.get("name") or "").casefold() in summarized}
            for item in keep_tools(asked.items, before)
        ]

    edit_specialized(row, change)


def _needs_restart(config: dict[str, Any], stored: dict[str, Any]) -> bool:
    def rest(options: dict[str, Any]) -> dict[str, Any]:
        return {name: value for name, value in options.items() if name not in _WITHOUT_RESTART and value not in (None, "", {}, [])}

    return rest(config) != rest(stored)


def allowed(asked: dict[str, Any], stored: dict[str, Any]) -> dict[str, Any]:
    kept = {name: stored[name] for name in KEPT if name in stored}
    for name, label in KEPT.items():
        if asked.get(name, kept.get(name)) != kept.get(name):
            raise ValueError(f"{label}: only the page of this Mac can change it.")
    advanced, before = asked.get("advanced") or {}, stored.get("advanced") or {}
    if not isinstance(advanced, dict):
        raise ValueError("The advanced section must be a JSON object.")
    for name in ("adapter_path", "voices_path", "loras"):
        if advanced.get(name) not in (None, before.get(name)):
            raise ValueError(f"{name}: only the page of this Mac can change it.")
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


def ask_lifecycle(row: InferenceInstance, mode: str, idle_minutes: str) -> None:
    """What the model does when it is not used. Nothing restarts. Same errors as ``ask``."""
    config = {name: value for name, value in row.server_config.items() if name not in KEPT}
    config["ops"] = {**(config.get("ops") or {}), "lifecycle_mode": mode, **({"idle_minutes": idle_minutes} if idle_minutes else {})}
    ask_settings(row, Settings(mode=row.launch_mode, config=config, restart=False))


def ask_specialized(row: InferenceInstance, items: Any) -> None:
    """Replace the specialized models of a model of another Mac.

    Raises:
        ValueError: refused here, with the reason for the user.
        LinkError: refused there, or no answer.
    """
    config = row.server_config
    names = [config.get("model_id") or row.model_name, *(config.get("gateway_aliases") or [])]
    kept = keep_protection(items, config.get("specialized") or [], config.get("protection") or [])
    checked = [{**item, "summarize": False} for item in checked_specialized(kept, names)]
    config = {**config, "specialized": checked}
    validate_instance_gateway_aliases(config, row.model_name)
    # Before the answer: a renamed model is never seen without its rules.
    before = row.elsewhere
    _write_elsewhere(row, {**before, "renamed": checked})
    try:
        _post_to_model(row, "specialized", {"items": list(map(without_what_stays_here, items))})
    except Refused:
        _write_elsewhere(row, before)
        raise


def _write_elsewhere(row: InferenceInstance, elsewhere: dict[str, Any]) -> None:
    row.elsewhere = elsewhere
    row.save(update_fields=["elsewhere"])


def tell(copy: InferenceInstance, leader: InferenceInstance) -> copies.Told | None:
    """Give a copy the settings of its leader. None: its Mac does not answer, they are sent again later."""
    config, before = copies.with_settings_of(leader, copy.server_config or {}), copy.server_config or {}
    told = copies.Told(copy.pk, copies.version(leader), config, "")
    is_on = copy.status in ("RUNNING", "LOADING")
    restart = is_on and (copy.launch_mode != leader.launch_mode or _needs_restart(
        copies.shared_settings(config), copies.shared_settings(before)))
    try:
        ask_settings(copy, Settings(mode=leader.launch_mode, config=config, restart=restart))
    except Refused as error:
        return told._replace(refused=str(error))
    except LinkError:
        return None
    return told


def ask_files(mac: MacLink, wanted: files.Wanted) -> None:
    """It downloads what its part needs. Same errors as ``ask``."""
    _post(mac, "/parts/files", wanted.model_dump())


def ask_part(mac: MacLink, part: parts.Part) -> int:
    """The port where this Mac waits for the roads of the main one. Same errors as ``ask``."""
    port = _post(mac, "/parts", part.model_dump()).get("port")
    if not isinstance(port, int) or not 0 < port < 65536:
        raise LinkError(f"{mac.name}: its answer cannot be read.")
    return port


def ask_end_of_part(mac: MacLink, model: str) -> str:
    """Why its engine had already stopped, if it did. Same errors as ``ask``."""
    problem = _post(mac, "/parts/stop", {"model": model}).get("problem")
    return problem[:300] if isinstance(problem, str) else ""


def ask_everywhere(rows: list[InferenceInstance], order: Order) -> list[str]:
    """Start or stop a model on several Macs at once. Returns the reasons of those that did not do it."""
    def ask_one(row: InferenceInstance) -> str:
        try:
            if row.mac_id:
                ask(row, order)
            else:
                obey(row.pk, order)
        except (LinkError, ValueError, RuntimeError) as error:
            return str(error)
        finally:
            connection.close()
        return ""

    with ThreadPoolExecutor(max_workers=8) as workers:
        return list(filter(None, workers.map(ask_one, rows)))


def ask_install(mac: MacLink, repo_id: str) -> None:
    """With the settings of the model that is already there. Same errors as ``ask``."""
    folder = get_folder_name(repo_id)
    leader = InferenceInstance.named().filter(model_name=folder).order_by(F("mac_id").asc(nulls_first=True), "pk").first()
    settings = {"mode": leader.launch_mode, "config": copies.shared_settings(leader.server_config or {})} if leader else {}
    _post(mac, "/downloads", {"repo_id": repo_id, **settings})


def _post_to_model(row: InferenceInstance, what: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    return _post(row.mac, f"/models/{row.elsewhere['id']}/{what}", body)


def _post(mac: MacLink, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
    try:
        with links.client(mac) as helper:
            answer = helper.post(path, json=body, timeout=_SECONDS)
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        raise LinkError(f"{mac.name} does not answer.") from error
    if answer.status_code != 200:
        raise Refused(f"{mac.name}: {_reason(answer)}")
    return answer.json()


def _reason(answer: httpx.Response) -> str:
    try:
        said = answer.json()["detail"]
    except (ValueError, KeyError, TypeError):
        said = None
    return said[:300] if isinstance(said, str) else "it could not do it."
