"""The models of a helper, managed from the main Mac (MLX-242).

A fixed list of orders. The main Mac names a model by the number that the helper announced: no path and no command
travels. The helper does the work like its own page, with the same checks.
"""

from __future__ import annotations

import logging
from enum import StrEnum

import httpx

from orchestrator.instance_background import restart_instance_in_background
from orchestrator.instance_changes import change_lifecycle
from orchestrator.lifecycle_selectors import LIFECYCLE_MODE_MANUAL, is_on_demand_lifecycle
from orchestrator.macs import links
from orchestrator.macs.identity import LinkError
from orchestrator.model_lifecycle import delete_installed_model
from orchestrator.models import InferenceInstance
from orchestrator.server_manager import request_instance_stop

logger = logging.getLogger(__name__)

# A model that stops frees its memory first.
_SECONDS = httpx.Timeout(60.0, connect=3.0)


class Order(StrEnum):
    START = "start"
    STOP = "stop"
    DELETE = "delete"


# --- On a helper ---


def obey(number: int, order: Order) -> None:
    """
    Raises:
        LookupError: no such model on this Mac.
        ValueError, RuntimeError: refused, with the reason for the user.
    """
    row = InferenceInstance.objects.filter(pk=number).first()
    if row is None:
        raise LookupError(number)
    logger.info("The main Mac asks: %s %s", order, row.model_name)
    if order == Order.DELETE:
        delete_installed_model(row.model_name)
    elif order == Order.START:
        _start(row)
    else:
        _stop(row)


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
    try:
        with links.client(row.mac) as helper:
            answer = helper.post(f"/models/{row.elsewhere['id']}/{order}", timeout=_SECONDS)
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        raise LinkError(f"{row.mac.name} does not answer.") from error
    if answer.status_code != 200:
        raise LinkError(f"{row.mac.name}: {_reason(answer)}")


def _reason(answer: httpx.Response) -> str:
    try:
        said = answer.json()["detail"]
    except (ValueError, KeyError, TypeError):
        said = None
    return said[:300] if isinstance(said, str) else "it could not do it."
