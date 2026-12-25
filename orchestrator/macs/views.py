"""The page that links this Mac with others (MLX-225)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from django.contrib import messages
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_POST

from orchestrator.app_settings import network_addresses
from orchestrator.gateway_aliases import instance_gateway_aliases
from orchestrator.lifecycle_selectors import is_on_demand_lifecycle
from orchestrator.macs import links, pairing
from orchestrator.macs.identity import LinkError
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.settings_views import staff_only

_PAGE = "orchestrator/macs.html"


def _state_of_mac(link: MacLink) -> dict[str, Any]:
    try:
        return {"version": links.read_state(link)["version"]}
    except LinkError as error:
        return {"problem": str(error)}


def _model_rows(link: MacLink) -> list[dict[str, Any]]:
    rows = InferenceInstance.anywhere.filter(mac=link).select_related("mac").order_by("model_name", "pk")
    return [{"names": ", ".join(instance_gateway_aliases(row)), "state": _state_of_model(row), "problem": row.problem} for row in rows]


def _state_of_model(row: InferenceInstance) -> str:
    if not row.mac.is_here:
        return "Its Mac does not answer"
    if row.status == "STOPPED" and is_on_demand_lifecycle(row.server_config):
        return "Asleep"
    return {"RUNNING": "Ready", "LOADING": "Starting", "STOPPED": "Stopped"}.get(row.status, "Failed")


@staff_only
@require_GET
def macs_view(request: HttpRequest) -> HttpResponse:
    helpers = list(links.helpers())
    with ThreadPoolExecutor(max_workers=8) as workers:
        states = list(workers.map(_state_of_mac, helpers))
    rows = [{**state, "link": link, "models": _model_rows(link)} for state, link in zip(states, helpers, strict=True)]
    return render(request, _PAGE, {
        "main": links.main_link(), "helpers": rows, "invitation": pairing.invitation(), "state": _state(),
        "addresses": network_addresses(),
    })


def _state() -> str:
    """What changes without the user: the page is read again when it does."""
    main, invitation = links.main_link(), pairing.invitation()
    waits = ("candidate" if invitation.candidate else "code") if invitation else ""
    return f"{waits}:{main.pk if main else ''}:{main.is_accepted if main else ''}"


@staff_only
@require_GET
def state_view(request: HttpRequest) -> JsonResponse:
    return JsonResponse({"state": _state()})


def _done(request: HttpRequest, work: Any, *arguments: Any, said: str = "") -> HttpResponse:
    try:
        work(*arguments)
    except LinkError as error:
        messages.error(request, str(error))
    else:
        if said:
            messages.success(request, said)
    return redirect("settings_macs")


@staff_only
@require_POST
def invite_view(request: HttpRequest) -> HttpResponse:
    return _done(request, pairing.invite)


@staff_only
@require_POST
def cancel_view(request: HttpRequest) -> HttpResponse:
    return _done(request, pairing.forget_invitation)


@staff_only
@require_POST
def accept_view(request: HttpRequest) -> HttpResponse:
    return _done(request, pairing.accept, said="The Mac is linked.")


@staff_only
@require_POST
def join_view(request: HttpRequest) -> HttpResponse:
    return _done(request, pairing.join, request.POST.get("address", ""), request.POST.get("code", ""))


@staff_only
@require_POST
def end_view(request: HttpRequest, link_id: int) -> HttpResponse:
    return _done(request, links.end, get_object_or_404(MacLink, pk=link_id), said="The link is ended.")
