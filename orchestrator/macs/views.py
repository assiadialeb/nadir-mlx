"""The page that links this Mac with others (MLX-225)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from django.contrib import messages
from django.http import Http404, HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from orchestrator.app_settings import network_addresses
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.gateway_aliases import instance_gateway_aliases
from orchestrator.instance_locks import InstanceSlotBusy
from orchestrator.lifecycle_selectors import is_on_demand_lifecycle
from orchestrator.macs import copies, links, offer, orders, pairing, rdma
from orchestrator.macs.identity import LinkError
from orchestrator.macs.load import Load, load_of_this_mac
from orchestrator.macs.rows import managed_rows
from orchestrator.macs.shared import waits
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.playground_tools import servers_to_choose
from orchestrator.reasoning_levels import reasoning_choices, reasoning_in_use
from orchestrator.translation import instance_languages, menu_of
from orchestrator.server_config_schema import config_for_another_mac
from orchestrator.server_manager import parse_launch_mode
from orchestrator.settings_views import staff_only
from orchestrator.skills import skills_to_choose

_PAGE = "orchestrator/macs.html"


def _state_of_mac(link: MacLink) -> dict[str, Any]:
    try:
        state = links.read_state(link)
        return {"version": state["version"], "load": Load.model_validate(state.get("load", {}))}
    except (LinkError, ValueError) as error:
        return {"problem": str(error) if isinstance(error, LinkError) else "Its answer cannot be read."}


def _helpers() -> list[dict[str, Any]]:
    helpers = list(links.helpers())
    with ThreadPoolExecutor(max_workers=8) as workers:
        states = list(workers.map(_state_of_mac, helpers))
    return [{**state, "link": link} for state, link in zip(states, helpers, strict=True)]


def _model_rows(link: MacLink | None) -> list[dict[str, Any]]:
    rows = InferenceInstance.anywhere.filter(mac=link, stand_in_for__isnull=True).select_related("mac").order_by("model_name", "pk")
    return [{"names": ", ".join(instance_gateway_aliases(row)), "state": _state_of_model(row), "problem": row.problem} for row in rows]


def _state_of_model(row: InferenceInstance) -> str:
    if row.mac and not row.mac.is_here:
        return "Its Mac does not answer"
    if row.status == "STOPPED" and is_on_demand_lifecycle(row.server_config):
        return "Asleep"
    return {"RUNNING": "Ready", "LOADING": "Starting", "STOPPED": "Stopped"}.get(row.status, "Failed")


@staff_only
@require_GET
def macs_view(request: HttpRequest) -> HttpResponse:
    return render(request, _PAGE, {
        "main": links.main_link(), "helpers": _helpers(),
        "no_rdma": rdma.missing() if MacLink.objects.filter(is_direct=True).exists() else "",
        "invitation": pairing.invitation(), "state": _state(),
        "addresses": network_addresses(),
    })


@staff_only
@require_GET
def fleet_view(request: HttpRequest) -> HttpResponse:
    helpers = _helpers()
    if not helpers:
        return redirect("settings_macs")
    here = {**links.about_me(), "load": load_of_this_mac(), "models": _model_rows(None)}
    return render(request, "orchestrator/fleet.html", {
        "macs": [here, *({**mac, "name": mac["link"].name, "models": _model_rows(mac["link"])} for mac in helpers)],
    })


@staff_only
@require_POST
def aside_view(request: HttpRequest, link_id: int) -> HttpResponse:
    """A Mac put aside finishes its requests, and receives no new one."""
    links.helpers().filter(pk=link_id).update(is_aside=request.POST.get("is_aside") == "yes")
    clear_gateway_route_cache()
    return redirect("macs")


@staff_only
@require_POST
def order_view(request: HttpRequest, row_id: int, order: str) -> HttpResponse:
    """Start, stop or delete a model of another Mac (MLX-242). That Mac says whether it accepts."""
    if order not in list(orders.Order):
        raise Http404
    row = _model_there(row_id)
    try:
        orders.ask(row, orders.Order(order))
    except LinkError as error:
        messages.error(request, str(error))
    else:
        done = {"start": "is starting", "stop": "is off", "delete": "is deleted", "check": "will be checked"}[order]
        messages.success(request, f"{row.model_name} {done} on {row.mac.name}.")
    return redirect("servers")


@staff_only
@require_POST
def everywhere_view(request: HttpRequest, row_id: int, order: str) -> HttpResponse:
    """Start or stop a model on every Mac that has it (MLX-249)."""
    if order not in (orders.Order.START, orders.Order.STOP):
        raise Http404
    leader = get_object_or_404(InferenceInstance.anywhere.select_related("mac"), pk=row_id)
    refused = orders.ask_everywhere(managed_rows(leader), orders.Order(order))
    for reason in refused:
        messages.error(request, reason)
    if not refused:
        messages.success(request, f"{leader.model_name} is {'starting' if order == orders.Order.START else 'off'} on every Mac.")
    return redirect("servers")


@staff_only
@require_POST
def share_view(request: HttpRequest) -> HttpResponse:
    """Share a model that is too large for this Mac, as its window showed it (MLX-295)."""
    asked, number = request.POST, request.POST.get("instance", "")
    try:
        row = offer.share(request.user, {
            "instance": get_object_or_404(InferenceInstance, pk=int(number)) if number else None,
            "model": asked.get("model", ""), "mode": asked.get("mode", ""), "settings": asked.get("settings", ""),
            "layers": _numbers(asked.get("layers", "")), "macs": _numbers(asked.get("macs", "")),
            "downloads": _numbers(asked.get("downloads", "")), "direct": asked.get("direct") == "yes",
        })
    except (ValueError, LinkError, InstanceSlotBusy) as error:
        messages.error(request, str(error))
    else:
        waiting = " and ".join(wait.mac for wait in waits(row))
        messages.success(
            request, f"The download of its part starts on {waiting}." if waiting
            else f"{row.model_name} is starting on {len(row.shared['parts'])} Macs.")
    return redirect("servers")


def _numbers(text: str) -> list[int]:
    return [int(number) for number in text.split(",")]


@staff_only
@require_POST
def download_part_view(request: HttpRequest, row_id: int) -> HttpResponse:
    """After a failed download, or when the files were deleted there (MLX-296)."""
    row = get_object_or_404(InferenceInstance, pk=row_id)
    try:
        names = offer.download_again(row)
    except (LinkError, ValueError) as error:
        messages.error(request, str(error))
    else:
        messages.success(request, f"The download of its part starts on {' and '.join(names)}." if names else "Nothing is missing.")
    return redirect("servers")


@staff_only
@require_POST
def stop_sharing_view(request: HttpRequest, row_id: int) -> HttpResponse:
    row = get_object_or_404(InferenceInstance, pk=row_id)
    try:
        offer.stop_sharing(row)
    except (RuntimeError, ValueError, InstanceSlotBusy) as error:
        messages.error(request, str(error))
    else:
        messages.success(request, f"{row.model_name} is off, and no longer shared.")
    return redirect("servers")


@staff_only
@require_POST
def follow_view(request: HttpRequest, row_id: int) -> HttpResponse:
    """Give a copy the settings of the model again (MLX-249)."""
    copies.ask_again(get_object_or_404(InferenceInstance.anywhere, pk=row_id, mac__isnull=False))
    return redirect("servers")


@staff_only
@require_POST
def lifecycle_view(request: HttpRequest, row_id: int) -> HttpResponse:
    row = _model_there(row_id)
    try:
        orders.ask_lifecycle(row, request.POST.get("lifecycle_mode", ""), (request.POST.get("idle_minutes") or "").strip())
    except LinkError as error:
        messages.error(request, str(error))
    return redirect("servers")


@staff_only
@require_http_methods(["GET", "POST"])
def specialized_view(request: HttpRequest, row_id: int) -> JsonResponse:
    """The window of the specialized models, for a model of another Mac (MLX-250)."""
    row = _model_there(row_id)
    if request.method == "GET":
        return JsonResponse({
            "items": row.server_config.get("specialized") or [], "isElsewhere": True,
            "reasoning": reasoning_choices(row), "reasoning_in_use": reasoning_in_use(row),
            "languages": menu_of(instance_languages(row)), **skills_to_choose(row), "servers": servers_to_choose(row),
        })
    try:
        orders.ask_specialized(row, json.loads(request.body))
    except json.JSONDecodeError:
        return JsonResponse({"error": "The page sent an unexpected message. Reload it."}, status=400)
    except (LinkError, ValueError) as error:
        return JsonResponse({"error": str(error)}, status=400)
    return JsonResponse({})


def _model_there(row_id: int) -> InferenceInstance:
    return get_object_or_404(InferenceInstance.anywhere.select_related("mac"), pk=row_id, mac__isnull=False)


@staff_only
@require_POST
def model_settings_view(request: HttpRequest, row_id: int) -> HttpResponse:
    """The options of a model of another Mac (MLX-242). That Mac checks them, and applies them."""
    row = _model_there(row_id)
    try:
        leader = copies.leader_of(row)
        mode = parse_launch_mode(leader.launch_mode if leader else request.POST.get("launch_mode"))
        config = config_for_another_mac(request.POST, mode)
        for name in orders.KEPT:
            config.pop(name, None)
        if leader:  # Only what depends on its Mac is its own.
            config = copies.with_settings_of(leader, config)
        orders.ask_settings(row, orders.Settings(mode=mode, config=config, restart=request.POST.get("restart_after") == "1"))
    except (LinkError, ValueError) as error:
        messages.error(request, str(error))
    else:
        messages.success(request, f"The options of {row.model_name} are saved on {row.mac.name}.")
    return redirect("servers")


@staff_only
@require_POST
def manage_view(request: HttpRequest) -> HttpResponse:
    """On a helper: let the main Mac manage the models of this one, or not any more."""
    MacLink.objects.filter(role=MacLink.MAIN).update(may_manage=request.POST.get("may_manage") == "yes")
    return redirect("settings_macs")


@staff_only
@require_POST
def direct_view(request: HttpRequest, link_id: int) -> HttpResponse:
    """Accept the direct cable with this Mac, that nothing encrypts, or not any more (MLX-297)."""
    MacLink.objects.filter(pk=link_id).update(is_direct=request.POST.get("is_direct") == "yes")
    return redirect("settings_macs")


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
