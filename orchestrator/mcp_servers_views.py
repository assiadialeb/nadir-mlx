"""The Tools page: add, check, turn off and remove MCP servers, and choose their tools."""

from __future__ import annotations

from typing import Any

from django.contrib import messages
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils.text import slugify
from django.views.decorators.cache import never_cache
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_GET, require_POST

from . import mcp_sign_in
from .basic_tools import BASIC
from .mcp_servers import (
    LONGEST_NAME,
    AsksToSignIn,
    Server,
    ServerError,
    add_server,
    all_servers,
    allow_tools,
    change_server,
    check_server,
    get_server,
    program_keys,
    program_server,
    remove_server,
    sign_in,
    sign_out,
    web_keys,
    web_server,
)
from .settings_views import staff_only
from .skills import models_with


def _page(request: HttpRequest, form: dict[str, Any], *, status: int = 200) -> HttpResponse:
    for name, problem in mcp_sign_in.take_finished().items():
        if problem:
            messages.error(request, f"{name}: {problem}")
        else:
            messages.success(request, f"{name} is connected. Choose the tools that a model can use.")
    return render(request, "orchestrator/mcp_servers.html", {
        "servers": [(server, models_with(server.name, "servers")) for server in all_servers()],
        "basic": BASIC,
        "basic_used_by": models_with(BASIC.name, "servers"),
        "sign_ins": mcp_sign_in.waiting(),
        "return_address": _return_address(request),
        "shown": request.GET.get("show", ""),
        "form": form,
        "longest_name": LONGEST_NAME,
    }, status=status)


def _return_address(request: HttpRequest) -> str:
    """Where the page of a server sends the browser: always on this Mac, as every service accepts it."""
    return f"http://127.0.0.1:{request.get_port()}{reverse('mcp_signed_in')}"


def _back(name: str = "") -> HttpResponse:
    return redirect(reverse("mcp_servers") + (f"?show={name}#server-{name}" if name else ""))


@staff_only
@require_GET
def servers_view(request: HttpRequest) -> HttpResponse:
    return _page(request, {})


@sensitive_post_parameters("key", "keys", "client_secret")
@staff_only
@require_POST
def add_server_view(request: HttpRequest) -> HttpResponse:
    """An address, or a program that the user agrees to run."""
    field = request.POST.get
    # Never the keys: they do not come back to the page.
    form = {name: field(name, "") for name in ("kind", "name", "address", "header", "command", "client_id")}
    try:
        name = slugify(form["name"])
        if form["kind"] == "program":
            server, keys = program_server(name, form["command"]), program_keys(field("keys", ""))
            if field("agreed") != "true":
                raise ServerError("Read the command, then say that you trust this program.")
        else:
            server, keys = web_server(name, form["address"]), web_keys(field("key", ""), form["header"])
        if form["client_id"].strip() and form["kind"] != "program":
            raise AsksToSignIn
        server = add_server(server, keys)
    except AsksToSignIn:
        return _open_sign_in(request, server, form)
    except ServerError as error:
        return _page(request, {
            **form, "error": str(error), "had_key": bool(field("key") or field("keys")),
        }, status=400)
    messages.success(request, f"{server.name} is added. Now choose the tools that a model can use.")
    return _back(server.name)


def _open_sign_in(request: HttpRequest, server: Server, form: dict[str, Any]) -> HttpResponse:
    client_id, client_secret = form.get("client_id", "").strip(), request.POST.get("client_secret", "").strip()
    try:
        sign_in(server, _return_address(request), client_id, client_secret)
    except ServerError as error:
        if form:
            return _page(request, {**form, "error": str(error), "had_key": bool(client_secret)}, status=400)
        messages.error(request, f"{server.name}: {error}")
        return _back()
    # The page opens the one of the server.
    return redirect(f"{reverse('mcp_servers')}?open={server.name}")


@staff_only
@require_POST
def sign_in_view(request: HttpRequest, name: str) -> HttpResponse:
    """Sign in again to a server that is there."""
    try:
        server = get_server(name)
    except ServerError as error:
        messages.error(request, str(error))
        return _back()
    return _open_sign_in(request, server, {})


@staff_only
@require_POST
def stop_sign_in_view(request: HttpRequest, name: str) -> HttpResponse:
    mcp_sign_in.stop(name)
    return _back()


@staff_only
@require_POST
def sign_out_view(request: HttpRequest, name: str) -> HttpResponse:
    try:
        sign_out(name)
    except ServerError as error:
        messages.error(request, str(error))
    else:
        messages.success(request, f"You are signed out of {name}.")
    return _back()


@staff_only
@require_GET
def sign_ins_view(request: HttpRequest) -> JsonResponse:
    """The servers whose page is open."""
    return JsonResponse({"waiting": sorted(mcp_sign_in.waiting())})


@never_cache
@require_GET
def signed_in_view(request: HttpRequest) -> HttpResponse:
    """The browser comes back from the page of a server. It can be another browser than the one of Nadir: no session.

    Only the address that Nadir made has the right ``state``, and it serves once.
    """
    given = request.GET.get
    is_accepted = mcp_sign_in.answer(given("state", ""), given("code", ""), given("iss", ""))
    return render(request, "orchestrator/signed_in.html", {"is_accepted": is_accepted}, status=200 if is_accepted else 400)


@staff_only
@require_POST
def switch_server_view(request: HttpRequest, name: str) -> HttpResponse:
    """Turn a server on or off, or believe it when it says that a tool only reads."""
    what = "trusts_reads" if request.POST.get("what") == "trusts_reads" else "is_on"
    try:
        change_server(name, **{what: request.POST.get("value") == "true"})
    except ServerError as error:
        messages.error(request, str(error))
        return _back()
    return _back(name if what == "trusts_reads" else "")


@staff_only
@require_POST
def allow_tools_view(request: HttpRequest, name: str) -> HttpResponse:
    try:
        allow_tools(name, request.POST.getlist("tool"))
    except ServerError as error:
        messages.error(request, str(error))
        return _back()
    messages.success(request, f"The tools of {name} are saved.")
    return _back(name)


@staff_only
@require_POST
def check_server_view(request: HttpRequest, name: str) -> HttpResponse:
    try:
        server, changed, stopped = check_server(name)
    except ServerError as error:
        messages.error(request, f"{name}: {error}")
        return _back()
    news = f" New or changed: {', '.join(changed)}." if changed else ""
    messages.success(request, f"{name} answers, with {len(server.tools)} tools.{news}")
    if stopped:
        messages.warning(request, f"Turned off, because they can now change something: {', '.join(stopped)}.")
    return _back(name)


@staff_only
@require_POST
def remove_server_view(request: HttpRequest, name: str) -> HttpResponse:
    remove_server(name)
    messages.success(request, f"{name} is removed.")
    return _back()
