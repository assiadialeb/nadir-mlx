"""The Tools page: add, check, turn off and remove MCP servers, and choose their tools."""

from __future__ import annotations

from typing import Any

from django.contrib import messages
from django.http import HttpRequest, HttpResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils.text import slugify
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_GET, require_POST

from .mcp_servers import (
    LONGEST_NAME,
    ServerError,
    add_server,
    all_servers,
    allow_tools,
    change_server,
    check_server,
    program_keys,
    program_server,
    remove_server,
    web_keys,
    web_server,
)
from .settings_views import staff_only


def _page(request: HttpRequest, form: dict[str, Any], *, status: int = 200) -> HttpResponse:
    return render(request, "orchestrator/mcp_servers.html", {
        "servers": all_servers(),
        "shown": request.GET.get("show", ""),
        "form": form,
        "longest_name": LONGEST_NAME,
    }, status=status)


def _back(name: str = "") -> HttpResponse:
    return redirect(reverse("mcp_servers") + (f"?show={name}#server-{name}" if name else ""))


@staff_only
@require_GET
def servers_view(request: HttpRequest) -> HttpResponse:
    return _page(request, {})


@sensitive_post_parameters("key", "keys")
@staff_only
@require_POST
def add_server_view(request: HttpRequest) -> HttpResponse:
    """An address, or a program that the user agrees to run."""
    field = request.POST.get
    # Never the keys: they do not come back to the page.
    form = {name: field(name, "") for name in ("kind", "name", "address", "header", "command")}
    try:
        name = slugify(form["name"])
        if form["kind"] == "program":
            server, keys = program_server(name, form["command"]), program_keys(field("keys", ""))
            if field("agreed") != "true":
                raise ServerError("Read the command, then say that you trust this program.")
        else:
            server, keys = web_server(name, form["address"]), web_keys(field("key", ""), form["header"])
        server = add_server(server, keys)
    except ServerError as error:
        return _page(request, {
            **form, "error": str(error), "had_key": bool(field("key") or field("keys")),
        }, status=400)
    messages.success(request, f"{server.name} is added. Now choose the tools that a model can use.")
    return _back(server.name)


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
