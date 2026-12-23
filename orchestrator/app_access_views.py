"""Links that open the dashboard from the desktop app, without a sign-in page."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps

from django.contrib import messages
from django.http import Http404, HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect
from django.urls import reverse
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_POST

from orchestrator import app_access


def _assert_available(request: HttpRequest) -> None:
    if not app_access.is_enabled() or not app_access.is_from_this_mac(request):
        raise Http404


def for_the_app(view: Callable[..., HttpResponse]) -> Callable[..., HttpResponse]:
    """Only answer the desktop app of this Mac, which sends its secret."""

    @wraps(view)
    def guarded(request: HttpRequest, *args: object, **kwargs: object) -> HttpResponse:
        _assert_available(request)
        if not app_access.has_app_secret(request):
            return JsonResponse({"error": "Refused."}, status=403)
        return view(request, *args, **kwargs)

    return guarded


@never_cache
@require_POST
@for_the_app
def create_link_view(request: HttpRequest) -> HttpResponse:
    """The app sends its secret and gets a link for its window."""
    return JsonResponse({"path": reverse("app_open", args=[app_access.create_link_token()])})


@never_cache
@require_GET
def open_link_view(request: HttpRequest, token: str) -> HttpResponse:
    _assert_available(request)
    if app_access.use_link_token(token):
        app_access.open_session(request)
        return redirect("servers")
    if not request.user.is_authenticated:
        messages.error(request, "This link was already used or has expired.")
    return redirect("root")
