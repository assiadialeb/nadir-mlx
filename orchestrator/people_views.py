"""The People page: people, groups, keys, and the journal of their changes (MLX-205)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from django.contrib import messages
from django.http import HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST

from . import budgets, costs, people, secret_store
from .models import PeopleChange, PeopleGroup, Person, PersonKey
from .settings_views import staff_only

CHANGES_SHOWN = 100


def _person_rows(groups: list[PeopleGroup]) -> list[dict[str, Any]]:
    rows = []
    for person in Person.objects.select_related("main_group").prefetch_related("groups", "keys"):
        mine = {group.pk for group in person.groups.all()}
        rows.append({
            "person": person, "keys": person.keys.all(), "place": f"person-{person.pk}",
            "groups": [{"group": group, "is_in": group.pk in mine} for group in groups],
            "limits": people.limits_in_words(person),
        })
    return rows


def _group_rows(groups: list[PeopleGroup], names: list[str]) -> list[dict[str, Any]]:
    rows = []
    for group in groups:
        given = {model.name for model in group.models.all()}
        gone = sorted(given - {name.casefold() for name in names})
        rows.append({
            "group": group, "place": f"group-{group.pk}", "count": len(given), "people": group.people.all(),
            "limits": people.limits_in_words(group),
            "models": [{"name": name, "is_given": name.casefold() in given} for name in names]
            + [{"name": name, "is_given": True, "is_gone": True} for name in gone],
        })
    return rows


def _page(request: HttpRequest, **more: Any) -> HttpResponse:
    groups = list(PeopleGroup.objects.prefetch_related("models", "people"))
    names = people.model_names()
    rows = _person_rows(groups)
    return render(request, "orchestrator/people.html", {
        "has_key": secret_store.is_configured(secret_store.GATEWAY_KEY_NAME),
        "people": rows, "groups": _group_rows(groups, names),
        "new_groups": [{"group": group, "is_in": False} for group in groups],
        "new_models": [{"name": name, "is_given": False} for name in names],
        "changes": PeopleChange.objects.all()[:CHANGES_SHOWN], "changes_shown": CHANGES_SHOWN,
        "longest_name": people.LONGEST_NAME, "currency": costs.currency(), "open": request.GET.get("open", ""), **more,
    })


Limits = Callable[[Mapping[str, str]], dict[str, Any]]


def _person_limits(form: Mapping[str, str]) -> dict[str, Any]:
    return {**budgets.read_budget(form), "requests_at_once": budgets.read_requests_at_once(form)}


def _back(place: str = "") -> HttpResponse:
    """To the page, with the line that was changed still open."""
    return redirect(reverse("people") + (f"?open={place}#{place}" if place else ""))


def _try(request: HttpRequest, change: Callable[..., Any], *values: Any, done: str, limits: Limits | None = None, **named: Any) -> Any:
    """Make a change in the name of who is signed in, and say how it went. None when it was refused."""
    try:
        if limits:
            named["limits"] = limits(request.POST)
        result = change(request.user.get_username(), *values, **named)
    except ValueError as error:
        messages.error(request, f"Nothing was changed. {error}")
        return None
    messages.success(request, done)
    return result or True


def _person_form(request: HttpRequest) -> dict[str, Any]:
    groups = [int(value) for value in request.POST.getlist("groups") if value.isdecimal()]
    main = request.POST.get("main_group", "")
    return {
        "is_app": request.POST.get("kind") == "app", "groups": groups,
        "main_group": int(main) if main.isdecimal() else None,
    }


@staff_only
@require_GET
def people_view(request: HttpRequest) -> HttpResponse:
    return _page(request)


@staff_only
@require_POST
def add_person_view(request: HttpRequest) -> HttpResponse:
    # Without this key, a gateway limited to this Mac is open to everybody.
    if not secret_store.is_configured(secret_store.GATEWAY_KEY_NAME):
        messages.error(request, "Create the key for your apps in Settings first.")
        return _back()
    name = request.POST.get("name", "")
    person = _try(request, people.add_person, name, done="Added. Now create a key below.", limits=_person_limits, **_person_form(request))
    return _back(f"person-{person.pk}" if person else "")


@staff_only
@require_POST
def change_person_view(request: HttpRequest, person_id: int) -> HttpResponse:
    person = get_object_or_404(Person, pk=person_id)
    name = request.POST.get("name", "")
    _try(request, people.change_person, person, name, done="Saved. The next request uses it.", limits=_person_limits, **_person_form(request))
    return _back(f"person-{person_id}")


@staff_only
@require_POST
def suspend_person_view(request: HttpRequest, person_id: int) -> HttpResponse:
    person, is_active = get_object_or_404(Person, pk=person_id), request.POST.get("is_active") == "true"
    done = f"{person.name} can use the models again." if is_active else f"{person.name} is suspended. The next request is refused."
    _try(request, people.suspend_person, person, is_active=is_active, done=done)
    return _back(f"person-{person_id}")


@staff_only
@require_POST
def remove_person_view(request: HttpRequest, person_id: int) -> HttpResponse:
    person = get_object_or_404(Person, pk=person_id)
    _try(request, people.remove_person, person, done=f"{person.name} is removed.")
    return _back()


@staff_only
@require_POST
def add_key_view(request: HttpRequest, person_id: int) -> HttpResponse:
    """The page of this answer is the only one with the key: Nadir could not show it again."""
    person = get_object_or_404(Person, pk=person_id)
    name = request.POST.get("name", "")
    key = _try(request, people.add_key, person, name, done="Key created.")
    if key is None:
        return _back(f"person-{person_id}")
    return _page(request, new_key={"key": key, "name": name, "person": person.name}, open=f"person-{person_id}")


@staff_only
@require_POST
def remove_key_view(request: HttpRequest, key_id: int) -> HttpResponse:
    key = get_object_or_404(PersonKey.objects.select_related("person"), pk=key_id)
    _try(request, people.remove_key, key, done="Key removed. The next request with it is refused.")
    return _back(f"person-{key.person_id}")


@staff_only
@require_POST
def add_group_view(request: HttpRequest) -> HttpResponse:
    group = _try(
        request, people.add_group, request.POST.get("name", ""), request.POST.getlist("models"), done="Group added.",
        limits=budgets.read_budget,
    )
    return _back(f"group-{group.pk}" if group else "")


@staff_only
@require_POST
def change_group_view(request: HttpRequest, group_id: int) -> HttpResponse:
    group = get_object_or_404(PeopleGroup, pk=group_id)
    name, models = request.POST.get("name", ""), request.POST.getlist("models")
    _try(request, people.change_group, group, name, models, done="Saved. The next request uses it.", limits=budgets.read_budget)
    return _back(f"group-{group_id}")


@staff_only
@require_POST
def remove_group_view(request: HttpRequest, group_id: int) -> HttpResponse:
    group = get_object_or_404(PeopleGroup, pk=group_id)
    _try(request, people.remove_group, group, done=f"The group {group.name} is removed.")
    return _back()
