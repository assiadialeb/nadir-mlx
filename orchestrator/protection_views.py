"""The Protection page: adjust the rules, try them on a text, choose them for each model (MLX-186)."""

from __future__ import annotations

from typing import Any

from django.contrib import messages
from django.http import Http404, HttpRequest, HttpResponse, QueryDict
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST

from . import protection
from .answer_defaults import CHAT_MODES
from .gateway_aliases import instance_gateway_alias
from .instance_changes import change_protection
from .instance_locks import InstanceSlotBusy
from .models import InferenceInstance
from .protection import PERSONAL, RULES, SECRETS, SIZE, WORDS, ProtectionError, Rules, try_rules
from .protection_finders import PERSONAL_KINDS, Found
from .settings_views import staff_only
from .specialized_models import specialized_models

LONGEST_TRIAL = 20_000

_TITLES = {
    PERSONAL: ("Personal data", "Email addresses, phone numbers, IBAN, bank cards, French social security numbers."),
    SECRETS: ("Secrets", "API keys, passwords, private keys."),
    WORDS: ("Forbidden words", "Your own list: the name of a project, of a customer..."),
    SIZE: ("Size of the request", "Refuses a request that is too long."),
}
_ACTIONS = {
    protection.OFF: "Do nothing", protection.WARN: "Note in Activity", protection.MASK: "Hide", protection.BLOCK: "Refuse",
}
_KINDS = {
    "EMAIL": "Email addresses", "PHONE": "Phone numbers", "IBAN": "IBAN", "CARD": "Bank cards",
    "SOCIAL_SECURITY": "French social security numbers",
}
_LISTS = ("exceptions", "formats", "words")


def _rows(rules: Rules) -> list[dict[str, Any]]:
    """What the page shows of each rule."""
    rows = []
    for name, rule in rules.items():
        title, about = _TITLES[name]
        actions = [(value, label) for value, label in _ACTIONS.items() if name != SIZE or value != protection.MASK]
        rows.append({
            "name": name, "title": title, "about": about, "rule": rule, "actions": actions,
            "lists": {field: "\n".join(getattr(rule, field)) for field in _LISTS if hasattr(rule, field)},
        })
    return rows


def _model_rows() -> list[dict[str, Any]]:
    """Each name of the models that chat, with its rules."""
    rows = []
    for instance in InferenceInstance.objects.filter(launch_mode__in=CHAT_MODES).order_by("model_name", "port"):
        config = instance.server_config or {}
        names = [("", instance_gateway_alias(instance), config.get("protection") or ())]
        names += [(special.name, special.name, special.protection) for special in specialized_models(config)]
        rows += [
            {
                "id": instance.pk, "special": special, "name": name,
                "switches": [{"rule": rule, "title": _TITLES[rule][0], "is_on": rule in chosen} for rule in RULES],
            }
            for special, name, chosen in names
        ]
    return rows


def _page(request: HttpRequest, *, status: int = 200, **more: Any) -> HttpResponse:
    try:
        rules, problem = protection.protection_rules(), ""
    except ProtectionError as error:
        rules, problem = {}, str(error)
    return render(request, "orchestrator/protection.html", {
        "rules": _rows(rules), "problem": problem, "models": _model_rows(), "titles": [title for title, _about in _TITLES.values()],
        "kinds": _KINDS.items(), "most_characters": LONGEST_TRIAL, "longest_limit": protection.LONGEST_REQUEST, **more,
    }, status=status)


@staff_only
@require_GET
def protection_view(request: HttpRequest) -> HttpResponse:
    return _page(request)


def _given(name: str, post: QueryDict) -> dict[str, Any]:
    """The settings of a rule from its form."""
    given: dict[str, Any] = {field: post[field] for field in ("question", "answer", "message", "limit") if field in post}
    given |= {field: post[field].splitlines() for field in _LISTS if field in post}
    if name == PERSONAL:
        given["kinds"] = [kind for kind in PERSONAL_KINDS if kind in post.getlist("kinds")]
    return given


@staff_only
@require_POST
def save_rule_view(request: HttpRequest, name: str) -> HttpResponse:
    if name not in RULES:
        raise Http404
    title = _TITLES[name][0]
    try:
        protection.save_rule(name, _given(name, request.POST))
    except (ValueError, ProtectionError) as error:
        messages.error(request, f"{title}: nothing was saved. {error}")
    else:
        messages.success(request, f"{title}: saved. The next request uses it.")
    return redirect(reverse("protection") + f"#rule-{name}")


@staff_only
@require_POST
def switch_rule_view(request: HttpRequest, instance_id: int) -> HttpResponse:
    """Turn a rule on or off for one name of a model. It applies to the next request."""
    instance = get_object_or_404(InferenceInstance, id=instance_id)
    try:
        change_protection(
            instance, request.POST.get("special", ""), request.POST.get("rule", ""), is_on=request.POST.get("is_on") == "true",
        )
    except (ValueError, InstanceSlotBusy) as error:
        messages.error(request, str(error))
    return redirect("protection")


@staff_only
@require_POST
def try_view(request: HttpRequest) -> HttpResponse:
    """Show what the rules find in a text. It is not kept, and no model reads it."""
    text = request.POST.get("text", "").replace("\r\n", "\n")
    if len(text) > LONGEST_TRIAL:
        return _page(request, status=400, trial={"error": f"Try a text of {LONGEST_TRIAL} characters at most."})
    try:
        found = try_rules(protection.protection_rules(), text)
    except ProtectionError as error:
        return _page(request, status=400, trial={"text": text, "error": str(error)})
    return _page(request, trial={"text": text, "is_done": True, "found": found, "pieces": _pieces(text, found)})


def _pieces(text: str, found: list[tuple[str, Found]]) -> list[dict[str, str]]:
    """The text in order, each value with the rule that found it."""
    pieces, place = [], 0
    for rule, item in found:
        pieces.append({"text": text[place:item.start]})
        pieces.append({"text": text[item.start:item.end], "rule": _TITLES[rule][0]})
        place = item.end
    return [piece for piece in [*pieces, {"text": text[place:]}] if piece["text"]]
