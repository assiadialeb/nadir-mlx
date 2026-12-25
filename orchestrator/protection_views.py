"""The Protection page: adjust the rules, try them on a text, choose them for each model (MLX-186), add some (MLX-209)."""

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
from .instance_changes import change_protection, delete_rule, names_that_follow
from .instance_locks import InstanceSlotBusy
from .models import InferenceInstance
from .protection import (
    PERSONAL, RULES, SECRETS, SIZE, TITLES, WORDS, OwnRule, ProtectionError, Rules, is_own, title_of, try_rules,
)
from .protection_examples import EXAMPLES
from .protection_finders import PERSONAL_KINDS, Found
from .settings_views import staff_only
from .specialized_models import specialized_models

LONGEST_TRIAL = 20_000

_ABOUT = {
    PERSONAL: "Email addresses, phone numbers, IBAN, bank cards, French social security numbers.",
    SECRETS: "API keys, passwords, private keys.",
    WORDS: "Your own list: the name of a project, of a customer...",
    SIZE: "Refuses a request that is too long.",
}
# What a new rule does before the user changes it.
_NEW = {"question": protection.MASK, "answer": protection.OFF}
_ACTIONS = {
    protection.OFF: "Do nothing", protection.WARN: "Note in Activity", protection.MASK: "Hide", protection.BLOCK: "Refuse",
}
_KINDS = {
    "EMAIL": "Email addresses", "PHONE": "Phone numbers", "IBAN": "IBAN", "CARD": "Bank cards",
    "SOCIAL_SECURITY": "French social security numbers",
}
_LISTS = ("exceptions", "formats", "words")


def _rows(rules: Rules) -> list[dict[str, Any]]:
    """What the page shows of each ready-made rule."""
    rows = []
    for name in filter(rules.get, RULES):
        rule = rules[name]
        actions = [(value, label) for value, label in _ACTIONS.items() if name != SIZE or value != protection.MASK]
        rows.append({
            "name": name, "title": TITLES[name], "about": _ABOUT[name], "rule": rule, "actions": actions,
            "lists": {field: "\n".join(getattr(rule, field)) for field in _LISTS if hasattr(rule, field)},
        })
    return rows


def _own_rows(rules: Rules, given: dict[str, Any] | None) -> list[dict[str, Any]]:
    """What the page shows of each rule of the user. ``given``: a form that was refused."""
    rows = []
    for name, rule in rules.items():
        if isinstance(rule, OwnRule):
            is_refused = given is not None and given["name"] == name
            rows.append({
                "name": name, "title": rule.title, "label": rule.label, "models": names_that_follow(name),
                "count": len(rule.words) + len(rule.formats), "fields": given if is_refused else _fields(rule),
            })
    return rows


def _fields(rule: OwnRule) -> dict[str, str]:
    return {
        "title": rule.title, "question": rule.question, "answer": rule.answer, "message": rule.message,
        "words": "\n".join(rule.words), "formats": "\n".join(rule.formats),
    }


def _model_rows(rules: Rules) -> list[dict[str, Any]]:
    """Each name of the models that chat, with its rules."""
    rows = []
    for instance in InferenceInstance.named().filter(launch_mode__in=CHAT_MODES).order_by("model_name", "port"):
        config = instance.server_config or {}
        names = [("", instance_gateway_alias(instance), config.get("protection") or ())]
        names += [(special.name, special.name, special.protection) for special in specialized_models(config)]
        rows += [{"id": instance.pk, "special": special, "name": name, "chosen": chosen} for special, name, chosen in names]
    # A rule can be gone, if the file of the rules was removed: its models refuse everything until it is turned off.
    gone = {rule for row in rows for rule in row["chosen"]} - set(rules)
    known = [*dict.fromkeys([*RULES, *rules, *sorted(gone)])]
    for row in rows:
        row["switches"] = [
            {"rule": rule, "title": title_of(rule, rules), "is_on": rule in row["chosen"]} for rule in known
        ]
    return rows


def _new(request: HttpRequest) -> dict[str, Any]:
    """The form of a new rule: empty, or filled with an example."""
    example = EXAMPLES.get(request.GET.get("example", ""))
    return {**_fields(example.rule), "change": example.change, "is_example": True} if example else _NEW


def _page(request: HttpRequest, *, status: int = 200, given: dict[str, Any] | None = None, **more: Any) -> HttpResponse:
    try:
        rules, problem = protection.protection_rules(), ""
    except ProtectionError as error:
        rules, problem = {}, str(error)
    own, models = _own_rows(rules, given), _model_rows(rules)
    return render(request, "orchestrator/protection.html", {
        "rules": _rows(rules), "own": own, "problem": problem, "models": models,
        "new": given if given and not given["name"] else _new(request), "given": given, "actions": _ACTIONS.items(),
        "can_add": len(own) < protection.MOST_OWN_RULES, "most_rules": protection.MOST_OWN_RULES,
        "longest_title": protection.LONGEST_TITLE, "examples": EXAMPLES.items(),
        "kinds": _KINDS.items(), "most_characters": LONGEST_TRIAL, "longest_limit": protection.LONGEST_REQUEST, **more,
    }, status=status)


@staff_only
@require_GET
def protection_view(request: HttpRequest) -> HttpResponse:
    return _page(request)


def _given(name: str, post: QueryDict) -> dict[str, Any]:
    """The settings of a rule from its form."""
    texts = ("title", "question", "answer", "message", "limit")
    given: dict[str, Any] = {field: post[field] for field in texts if field in post}
    given |= {field: post[field].splitlines() for field in _LISTS if field in post}
    if name == PERSONAL:
        given["kinds"] = [kind for kind in PERSONAL_KINDS if kind in post.getlist("kinds")]
    return given


@staff_only
@require_POST
def save_rule_view(request: HttpRequest, name: str) -> HttpResponse:
    if is_own(name):
        return _save_own(request, name)
    if name not in RULES:
        raise Http404
    title = TITLES[name]
    try:
        protection.save_rule(name, _given(name, request.POST))
    except (ValueError, ProtectionError) as error:
        messages.error(request, f"{title}: nothing was saved. {error}")
    else:
        messages.success(request, f"{title}: saved. The next request uses it.")
    return redirect(reverse("protection") + f"#rule-{name}")


@staff_only
@require_POST
def add_rule_view(request: HttpRequest) -> HttpResponse:
    return _save_own(request, "")


def _save_own(request: HttpRequest, name: str) -> HttpResponse:
    """Add or change a rule of the user. A form that is refused stays as it was written."""
    given = _given(name, request.POST)
    try:
        if name:
            protection.save_rule(name, given)
        else:
            name = protection.add_rule(given)
            messages.info(request, "Turn it on for each model that needs it: it is off everywhere.")
    except (ValueError, ProtectionError) as error:
        # The form can be gone, with the rule.
        messages.error(request, f"Nothing was saved. {error}")
        written = {field: request.POST.get(field, "") for field in ("title", "question", "answer", "words", "formats", "message")}
        return _page(request, status=400, given={**written, "name": name, "error": str(error)})
    messages.success(request, f"{protection.own_title(name)}: saved. The next request uses it.")
    return redirect(reverse("protection") + f"#rule-{name}")


@staff_only
@require_POST
def delete_rule_view(request: HttpRequest, name: str) -> HttpResponse:
    if not is_own(name):
        raise Http404
    title, before = protection.own_title(name), names_that_follow(name)
    try:
        delete_rule(name)
    except (ValueError, InstanceSlotBusy, ProtectionError) as error:
        after = names_that_follow(name)
        left = [model for model in before if model not in after]
        done = f" It is already off for: {', '.join(left)}." if left else ""
        messages.error(request, f"{title}: not deleted. {error}{done}")
    else:
        used = f" It was used by: {', '.join(before)}." if before else " No model used it."
        messages.success(request, f"{title}: deleted.{used}")
    return redirect("protection")


@staff_only
@require_POST
def switch_rule_view(request: HttpRequest, instance_id: int) -> HttpResponse:
    """Turn a rule on or off for one name of a model. It applies to the next request."""
    instance = get_object_or_404(InferenceInstance.named(), id=instance_id)
    try:
        change_protection(
            instance, request.POST.get("special", ""), request.POST.get("rule", ""), is_on=request.POST.get("is_on") == "true",
        )
    except (ValueError, InstanceSlotBusy, ProtectionError) as error:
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
        rules = protection.protection_rules()
        found = try_rules(rules, text)
    except ProtectionError as error:
        return _page(request, status=400, trial={"text": text, "error": str(error)})
    return _page(request, trial={"text": text, "is_done": True, "found": found, "pieces": _pieces(text, found, rules)})


def _pieces(text: str, found: list[tuple[tuple[str, ...], Found]], rules: Rules) -> list[dict[str, str]]:
    """The text in order, each value with the rules that found it."""
    pieces, place = [], 0
    for names, item in found:
        pieces.append({"text": text[place:item.start]})
        pieces.append({"text": text[item.start:item.end], "rule": ", ".join(title_of(name, rules) for name in names)})
        place = item.end
    return [piece for piece in [*pieces, {"text": text[place:]}] if piece["text"]]
