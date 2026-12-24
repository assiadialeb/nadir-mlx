"""The page that replaces the model behind a name (MLX-223). Only the user can do it: MCP has no tool for it."""

from __future__ import annotations

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_http_methods

from . import model_replacement, replacement_choice
from .instance_locks import InstanceSlotBusy
from .models import InferenceInstance
from .replacement_choice import Choice


@login_required
@require_http_methods(["GET", "POST"])
def replace_view(request: HttpRequest, instance_id: int) -> HttpResponse:
    instance = get_object_or_404(InferenceInstance, id=instance_id)
    choice, sent = None, request.POST if request.method == "POST" else request.GET
    try:
        choice = _choice(instance, sent)
        if choice and request.method == "POST":
            model_replacement.start_replacement(instance, choice)
            return redirect("replace_model", instance_id)
    except (ValueError, InstanceSlotBusy) as error:
        messages.error(request, str(error))
    return render(request, "orchestrator/replace_model.html", {**_page(instance, choice), "is_back": "back" in sent})


def _choice(instance: InferenceInstance, sent) -> Choice | None:
    if sent.get("back"):
        done = model_replacement.last_done(instance)
        if done is None:
            raise ValueError("This model did not replace another one.")
        return replacement_choice.go_back(instance, done)
    model = sent.get("model", "")
    return replacement_choice.choose(instance, model) if model else None


def _page(instance: InferenceInstance, choice: Choice | None) -> dict[str, object]:
    last, done = model_replacement.last_replacement(instance), model_replacement.last_done(instance)
    page = {
        "instance": instance, "names": model_replacement.names_of(instance), "last": last,
        "possible": replacement_choice.possible_models(instance), "choice": choice,
        "history": instance.replacements.filter(state="DONE")[:20],
        "former": done.former_model if done and done.new_model == instance.model_name else "",
    }
    if choice:
        page |= {
            "differences": replacement_choice.differences(instance, choice),
            "warnings": replacement_choice.warnings(instance, choice),
            "keeps_answering": model_replacement.keeps_answering(instance, choice),
        }
    return page
