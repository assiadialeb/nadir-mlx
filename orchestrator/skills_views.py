"""The Skills page: add, read, turn off and remove the skills."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils.text import slugify
from django.views.decorators.http import require_GET, require_POST

from .playground import chosen_model
from .settings_views import staff_only
from .skills import (
    LONGEST_DESCRIPTION,
    LONGEST_NAME,
    MOST_UPLOAD_BYTES,
    Skill,
    SkillError,
    all_skills,
    from_upload,
    get_skill,
    models_with,
    new_skill,
    remove_skill,
    save_skill,
    skills_size,
)


def _page(request: HttpRequest, form: dict[str, Any], *, status: int = 200) -> HttpResponse:
    return render(request, "orchestrator/skills.html", {
        "skills": [(skill, models_with(skill.name)) for skill in all_skills()],
        "shown": request.GET.get("show", ""),
        "form": form,
        "longest_name": LONGEST_NAME,
        "longest_description": LONGEST_DESCRIPTION,
    }, status=status)


def _back(name: str = "") -> HttpResponse:
    return redirect(reverse("skills") + (f"?show={name}#skill-{name}" if name else ""))


@staff_only
@require_GET
def skills_view(request: HttpRequest) -> HttpResponse:
    """The list. ``?edit=`` opens the form on a skill."""
    name = request.GET.get("edit", "")
    if not name:
        return _page(request, {})
    try:
        skill = get_skill(name)
    except SkillError as error:
        messages.error(request, str(error))
        return _back()
    return _page(request, {
        "is_open": True, "replaces": skill.name, "name": skill.name,
        "description": skill.description, "instructions": skill.instructions,
    })


@staff_only
@require_POST
def add_skill_view(request: HttpRequest) -> HttpResponse:
    """From a ``.zip`` file, or from the ``SKILL.md`` that the page found in a folder."""
    file = request.FILES.get("file")
    try:
        if file is None:
            raise SkillError("Choose the folder or the .zip file of a skill.")
        if file.size > MOST_UPLOAD_BYTES:
            raise SkillError(f"This file is too large: {MOST_UPLOAD_BYTES // 1024 // 1024} MB at most.")
        skill = from_upload(file.name, file.read(), _left_out(request.POST.get("left_out", "")))
        save_skill(skill)
    except SkillError as error:
        messages.error(request, str(error))
        return _back()
    messages.success(request, f"{skill.name} is added. Read it before you use it.")
    return _back(skill.name)


def _left_out(text: str) -> list[str]:
    """Names of the other files of a folder, only to be shown."""
    try:
        names = json.loads(text or "[]")
    except ValueError:
        return []
    return [name for name in names if isinstance(name, str)] if isinstance(names, list) else []


@staff_only
@require_POST
def save_skill_view(request: HttpRequest) -> HttpResponse:
    """A skill written, or changed, in the page."""
    form = {name: request.POST.get(name, "") for name in ("replaces", "name", "description", "instructions")}
    try:
        before = get_skill(form["replaces"]) if form["replaces"] else None
        skill = _written(form, before)
        save_skill(skill, replaces=form["replaces"])
    except SkillError as error:
        return _page(request, {**form, "is_open": True, "error": str(error)}, status=400)
    messages.success(request, f"{skill.name} is saved.")
    return _back(skill.name)


def _written(form: dict[str, str], before: Skill | None) -> Skill:
    meta = {**(before.others if before else {}), "name": slugify(form["name"]), "description": form["description"]}
    skill = new_skill(meta, form["instructions"].replace("\r\n", "\n"))
    if before and skill.name != before.name and (names := models_with(before.name)):
        raise SkillError(f"Keep the name {before.name}: {', '.join(names)} uses this skill.")
    return replace(skill, is_on=before.is_on, left_out=before.left_out) if before else skill


@staff_only
@require_POST
def switch_skill_view(request: HttpRequest, name: str) -> HttpResponse:
    try:
        skill = get_skill(name)
        save_skill(replace(skill, is_on=request.POST.get("is_on") == "true"), replaces=name)
    except SkillError as error:
        messages.error(request, str(error))
    return _back()


@staff_only
@require_POST
def remove_skill_view(request: HttpRequest, name: str) -> HttpResponse:
    try:
        remove_skill(name)
    except SkillError as error:
        messages.error(request, str(error))
    else:
        messages.success(request, f"{name} is removed.")
    return _back()


@login_required
@require_GET
def skills_size_view(request: HttpRequest) -> JsonResponse:
    """What the chosen skills take of what the chosen model can read."""
    model = request.GET.get("model", "")
    try:
        instance = chosen_model({"model": int(model) if model.isdecimal() else None})
        return JsonResponse(skills_size(request.GET.getlist("skill"), instance))
    except ValueError as error:
        return JsonResponse({"error": str(error)}, status=400)
