"""Models folder state for every page."""

from __future__ import annotations

from django import template

from orchestrator.models_folder import current_folder, folder_problem

register = template.Library()
register.simple_tag(folder_problem, name="models_folder_problem")


@register.simple_tag
def models_folder() -> str:
    return str(current_folder())
