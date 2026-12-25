"""Models folder state, people, gateway address and documentation for every page."""

from __future__ import annotations

from django import template
from django.conf import settings

from orchestrator import backups
from orchestrator.app_settings import network_addresses
from orchestrator.macs import links
from orchestrator.models_folder import current_folder, folder_problem
from orchestrator.people import people_exist
from orchestrator.security_utils import is_loopback_bind_host

# Also in desktop/Sources/Nadir/Menus.swift: the Help menu works while Nadir is stopped.
DOCUMENTATION_URL = "https://assiadialeb.github.io/nadir-mlx/"

register = template.Library()
register.simple_tag(folder_problem, name="models_folder_problem")
# Somebody alone on a Mac does not see the People page in the sidebar: the way in is in Settings.
register.simple_tag(people_exist)
register.simple_tag(lambda: links.helpers().exists(), name="helpers_exist")
register.simple_tag(backups.problem, name="backups_problem")


@register.simple_tag
def models_folder() -> str:
    return str(current_folder())


@register.simple_tag
def documentation_url() -> str:
    return DOCUMENTATION_URL


@register.simple_tag
def gateway_address() -> str:
    """What to enter in an application to use the models."""
    host = settings.NADIR_GATEWAY_HOST
    if not is_loopback_bind_host(host):
        host = network_addresses().split(", ")[0] or "127.0.0.1"
    return f"http://{host}:{settings.NADIR_GATEWAY_PORT}/v1"
