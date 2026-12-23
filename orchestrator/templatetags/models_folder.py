"""Models folder state and gateway address for every page."""

from __future__ import annotations

from django import template
from django.conf import settings

from orchestrator.app_settings import network_addresses
from orchestrator.models_folder import current_folder, folder_problem
from orchestrator.security_utils import is_loopback_bind_host

register = template.Library()
register.simple_tag(folder_problem, name="models_folder_problem")


@register.simple_tag
def models_folder() -> str:
    return str(current_folder())


@register.simple_tag
def gateway_address() -> str:
    """What to enter in an application to use the models."""
    host = settings.NADIR_GATEWAY_HOST
    if not is_loopback_bind_host(host):
        host = network_addresses().split(", ")[0] or "127.0.0.1"
    return f"http://{host}:{settings.NADIR_GATEWAY_PORT}/v1"
