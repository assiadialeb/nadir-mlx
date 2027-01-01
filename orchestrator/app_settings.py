"""Settings the user can change in the interface: definitions, checks and storage."""

from __future__ import annotations

import os
import re
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from django.conf import settings

from mlx_orchestrator.user_settings import (
    APPLIED_ENV,
    SETTINGS_LOCK,
    read_settings_file,
    write_settings_file,
)
from orchestrator import secret_store
from orchestrator.security_utils import is_loopback_bind_host

LOCAL_HOST = "127.0.0.1"
NETWORK_HOST = "0.0.0.0"  # offered as a choice, and only with an API key
_TRUE = {"1", "true", "yes", "on"}
_HOST_NAME = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.\-]*[A-Za-z0-9])?$")


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    help: str
    kind: str  # number, switch, text or choice
    default: str
    section: str = "access"
    minimum: str = ""
    maximum: str = ""
    step: str = "1"
    unit: str = ""
    # Stored value = shown value x factor (seconds stored, minutes shown).
    factor: int = 1
    choices: tuple[tuple[str, str], ...] = ()

    @property
    def is_port(self) -> bool:
        return self.key.endswith("_PORT")


FIELDS = (
    Field(
        "NADIR_GATEWAY_HOST", "Who can use your models",
        "Other devices need the key below.",
        "choice", LOCAL_HOST,
        choices=((LOCAL_HOST, "This Mac only"), (NETWORK_HOST, "Devices on my network")),
    ),
    Field(
        "NADIR_GATEWAY_ALLOWED_HOSTS", "Addresses of this Mac",
        "The names or IP addresses other devices use, separated by commas.",
        "text", "",
    ),
    Field(
        "NADIR_MEMORY_RESERVE_GB", "Memory to keep free",
        "For your other apps. Idle models go to sleep rather than use it.",
        "number", "4", section="memory", minimum="0", maximum="512", step="0.5", unit="GB",
    ),
    Field(
        "NADIR_IDLE_OFFLOAD_ENABLED", "Put idle models to sleep",
        "For the models set to Sleep. They wake up at the next request.",
        "switch", "true", section="memory",
    ),
    Field(
        "NADIR_FIRST_CHECK_ENABLED", "Check what a new model can do",
        "After its first start, Nadir asks it a few short questions: tools, JSON, reasoning, images.",
        "switch", "true", section="memory",
    ),
    Field(
        "NADIR_GATEWAY_MAX_CONCURRENT_GLOBAL", "Requests at the same time",
        "For all the models together. The others wait for their turn.",
        "number", "8", section="advanced", minimum="1", maximum="128",
    ),
    Field(
        "IMAGE_OUTPUT_TTL_SECONDS", "Keep generated images",
        "Links to generated images stop working after this time.",
        "number", "3600", section="advanced", minimum="1", maximum="43200", unit="minutes", factor=60,
    ),
    Field(
        "NADIR_USAGE_DETAIL_MONTHS", "Keep the detail of the usage",
        "After this time, only the totals of each day stay in the Usage page.",
        "number", "13", section="advanced", minimum="1", maximum="120", unit="months",
    ),
    Field(
        "HF_XET_HIGH_PERFORMANCE", "Fastest downloads",
        "Uses all the network and more of the Mac while a model downloads.",
        "switch", "false", section="advanced",
    ),
    Field(
        "DJANGO_HTTP_PORT", "Port of this window", "The address of the dashboard.",
        "number", "8000", section="advanced", minimum="1024", maximum="65535",
    ),
    Field(
        "NADIR_GATEWAY_PORT", "Port for your apps", "The address your apps connect to.",
        "number", "11380", section="advanced", minimum="1024", maximum="65535",
    ),
    Field(
        "NADIR_SERVE_WITH_MCP", "Let an assistant manage your models",
        "MCP server: it can list, start, stop and measure them.",
        "switch", "false", section="advanced",
    ),
    Field(
        "NADIR_MCP_CAN_CHANGE_OPTIONS", "Let it change their options",
        "To look for the best ones. It can undo its changes.",
        "switch", "false", section="advanced",
    ),
    Field(
        "NADIR_MCP_PORT", "MCP port", "Used when the MCP server is on.",
        "number", "11381", section="advanced", minimum="1024", maximum="65535",
    ),
)


def locked_by(key: str) -> str:
    """Where a value that the page cannot change comes from; empty when it can."""
    if key in os.environ.get(APPLIED_ENV, "").split(","):
        return ""
    value = os.environ.get(key, "").strip()
    if not value:
        return ""
    return "the .env file" if _dotenv_value(key) == value else "an environment variable"


def _dotenv_value(key: str) -> str:
    try:
        from dotenv import dotenv_values
    except ImportError:
        return ""
    return (dotenv_values(Path(settings.NADIR_HOME) / ".env").get(key) or "").strip()


def _saved_value(field: Field, saved: Mapping[str, str]) -> str:
    if locked_by(field.key):
        return os.environ[field.key].strip()
    return saved.get(field.key) or field.default


def _running_value(field: Field) -> str:
    return os.environ.get(field.key, "").strip() or field.default


def _same(field: Field, left: str, right: str) -> bool:
    if field.kind == "switch":
        return (left.lower() in _TRUE) == (right.lower() in _TRUE)
    if field.kind == "number":
        try:
            return Decimal(left) == Decimal(right)
        except InvalidOperation:
            return left == right
    return left == right


def _shown(field: Field, stored: str) -> str:
    if field.kind != "number":
        return stored
    try:
        return format((Decimal(stored) / field.factor).normalize(), "f")
    except InvalidOperation:
        return stored


def network_addresses() -> str:
    """This Mac's name and address on the local network, as a suggestion."""
    names = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            # No packet is sent: this only asks which address would be used.
            probe.connect(("192.0.2.1", 9))
            names.append(probe.getsockname()[0])
    except OSError:
        pass
    host = socket.gethostname()
    if host.endswith(".local"):
        names.append(host)
    return ", ".join(names)


def form_fields(section: str, submitted: Mapping[str, str] | None = None, errors: Mapping[str, str] | None = None):
    """Fields of a section with the value to show, for the template."""
    saved = read_settings_file()["values"]
    rows = []
    for field in FIELDS:
        if field.section != section:
            continue
        lock = locked_by(field.key)
        value = _shown(field, _saved_value(field, saved))
        if submitted is not None and not lock:
            value = submitted.get(field.key, "")
        choices = field.choices
        if field.kind == "choice" and value not in dict(choices):
            choices = (*choices, (value, value))
        rows.append({
            "field": field, "value": value, "choices": choices, "locked_by": lock,
            "checked": value.lower() in _TRUE, "error": (errors or {}).get(field.key, ""),
            "placeholder": network_addresses() if field.kind == "text" else "",
        })
    return rows


def restart_needed() -> bool:
    """True when a saved value differs from the one this process started with."""
    from orchestrator.models_folder import restart_pending

    saved = read_settings_file()["values"]
    return restart_pending() or any(not _same(f, _saved_value(f, saved), _running_value(f)) for f in FIELDS)


def gateway_is_open_to_network() -> bool:
    """True when the gateway is open now, or will be after a restart."""
    field = FIELDS[0]
    saved = _saved_value(field, read_settings_file()["values"])
    return not all(is_loopback_bind_host(host) for host in (saved, _running_value(field)))


def _clean_number(field: Field, raw: str) -> str:
    try:
        number = Decimal(raw.replace(",", "."))
        in_range = Decimal(field.minimum) <= number <= Decimal(field.maximum)
    except InvalidOperation as exc:
        raise ValueError("Enter a number.") from exc
    if not in_range:
        raise ValueError(f"Enter a number between {field.minimum} and {field.maximum}.")
    if number % Decimal(field.step):
        raise ValueError("Enter a whole number." if field.step == "1" else f"Use steps of {field.step}.")
    return format((number * field.factor).normalize(), "f")


def _clean_hosts(raw: str) -> str:
    hosts = [host.strip() for host in raw.split(",") if host.strip()]
    for host in hosts:
        if not _HOST_NAME.match(host):
            raise ValueError(f"“{host}” is not a name or an IPv4 address. Leave out http:// and the port.")
    return ",".join(dict.fromkeys(hosts))


def _clean(field: Field, raw: str) -> str:
    if field.kind == "switch":
        return "true" if raw.lower() in _TRUE else "false"
    if field.kind == "choice":
        if raw not in dict(field.choices):
            raise ValueError("Choose one of the options.")
        return raw
    if field.kind == "text":
        return _clean_hosts(raw)
    return _clean_number(field, raw)


def _port_errors(values: Mapping[str, str]) -> dict[str, str]:
    from orchestrator.serve_supervisor import port_in_use

    errors: dict[str, str] = {}
    used: dict[str, str] = {}
    running = {_running_value(field) for field in FIELDS if field.is_port}
    for field in FIELDS:
        port = values.get(field.key, "")
        if not field.is_port or not port.isdigit():
            continue
        if settings.INSTANCE_PORT_RANGE_START <= int(port) <= settings.INSTANCE_PORT_RANGE_END:
            errors[field.key] = (
                f"Ports {settings.INSTANCE_PORT_RANGE_START} to "
                f"{settings.INSTANCE_PORT_RANGE_END} are kept for the models."
            )
        elif port in used:
            errors[field.key] = f"Already used by “{used[port]}”."
        elif port not in running and port_in_use(LOCAL_HOST, int(port)):
            errors[field.key] = "Another program already uses this port."
        used.setdefault(port, field.label)
    return errors


def _clean_all(submitted: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Return the values to save and the errors, by field."""
    errors: dict[str, str] = {}
    values: dict[str, str] = {}
    for field in FIELDS:
        if locked_by(field.key):
            values[field.key] = os.environ[field.key].strip()
            continue
        try:
            values[field.key] = _clean(field, submitted.get(field.key, "").strip())
        except ValueError as exc:
            errors[field.key] = str(exc)
    errors = {**_network_errors(values), **_port_errors(values), **errors}
    return values, {key: text for key, text in errors.items() if not locked_by(key)}


def _network_errors(values: Mapping[str, str]) -> dict[str, str]:
    errors: dict[str, str] = {}
    if values.get("NADIR_GATEWAY_HOST") != NETWORK_HOST:
        return errors
    if not secret_store.is_configured(secret_store.GATEWAY_KEY_NAME):
        errors["NADIR_GATEWAY_HOST"] = "Create the key for your apps first."
    if not values.get("NADIR_GATEWAY_ALLOWED_HOSTS"):
        errors["NADIR_GATEWAY_ALLOWED_HOSTS"] = "Enter at least one address of this Mac."
    return errors


def save_settings(submitted: Mapping[str, str]) -> dict[str, str]:
    """Check and save the form. Return the errors by field; nothing is saved if any."""
    values, errors = _clean_all(submitted)
    if errors:
        return errors
    with SETTINGS_LOCK:
        data = read_settings_file()
        for field in FIELDS:
            if locked_by(field.key):
                continue
            # Defaults are not stored, so that a better default reaches everyone later.
            if _same(field, values[field.key], field.default):
                data["values"].pop(field.key, None)
            else:
                data["values"][field.key] = values[field.key]
        write_settings_file(data)
    return {}


def saved_dashboard_port(saved: Mapping[str, str]) -> int:
    """Port of the interface after the next restart."""
    field = next(field for field in FIELDS if field.key == "DJANGO_HTTP_PORT")
    return int(_saved_value(field, saved))
