"""The monitoring tools of the user: Langfuse, LangSmith, Phoenix, Opik, or any other that reads OpenTelemetry (MLX-201).

``data/monitoring.json`` holds the choices of the user, and the Keychain holds the keys. Nothing is sent while
``is_on`` is false, or when this file cannot be read. Each tool has a number, from 1 to ``MOST_TOOLS`` (MLX-218).
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Generic, TypeVar
from urllib.parse import urlsplit

from django.conf import settings

from mlx_orchestrator.user_settings import write_settings_file
from orchestrator import secret_store
from orchestrator.instance_locks import runtime_state_dir
from orchestrator.security_utils import is_loopback_bind_host

logger = logging.getLogger(__name__)

Content = TypeVar("Content")

# The keys of the tool, in the order of its fields, with ":" between them.
KEYS_NAME = "NADIR_MONITORING_KEYS"
FIRST, MOST_TOOLS = "1", 5
# What a tool receives on who uses the models: nothing, the groups with the number of each person, or the names too.
NOBODY, NUMBERS, NAMES = "", "numbers", "names"
_LONGEST, _LONGEST_NAME = 500, 60
_TRACES = "/v1/traces"
_HEADER = re.compile(r"[A-Za-z0-9-]{1,100}")

Headers = dict[str, str]


@dataclass(frozen=True)
class Entry:
    """A field of the page."""

    name: str
    label: str
    help: str = ""
    is_required: bool = False
    default: str = ""


@dataclass(frozen=True)
class Tool:
    """What changes from one tool to another."""

    slug: str
    label: str
    address: str
    help: str
    headers: Callable[[Mapping[str, str], list[str]], Headers]
    # Between the address and the messages.
    path: str = _TRACES
    keys: tuple[Entry, ...] = ()
    options: tuple[Entry, ...] = ()
    is_tried: bool = False


def _langfuse(_options: Mapping[str, str], keys: list[str]) -> Headers:
    # Version 4 of Langfuse shows the requests at once with this header, and after some minutes without it.
    return {**_basic(keys), "x-langfuse-ingestion-version": "4"}


def _basic(keys: list[str]) -> Headers:
    return {"Authorization": "Basic " + base64.b64encode(":".join(keys).encode()).decode()}


def _langsmith(options: Mapping[str, str], keys: list[str]) -> Headers:
    return _filled({"x-api-key": keys[0], "Langsmith-Project": options.get("project", "")})


def _phoenix(_options: Mapping[str, str], keys: list[str]) -> Headers:
    return _filled({"Authorization": f"Bearer {keys[0]}" if keys[0] else ""})


def _opik(options: Mapping[str, str], keys: list[str]) -> Headers:
    return _filled({
        "Authorization": keys[0], "Comet-Workspace": options.get("workspace", ""), "projectName": options.get("project", ""),
    })


def _grafana(options: Mapping[str, str], keys: list[str]) -> Headers:
    """Grafana Cloud wants the number of the instance with the key. A server of the company can want the key alone."""
    if options.get("instance") and keys[0]:
        return _basic([options["instance"], keys[0]])
    return _filled({"Authorization": f"Bearer {keys[0]}" if keys[0] else ""})


def _other(options: Mapping[str, str], keys: list[str]) -> Headers:
    return _filled({options.get("header") or "Authorization": keys[0]})


def _filled(headers: Headers) -> Headers:
    return {name: value for name, value in headers.items() if value}


_PROJECT = Entry("project", "Project", "Optional. Where the tool puts the requests.", default="nadir")
_OPTIONAL_KEY = Entry("api_key", "API key", "Leave it empty if your tool does not ask for one.")

TOOLS = {tool.slug: tool for tool in (
    Tool(
        "langfuse", "Langfuse", "http://localhost:3000",
        "The address that you open in your browser. In the cloud: https://cloud.langfuse.com, or the one of your region.",
        _langfuse, "/api/public/otel/v1/traces",
        keys=(Entry("public_key", "Public key", "It starts with pk-lf-.", True), Entry("secret_key", "Secret key", "It starts with sk-lf-.", True)),
        is_tried=True,
    ),
    Tool(
        "langsmith", "LangSmith", "https://api.smith.langchain.com/otel",
        "In Europe: https://eu.api.smith.langchain.com/otel. On your own server: its address, then /api/v1/otel.",
        _langsmith, keys=(Entry("api_key", "API key", is_required=True),), options=(_PROJECT,),
    ),
    Tool(
        "phoenix", "Phoenix", "http://localhost:6006", "The address that you open in your browser.",
        _phoenix, keys=(_OPTIONAL_KEY,), options=(_PROJECT,), is_tried=True,
    ),
    Tool(
        "opik", "Opik", "http://localhost:5173/api", "In the cloud: https://www.comet.com/opik/api",
        _opik, "/v1/private/otel/v1/traces", keys=(_OPTIONAL_KEY,),
        options=(Entry("workspace", "Workspace", "Only in the cloud."), _PROJECT),
    ),
    Tool(
        "grafana", "Grafana", "http://localhost:4318",
        "The address where Tempo or Alloy receives OTLP over HTTP, not the one of the Grafana pages. "
        "In Grafana Cloud: https://otlp-gateway-, your zone, then .grafana.net/otlp.",
        _grafana, keys=(_OPTIONAL_KEY,),
        options=(Entry("instance", "Number of the instance", "Only for Grafana Cloud, not tried yet: it is with the address, under OpenTelemetry."),),
        is_tried=True,
    ),
    Tool(
        "other", "Other (OpenTelemetry)", "http://localhost:4318",
        "The address for OTLP over HTTP, without /v1/traces.",
        _other, keys=(Entry("api_key", "Value of the header", "The whole value, for example: Bearer, a space, then your key."),),
        options=(Entry("header", "Header for the key", "Its name is in the documentation of the tool.", default="Authorization"),),
    ),
)}


@dataclass(frozen=True)
class Connection:
    """A tool of the user."""

    tool: str
    address: str
    options: Mapping[str, str] = field(default_factory=dict)
    is_on: bool = False
    id: str = FIRST
    name: str = ""
    who: str = NOBODY

    @property
    def label(self) -> str:
        return self.name or self.kind.label

    @property
    def keys_name(self) -> str:
        return keys_name(self.id)

    @property
    def kind(self) -> Tool:
        return TOOLS[self.tool]

    @property
    def url(self) -> str:
        """Where the messages go. The user can also give the whole address, as the tools write it."""
        base = self.address.removesuffix(_TRACES).removesuffix(self.kind.path.removesuffix(_TRACES))
        return base + self.kind.path

    @property
    def is_exposed(self) -> bool:
        """The measures and the keys can be read on their way."""
        parts = urlsplit(self.address)
        return parts.scheme == "http" and not is_loopback_bind_host(parts.hostname or "")

    @property
    def resource(self) -> dict[str, str]:
        """Who sends. Phoenix reads the project here."""
        project = self.options.get("project", "")
        return {"service.name": "nadir", **({"openinference.project.name": project} if project else {})}

    def headers(self, secret: str) -> Headers:
        count = len(self.kind.keys)
        keys = secret.split(":", count - 1)
        return self.kind.headers(self.options, [*keys, *[""] * (count - len(keys))])


def keys_name(tool_id: str) -> str:
    """The first tool keeps the name that it had when it was the only one."""
    return KEYS_NAME if tool_id == FIRST else f"{KEYS_NAME}_{tool_id}"


# --- What the user writes ---


def checked_connection(given: Mapping[str, Any], tool_id: str = FIRST) -> Connection:
    """
    Raises:
        ValueError: with a message for the user.
    """
    tool = TOOLS.get(str(given.get("tool") or ""))
    if tool is None:
        raise ValueError("Choose a tool in the list.")
    options = {entry.name: _text(entry, given) for entry in tool.options}
    header = options.get("header")
    if header and not _HEADER.fullmatch(header):
        raise ValueError("The name of the header can have letters, digits and hyphens.")
    name = str(given.get("name") or "").strip()
    if len(name) > _LONGEST_NAME or not name.isprintable():
        raise ValueError(f"Name: {_LONGEST_NAME} letters and signs at most.")
    return Connection(tool.slug, _address(str(given.get("address") or "")), options, id=tool_id, name=name)


def _address(value: str) -> str:
    address = value.strip().rstrip("/")
    try:
        parts = urlsplit(address)
        is_right = parts.scheme in ("http", "https") and parts.hostname and parts.port != 0 and address.isascii()
    except ValueError:
        is_right = False
    if not is_right or re.search(r"\s", address):
        raise ValueError("Give an address that starts with http:// or https://.")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("The address must not hold a key: use the fields below.")
    return address


def checked_keys(tool: Tool, given: Mapping[str, Any]) -> str:
    """The keys to store. Empty when the user gave none.

    Raises:
        ValueError: with a message for the user.
    """
    values = [_text(entry, given) for entry in tool.keys]
    if not any(values):
        return ""
    missing = next((entry.label for entry, value in zip(tool.keys, values, strict=True) if entry.is_required and not value), "")
    if missing:
        raise ValueError(f"{missing}: this key is missing.")
    if any(":" in value for value in values[:-1]):
        raise ValueError(f"{tool.keys[0].label}: a key does not hold ':'.")
    return ":".join(values)


def _text(entry: Entry, given: Mapping[str, Any]) -> str:
    value = str(given.get(entry.name) or "").strip()
    if len(value) > _LONGEST or not value.isascii() or not value.isprintable():
        raise ValueError(f"{entry.label}: use plain letters, digits and signs, {_LONGEST} at most.")
    return value


# --- The file ---


def _file() -> Path:
    return Path(settings.NADIR_HOME) / "data" / "monitoring.json"


class KeptFile(Generic[Content]):
    """A file of settings, read again only when it changed: each request needs it."""

    def __init__(self, file: Callable[[], Path], read: Callable[[Path], Content]) -> None:
        self._file, self._read = file, read
        self._stamp: tuple[str, int, int] | None = None
        self._content: Content | None = None

    def value(self) -> Content | None:
        """None when there is no file, or when it cannot be read."""
        path = self._file()
        try:
            state = path.stat()
        except FileNotFoundError:
            return None
        stamp = (str(path), state.st_mtime_ns, state.st_ino)
        if self._stamp != stamp:
            try:
                self._content = self._read(path)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                logger.error("%s cannot be read (%s): it is ignored.", path.name, type(error).__name__)
                self._content = None
            self._stamp = stamp
        return self._content


def _read(path: Path) -> tuple[Connection, ...]:
    stored = json.loads(path.read_text(encoding="utf-8"))
    # Before MLX-218, the file held one tool, without a list.
    tools = stored["tools"] if "tools" in stored else [{"id": FIRST, **stored}]
    return tuple(
        replace(checked_connection({**tool, **tool["options"]}, str(int(tool["id"]))), is_on=tool["is_on"] is True, who=_known(tool.get("who")))
        for tool in tools
    )


def _known(who: Any) -> str:
    """Nobody for a file of a former version, or for a word that this version does not know."""
    return who if who in (NUMBERS, NAMES) else NOBODY


_kept: KeptFile[tuple[Connection, ...]] = KeptFile(_file, _read)
_writing = threading.Lock()


def saved_connections() -> tuple[Connection, ...]:
    """The tools of the user, on or off. Empty when there is none, or when they cannot be read."""
    return _kept.value() or ()


def saved_connection(tool_id: str = FIRST) -> Connection | None:
    return next((connection for connection in saved_connections() if connection.id == tool_id), None)


def active_connections() -> tuple[Connection, ...]:
    """The tools that receive the measures now."""
    return tuple(connection for connection in saved_connections() if connection.is_on)


def active_connection(tool_id: str = FIRST) -> Connection | None:
    return next((connection for connection in active_connections() if connection.id == tool_id), None)


def new_id() -> str:
    """The number of the next tool.

    Raises:
        ValueError: there are already ``MOST_TOOLS``.
    """
    used = {connection.id for connection in saved_connections()}
    for number in map(str, range(1, MOST_TOOLS + 1)):
        if number not in used:
            return number
    raise ValueError(f"Nadir sends to {MOST_TOOLS} tools at most. Remove one first.")


def _write(tool_id: str, connection: Connection | None) -> None:
    """Put this tool in the place of the one with its number, or remove it. The others do not change."""
    with _writing:
        others = [other for other in saved_connections() if other.id != tool_id]
        tools = sorted([*others, *([connection] if connection else [])], key=lambda tool: int(tool.id))
        if tools:
            write_settings_file({"tools": [asdict(tool) for tool in tools]}, _file())
        else:
            _file().unlink(missing_ok=True)


def needs_keys(connection: Connection) -> bool:
    """Whether the user must give the keys again: those of an address never go to another one."""
    before = saved_connection(connection.id)
    if secret_store.environment_value(connection.keys_name):
        return False
    return before is None or not has_keys(connection.id) or (before.tool, before.url) != (connection.tool, connection.url)


def has_keys(tool_id: str = FIRST) -> bool:
    return secret_store.is_configured(keys_name(tool_id))


def usable_keys(connection: Connection, given: Mapping[str, Any]) -> str:
    """The keys of the form, or those already stored for this address.

    Raises:
        ValueError: with a message for the user.
    """
    keys = checked_keys(connection.kind, given)
    if keys or not needs_keys(connection):
        return keys or secret_store.secret_value(connection.keys_name)
    if any(entry.is_required for entry in connection.kind.keys):
        raise ValueError("Give the keys: those of another tool or another address are never sent there.")
    return ""


def save_connection(given: Mapping[str, Any], tool_id: str = FIRST) -> Connection:
    """Keep a tool of the user. It is off when it is new or has another address: the user turns it on.

    Raises:
        ValueError: with a message for the user.
        SecretStoreError: the Keychain refused the keys.
    """
    connection = checked_connection(given, tool_id)
    before = saved_connection(tool_id)
    new_keys = checked_keys(connection.kind, given)
    usable_keys(connection, given)
    is_same = before is not None and (before.tool, before.url) == (connection.tool, connection.url)
    if new_keys and secret_store.environment_value(connection.keys_name):
        raise ValueError(f"The keys are set by {connection.keys_name}, outside this page. Change them there.")
    if not is_same:
        # Off before the keys change: they never go to the wrong address, even for an instant.
        _write(tool_id, connection)
        secret_store.remove_secret(connection.keys_name)
        write_status(Status(), tool_id)
    if new_keys:
        secret_store.store_secret(connection.keys_name, new_keys)
    if is_same:
        connection = replace(connection, is_on=before.is_on, who=before.who)
    _write(tool_id, connection)
    return connection


def turn(is_on: bool, tool_id: str = FIRST) -> None:
    """
    Raises:
        ValueError: with a message for the user.
    """
    connection = saved_connection(tool_id)
    if connection is None:
        raise ValueError("Choose your tool and save it first.")
    _write(tool_id, replace(connection, is_on=is_on))


def choose_who(who: str, url: str, tool_id: str = FIRST) -> Connection:
    """Send who uses the models to this tool, or stop. The user agrees for the address that the page showed.

    Raises:
        ValueError: with a message for the user.
    """
    connection = saved_connection(tool_id)
    if connection is None or who != _known(who) or (who and url != connection.url):
        raise ValueError("The tool or its address changed. Read the page again, then choose.")
    connection = replace(connection, who=who)
    _write(tool_id, connection)
    return connection


def forget_connection(tool_id: str = FIRST) -> None:
    """Remove a tool and its keys."""
    _write(tool_id, None)
    secret_store.remove_secret(keys_name(tool_id))


# --- What the gateway says of the sending, for the page ---


@dataclass(frozen=True)
class Status:
    sent: int = 0
    waiting: int = 0
    lost: int = 0
    # When the tool last took something, in seconds since 1970.
    last: float = 0
    problem: str = ""


def _status_file(tool_id: str) -> Path:
    return Path(runtime_state_dir()) / f"monitoring-status-{tool_id}.json"


def write_status(status: Status, tool_id: str = FIRST) -> None:
    write_settings_file(asdict(status), _status_file(tool_id))


def read_status(tool_id: str = FIRST) -> Status:
    try:
        return Status(**json.loads(_status_file(tool_id).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return Status()


def forget_statuses() -> None:
    """At the start of the gateway: what waited for the tools was in memory."""
    for number in range(1, MOST_TOOLS + 1):
        _status_file(str(number)).unlink(missing_ok=True)
