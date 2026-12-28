"""MCP servers that the user adds: web addresses, and programs of the Mac (MLX-173).

``data/mcp-servers.json`` holds the servers and the tools they gave when the user added or
checked them. A server that does not answer slows nothing down, and cannot change its tools
unseen. A model only gets the tools that the administrator allows, none at first (MLX-252). The
keys are in the Keychain: the file only has their names.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shlex
import shutil
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import parse_qsl, urlsplit

from django.conf import settings
from mcp.types import Tool

from mlx_orchestrator.user_settings import write_settings_file
from orchestrator import mcp_link, mcp_sign_in, secret_store
from orchestrator.mcp_sign_in import Access

LONGEST_NAME = 24
# The small tools of Nadir itself: see ``basic_tools`` (MLX-273).
BASIC_TOOLS = "basic-tools"
_LONGEST_FIELD = 2000
# What the Keychain takes in one line.
_LONGEST_KEYS = 1500
_Result = TypeVar("_Result")
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_HEADER = re.compile(r"[A-Za-z0-9-]+")
_LOOKS_SECRET = re.compile(r"key|token|secret|password|auth", re.IGNORECASE)
_LOCK = threading.Lock()


class ServerError(ValueError):
    """A server that cannot be used, with the reason for the user."""


class AsksToSignIn(ServerError):
    """The server wants to know who asks, and the user gave no key."""


@dataclass(frozen=True)
class Server:
    """A server: it has an address, or a command."""

    name: str
    address: str = ""
    command: tuple[str, ...] = ()
    # Names of the headers or variables whose values are in the Keychain.
    keys: tuple[str, ...] = ()
    is_on: bool = True
    # Whether tools that say they only read run without asking.
    trusts_reads: bool = False
    tools: tuple[Tool, ...] = ()
    # Names of the tools that a model can use.
    allowed: tuple[str, ...] = ()
    # The user signs in on the page of the server, instead of giving a key (MLX-253).
    signs_in: bool = False
    is_signed_out: bool = False

    @property
    def usable(self) -> tuple[Tool, ...]:
        return tuple(tool for tool in self.tools if tool.name in self.allowed)

    @property
    def is_ready(self) -> bool:
        return self.is_on and not self.is_signed_out and bool(self.usable)

    @property
    def shown(self) -> str:
        """The address, or the command as a terminal would take it."""
        return self.address or shlex.join(self.command)

    @property
    def tokens(self) -> int:
        """About how much of each message the tools take: four characters for a token."""
        return sum(len(tool.model_dump_json(exclude_none=True)) for tool in self.usable) // 4

    @property
    def groups(self) -> list[tuple[str, list[Tool]]]:
        """The tools that only read, then the others."""
        reads = [tool for tool in self.tools if only_reads(tool)]
        changes = [tool for tool in self.tools if not only_reads(tool)]
        return [(name, tools) for name, tools in (("Only read", reads), ("Can change something", changes)) if tools]


def only_reads(tool: Tool) -> bool:
    """What the server says of its tool. A server can lie, or say nothing."""
    return tool.annotations is not None and tool.annotations.readOnlyHint is True


# --- What the user writes ---


def web_server(name: str, address: str) -> Server:
    """
    Raises:
        ServerError: with the reason for the user.
    """
    address = address.strip()
    try:
        parts = urlsplit(address)
        host, _port = parts.hostname, parts.port
    except ValueError:
        host = None
    if not host or parts.scheme not in ("http", "https") or len(address) > _LONGEST_FIELD:
        raise ServerError("This address is not valid. It looks like https://example.com/mcp.")
    if parts.scheme == "http" and not mcp_link.is_near(host):
        raise ServerError("Use an address that starts with https: with http, others could read what is sent.")
    if parts.username or parts.password or any(_LOOKS_SECRET.search(name) for name, _value in parse_qsl(parts.query)):
        raise ServerError("The address holds a key. Take it out, and write it in the field for the key.")
    return Server(_checked_name(name), address=address)


def program_server(name: str, command: str) -> Server:
    """
    Raises:
        ServerError: with the reason for the user.
    """
    try:
        # As a terminal does with ~/Documents.
        parts = [os.path.expanduser(part) for part in shlex.split(command)]
    except ValueError as error:
        raise ServerError("This command cannot be read: a quote is not closed.") from error
    if not parts or len(command) > _LONGEST_FIELD:
        raise ServerError("Write the command that starts the server.")
    if shutil.which(parts[0], path=mcp_link.programs_path()) is None:
        raise ServerError(f"There is no program named {parts[0]} on this Mac. Install it first, or write its full path.")
    return Server(_checked_name(name), command=tuple(parts))


def _checked_name(name: str) -> str:
    if len(name) > LONGEST_NAME or not _NAME.fullmatch(name):
        raise ServerError(f"Choose a name of up to {LONGEST_NAME} letters, digits and hyphens.")
    if name in ("nadir", BASIC_TOOLS):
        raise ServerError("This name is that of the tools of Nadir. Choose another one.")
    return name


def web_keys(key: str, header: str = "") -> dict[str, str]:
    """What is sent with each request.

    Raises:
        ServerError: with the reason for the user.
    """
    key, header = key.strip(), header.strip()
    if not key:
        return {}
    if not key.isascii() or not key.isprintable():
        raise ServerError("The key has characters that cannot be sent. Copy it again.")
    if header and not _HEADER.fullmatch(header):
        raise ServerError("The name of the header is not valid. It looks like X-API-Key.")
    if header.lower() in ("", "authorization"):
        return {"Authorization": key if " " in key else f"Bearer {key}"}
    return {header: key}


def program_keys(text: str) -> dict[str, str]:
    """One ``NAME=value`` for each line.

    Raises:
        ServerError: with the reason for the user.
    """
    keys = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        name, equals, value = line.strip().partition("=")
        if not equals or not _VARIABLE.fullmatch(name):
            # Without the line: it can hold a key.
            raise ServerError(f"Line {number} of the keys is not valid. Write one NAME=value for each line.")
        keys[name] = value
    return keys


# --- The file ---


def _file() -> Path:
    return Path(settings.NADIR_HOME) / "data" / "mcp-servers.json"


def all_servers() -> list[Server]:
    """By name. A damaged one is left out."""
    try:
        items = json.loads(_file().read_text(encoding="utf-8"))["servers"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    servers = []
    for item in items if isinstance(items, list) else []:
        try:
            servers.append(Server(**{
                **item,
                "command": tuple(item["command"]),
                "keys": tuple(item["keys"]),
                "tools": tuple(Tool.model_validate(tool) for tool in item["tools"]),
                "allowed": tuple(item.get("allowed", ())),
            }))
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(servers, key=lambda server: server.name)


def _write(servers: list[Server]) -> None:
    write_settings_file({"servers": [
        {**asdict(server), "tools": [tool.model_dump(mode="json", by_alias=True, exclude_none=True) for tool in server.tools]}
        for server in servers
    ]}, _file())


def get_server(name: str) -> Server:
    """
    Raises:
        ServerError: the server is not there.
    """
    for server in all_servers():
        if server.name == name:
            return server
    raise ServerError("This server is no longer there.")


def _replace(server: Server) -> None:
    with _LOCK:
        _write([server if other.name == server.name else other for other in all_servers()])


def change_server(name: str, **changes: Any) -> None:
    """
    Raises:
        ServerError: the server is not there.
    """
    _replace(replace(get_server(name), **changes))


def allow_tools(name: str, tools: list[str]) -> None:
    """
    Raises:
        ServerError: the server is not there.
    """
    change_server(name, allowed=tuple(tool.name for tool in get_server(name).tools if tool.name in tools))


def remove_server(name: str) -> None:
    """Forget a server and its keys."""
    mcp_sign_in.stop(name)
    with _LOCK:
        _write([server for server in all_servers() if server.name != name])
    secret_store.remove_secret(_secret(name))


# --- The keys ---


def _secret(name: str) -> str:
    return f"NADIR_MCP_SERVER_{name}"


def _keys(server: Server) -> dict[str, str]:
    return _kept(server) if server.keys else {}


def _kept(server: Server) -> dict[str, Any]:
    try:
        return json.loads(secret_store.secret_value(_secret(server.name)))
    except ValueError as error:
        raise ServerError(f"The key of {server.name} cannot be read in the Keychain. Is it unlocked?") from error


def _keep(server: Server, secret: dict[str, Any]) -> None:
    try:
        secret_store.store_secret(_secret(server.name), json.dumps(secret))
    except secret_store.SecretStoreError as error:
        raise ServerError(str(error)) from error


def _check_keychain() -> None:
    if not secret_store.keychain_available():
        raise ServerError("Nadir keeps keys in the Keychain, that only a Mac has.")


# --- The sign-in ---


def sign_in(server: Server, back_to: str, client_id: str = "", client_secret: str = "") -> None:
    """Open the page of the server. Once the user signed in, the server is added, or used again.

    Raises:
        ServerError: with the reason for the user.
    """
    _check_keychain()
    is_new = not any(other.name == server.name for other in all_servers())
    if not is_new and not server.signs_in:
        raise ServerError(f"There is already a server named {server.name}. Remove it first, or choose another name.")
    client = Access(client_id, client_secret, is_given=True) if client_id else None
    if not client and not is_new and secret_store.is_configured(_secret(server.name)):
        kept = Access(**_kept(server))
        client = kept.signed_out() if kept.is_given else None

    def done(access: Access, tools: list[Tool]) -> None:
        now, _changed, _stopped = _with_tools(server if is_new else get_server(server.name), tuple(tools))
        _keep(server, asdict(access))
        now = replace(now, signs_in=True, is_signed_out=False)
        _add(now) if is_new else _replace(now)

    try:
        mcp_sign_in.begin(server.name, mcp_sign_in.SignIn(server.address, back_to, client, done))
    except mcp_link.LinkError as error:
        raise ServerError(str(error)) from error


def sign_out(name: str) -> None:
    """Forget the access. Only a client that the user gave stays in the Keychain.

    Raises:
        ServerError: with the reason for the user.
    """
    server = get_server(name)
    if not server.signs_in:
        raise ServerError(f"{name} has no sign-in.")
    mcp_sign_in.stop(name)
    change_server(name, is_signed_out=True)
    with _one_at_a_time():
        access = Access(**_kept(server)) if secret_store.is_configured(_secret(name)) else None
        if access and access.is_given:
            _keep(server, asdict(access.signed_out()))
        else:
            secret_store.remove_secret(_secret(name))


@contextmanager
def _one_at_a_time() -> Iterator[None]:
    """In every process: most servers accept only once what renews an access."""
    path = _file().with_name(".mcp-access.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def _bearer(server: Server, refused: dict[str, str] | None = None) -> dict[str, str]:
    """The access, renewed when it ends, or when it is the one that the server refused."""
    with _one_at_a_time():
        if not secret_store.is_configured(_secret(server.name)):
            raise _signed_out(server)
        access = Access(**_kept(server))
        keys = {"Authorization": f"Bearer {access.token}"}
        if access.is_valid and keys != refused:
            return keys
        try:
            access = mcp_sign_in.renewed(access)
        except mcp_link.SignInNeeded:
            raise _signed_out(server) from None
        except mcp_link.LinkError as error:
            raise ServerError(str(error)) from error
        _keep(server, asdict(access))
        return {"Authorization": f"Bearer {access.token}"}


def _signed_out(server: Server) -> ServerError:
    change_server(server.name, is_signed_out=True)
    return ServerError(f"{server.name} asks to sign in again: an administrator can do it in Tools and Skills.")


def _exchange(server: Server, ask: Callable[[dict[str, str]], _Result]) -> _Result:
    """
    Raises:
        ServerError: with the reason for the user and the model.
    """
    keys = _bearer(server) if server.signs_in else _keys(server)
    try:
        try:
            return ask(keys)
        except mcp_link.SignInNeeded:
            if not server.signs_in:
                raise
            return ask(_bearer(server, refused=keys))
    except mcp_link.LinkError as error:
        raise ServerError(str(error)) from error


# --- The exchange ---


def add_server(server: Server, keys: dict[str, str]) -> Server:
    """Keep a server, once it has answered.

    Raises:
        ServerError: with the reason for the user.
    """
    if any(other.name == server.name for other in all_servers()):
        raise ServerError(f"There is already a server named {server.name}. Remove it first, or choose another name.")
    text = json.dumps(keys)
    if len(text) > _LONGEST_KEYS:
        raise ServerError("The keys are too long.")
    if keys:
        _check_keychain()
    try:
        tools = tuple(mcp_link.list_tools(server.address, server.command, keys))
    except mcp_link.LinkError as error:
        asks = isinstance(error, mcp_link.SignInNeeded) and not keys
        raise (AsksToSignIn if asks else ServerError)(str(error)) from error
    server = replace(server, keys=tuple(keys), tools=tools)
    if keys:
        _keep(server, keys)
    _add(server)
    return server


def _add(server: Server) -> None:
    with _LOCK:
        _write([*(other for other in all_servers() if other.name != server.name), server])


def check_server(name: str) -> tuple[Server, list[str], list[str]]:
    """Ask a server for its tools again. Gives the names of those that are new or changed, then of those turned off.

    Raises:
        ServerError: with the reason for the user.
    """
    server = get_server(name)
    tools = tuple(_exchange(server, lambda keys: mcp_link.list_tools(server.address, server.command, keys)))
    checked = _with_tools(get_server(name), tools)
    _replace(checked[0])
    return checked


def _with_tools(server: Server, tools: tuple[Tool, ...]) -> tuple[Server, list[str], list[str]]:
    """A tool that only read, and can now change something, was not allowed for that."""
    before = {tool.name: tool for tool in server.tools}
    kept = [tool for tool in tools if tool.name in server.allowed]
    stopped = [tool.name for tool in kept if not only_reads(tool) and tool.name in before and only_reads(before[tool.name])]
    server = replace(server, tools=tools, allowed=tuple(tool.name for tool in kept if tool.name not in stopped))
    return server, [tool.name for tool in tools if before.get(tool.name) != tool], stopped


def run_tool(server: Server, tool: str, values: dict[str, Any]) -> tuple[str, bool]:
    """What a tool gave, and whether it failed.

    Raises:
        ServerError: with the reason for the user and the model.
    """
    return _exchange(server, lambda keys: mcp_link.call_tool(server.address, server.command, keys, tool, values))
