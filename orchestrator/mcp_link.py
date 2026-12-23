"""The exchange with an MCP server that the user added (MLX-173).

Each exchange opens its own link, and closes it: a program only runs for the time of an action.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import IO, Any, TypeVar

import anyio
import httpx
from asgiref.sync import async_to_sync
from mcp import ClientSession, McpError, StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, EmbeddedResource, TextContent, TextResourceContents, Tool

from orchestrator.mcp.server import mcp as nadir

# A program can have to download itself the first time.
_WEB_SECONDS, _PROGRAM_SECONDS = 20, 90
_ACTION_SECONDS = 120
MOST_TOOLS = 200
_SHORTEST_KEY = 6
# The app starts with a short PATH.
_PROGRAM_FOLDERS = ("/opt/homebrew/bin", "/usr/local/bin", "~/.local/bin")

# What the library says when an address gives a 404.
_NOT_FOUND = "Session terminated"

_Result = TypeVar("_Result")


class LinkError(RuntimeError):
    """The exchange failed, with the reason in plain words."""


def programs_path() -> str:
    folders = os.environ.get("PATH", os.defpath).split(os.pathsep)
    return os.pathsep.join(dict.fromkeys([*folders, *(os.path.expanduser(folder) for folder in _PROGRAM_FOLDERS)]))


def list_tools(address: str, command: Sequence[str], keys: dict[str, str]) -> list[Tool]:
    """
    Raises:
        LinkError: with the reason in plain words.
    """
    async def ask(session: ClientSession) -> list[Tool]:
        tools: list[Tool] = []
        cursor = None
        while len(tools) < MOST_TOOLS:
            page = await session.list_tools(cursor)
            tools += page.tools
            cursor = page.nextCursor
            if not cursor or not page.tools:
                break
        return tools[:MOST_TOOLS]

    return _exchange(address, command, keys, ask, _WEB_SECONDS if address else _PROGRAM_SECONDS)


def call_tool(
    address: str, command: Sequence[str], keys: dict[str, str], name: str, values: dict[str, Any],
) -> tuple[str, bool]:
    """What the tool gave, and whether it failed.

    Raises:
        LinkError: with the reason in plain words.
    """
    async def ask(session: ClientSession) -> CallToolResult:
        return await session.call_tool(name, values)

    result = _exchange(address, command, keys, ask, _ACTION_SECONDS)
    return _hide("\n".join(map(_text, result.content)), keys), bool(result.isError)


def _text(part: Any) -> str:
    if isinstance(part, TextContent):
        return part.text
    if isinstance(part, EmbeddedResource) and isinstance(part.resource, TextResourceContents):
        return part.resource.text
    return f"[{part.type}: left out, only text can be read here]"


def _hide(text: str, keys: dict[str, str]) -> str:
    """A server can repeat its key: neither the page nor the model must see it."""
    for value in keys.values():
        for secret in (value, value.removeprefix("Bearer ")):
            if len(secret) >= _SHORTEST_KEY:
                text = text.replace(secret, "•••")
    return text


# --- The link ---


def _exchange(
    address: str,
    command: Sequence[str],
    keys: dict[str, str],
    ask: Callable[[ClientSession], Awaitable[_Result]],
    seconds: float,
) -> _Result:
    async def run() -> _Result:
        with anyio.fail_after(seconds):
            link = _web(address, keys, seconds) if address else _program(command, keys, errors)
            async with link as (read, write), ClientSession(read, write) as session:
                started = await session.initialize()
                if started.serverInfo.name == nadir.name:
                    raise LinkError("This is Nadir itself. Its tools are already in the options of the Playground.")
                return await ask(session)

    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as errors:
        try:
            return async_to_sync(run)()
        except Exception as error:  # The library gathers what happens in several tasks.
            reason = _reason(list(_causes(error)), seconds)
            if command and not isinstance(error, TimeoutError):
                reason += _last_words(errors)
            raise LinkError(_hide(reason, keys)) from None


@asynccontextmanager
async def _web(address: str, keys: dict[str, str], seconds: float) -> AsyncIterator[tuple[Any, Any]]:
    async with (
        httpx.AsyncClient(headers=keys, timeout=httpx.Timeout(seconds, connect=10)) as client,
        streamable_http_client(address, http_client=client) as (read, write, _session_id),
    ):
        yield read, write


@asynccontextmanager
async def _program(command: Sequence[str], keys: dict[str, str], errors: IO[str]) -> AsyncIterator[tuple[Any, Any]]:
    # The library gives the program a few variables only: never the keys of Nadir.
    server = StdioServerParameters(
        command=command[0], args=list(command[1:]), env={"PATH": programs_path(), **keys},
        cwd=Path.home(), encoding_error_handler="replace",
    )
    async with stdio_client(server, errlog=errors) as streams:
        yield streams


# --- The reason of a failure ---


def _causes(error: Any) -> Iterator[BaseException]:
    """What failed, in the groups of the library."""
    parts = getattr(error, "exceptions", None)
    if parts is None:
        yield error
        return
    for part in parts:
        yield from _causes(part)


# The first that fits: a TimeoutError is an OSError too.
_FAILURES: tuple[tuple[tuple[type[BaseException], ...], str], ...] = (
    ((TimeoutError, httpx.TimeoutException), "The server did not answer in {seconds:.0f} seconds."),
    ((httpx.HTTPError,), "Nothing answers at this address. Check it, and the network."),
    ((OSError,), "The program cannot start."),
    ((RuntimeError, ValueError), "The answer of the server cannot be read."),
)


def _reason(causes: list[BaseException], seconds: float) -> str:
    told = next(filter(None, map(_told_by_server, causes)), None)
    if told:
        return told
    failures = (words for cause in causes for kinds, words in _FAILURES if isinstance(cause, kinds))
    return next(failures, "The server stopped before it answered.").format(seconds=seconds)


def _told_by_server(cause: BaseException) -> str | None:
    if isinstance(cause, LinkError):
        return str(cause)
    if isinstance(cause, httpx.HTTPStatusError):
        return _refusal(cause.response.status_code)
    message = cause.error.message if isinstance(cause, McpError) else ""
    if message == _NOT_FOUND:
        return _refusal(404)
    # "Connection closed" only says that it stopped.
    return f"The server answered: {message[:300]}" if message and "closed" not in message.lower() else None


def _refusal(code: int) -> str:
    if code in (401, 403):
        return "The server refused the key, or asks for one. Nadir cannot open a sign-in page: use a key."
    if code in (404, 405):
        return "There is no MCP server at this address. It often ends with /mcp."
    return f"The server refused the request (code {code})."


def _last_words(errors: IO[str]) -> str:
    """What a program wrote before it failed: often the only explanation."""
    errors.seek(0)
    lines = [line.strip() for line in errors.read()[-4000:].splitlines() if line.strip()]
    return f" It wrote: {lines[-1][:300]}" if lines else ""
