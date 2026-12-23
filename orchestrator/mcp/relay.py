"""Link between the Claude app and the MCP server of Nadir (MLX-166).

The Claude app cannot open a local address: it starts a program and talks to it through
its input and output, one JSON-RPC message per line. This program sends each message to
Nadir. It reads the key where Nadir keeps it, so the file of Claude holds none.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TextIO

import httpx
from django.conf import settings

from orchestrator.env_utils import env_int, env_str
from orchestrator.mcp.auth_middleware import configured_mcp_api_key

# What the program needs to find the data of Nadir when Claude starts it.
_ENVIRONMENT = ("NADIR_HOME", "NADIR_SETTINGS_FILE", "PYTHONNOUSERSITE", "PYTHONPYCACHEPREFIX")
_HEADERS = {"Accept": "application/json, text/event-stream"}
# A model can take minutes to start: only the connection has a limit.
_TIMEOUT = httpx.Timeout(None, connect=5.0)
_PARALLEL_MESSAGES = 8
_SERVER_ERROR = -32000
_NOT_RUNNING = (
    "Nadir does not answer. Open Nadir-MLX, and turn on “Let an assistant manage your "
    "models” in Settings > Advanced."
)
_KEY_REFUSED = "Nadir refused the key of the assistant. Check it in Settings > Advanced."


def claude_configuration() -> str:
    """What the user pastes into ``claude_desktop_config.json``."""
    server = {
        "command": sys.executable,
        "args": [str(Path(settings.BASE_DIR) / "manage.py"), "mcp_relay"],
        "env": {name: os.environ[name] for name in _ENVIRONMENT if os.environ.get(name)},
    }
    return json.dumps({"mcpServers": {"nadir": server}}, indent=2, ensure_ascii=False)


def server_url() -> str:
    host = env_str("NADIR_MCP_HOST", "127.0.0.1")
    if host == "0.0.0.0":  # Listens everywhere: this Mac included.
        host = "127.0.0.1"
    return f"http://{host}:{env_int('NADIR_MCP_PORT', 11381)}{env_str('NADIR_MCP_PATH', '/mcp')}"


def _messages(response: httpx.Response) -> Iterator[str]:
    """The JSON-RPC messages of an answer, each on one line."""
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        for line in response.iter_lines():
            data = line.removeprefix("data:").strip() if line.startswith("data:") else ""
            if data:
                yield data
        return
    text = response.read().decode("utf-8").strip()
    if text:
        yield json.dumps(json.loads(text), ensure_ascii=False)


def _ask(client: httpx.Client, url: str, line: str) -> Iterator[str]:
    key = configured_mcp_api_key()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    request = {"content": line.encode("utf-8"), "headers": headers}
    with client.stream("POST", url, **request) as response:
        if response.status_code == httpx.codes.UNAUTHORIZED:
            raise RuntimeError(_KEY_REFUSED)
        if response.is_error:
            raise RuntimeError(f"Nadir refused the request (code {response.status_code}).")
        yield from _messages(response)


def _error(line: str, reason: str) -> str | None:
    """The answer to a request that failed. A notification gets none."""
    try:
        message = json.loads(line)
    except ValueError:
        return None
    if not isinstance(message, dict) or message.get("id") is None:
        return None
    error: dict[str, Any] = {"code": _SERVER_ERROR, "message": reason}
    return json.dumps({"jsonrpc": "2.0", "id": message["id"], "error": error}, ensure_ascii=False)


def relay(source: TextIO, target: TextIO, client: httpx.Client, url: str) -> None:
    """Send each line of ``source`` to Nadir and write its answers, until ``source`` ends."""
    lock = threading.Lock()

    def write(text: str) -> None:
        with lock:
            target.write(text + "\n")
            target.flush()

    def handle(line: str) -> None:
        try:
            for answer in _ask(client, url, line):
                write(answer)
            return
        except httpx.HTTPError:
            reason = _NOT_RUNNING
        except (RuntimeError, ValueError) as error:
            reason = str(error)
        answer = _error(line, reason)
        if answer:
            write(answer)

    # A slow request, such as the start of a model, does not hold up the others.
    with ThreadPoolExecutor(_PARALLEL_MESSAGES) as pool:
        for line in source:
            if line.strip():
                pool.submit(handle, line.strip())


def run() -> None:
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")
    headers = {**_HEADERS, "Content-Type": "application/json"}
    # The key stays on this Mac: no proxy taken from the environment.
    with httpx.Client(headers=headers, timeout=_TIMEOUT, trust_env=False) as client:
        relay(sys.stdin, sys.stdout, client, server_url())
