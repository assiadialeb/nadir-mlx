"""FastMCP server factory for Nadir (Streamable HTTP / SSE-compatible clients)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.server import StreamableHTTPASGIApp
from mcp.server.transport_security import TransportSecuritySettings

from orchestrator.mcp.auth_middleware import NadirMcpAuthMiddleware
from orchestrator.mcp.tools import register_tools

MCP_HTTP_PATH = os.environ.get("NADIR_MCP_PATH", "/mcp").strip() or "/mcp"

_LOOPBACK_HOST_PATTERNS = (
    "127.0.0.1",
    "127.0.0.1:*",
    "localhost",
    "localhost:*",
    "[::1]",
    "[::1]:*",
    "::1",
    "::1:*",
)


def _parse_csv_env(name: str) -> list[str]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def mcp_allowed_hosts() -> list[str]:
    """Hosts accepted by MCP transport security (anti DNS rebinding)."""
    hosts = list(_LOOPBACK_HOST_PATTERNS)
    for host in _parse_csv_env("NADIR_MCP_ALLOWED_HOSTS"):
        hosts.append(host if ":" in host else f"{host}:*")
    # Preserve order, drop duplicates.
    return list(dict.fromkeys(hosts))


def mcp_allowed_origins() -> list[str]:
    """Browser Origins allowed to call MCP.

    Empty list rejects any request that carries an ``Origin`` header (CLI/SDK
    clients that omit Origin still work), matching the gateway Origin guard.
    """
    return _parse_csv_env("NADIR_MCP_CORS_ORIGINS")


def _mcp_transport_security() -> TransportSecuritySettings:
    """Always enable Host/Origin checks (loopback defaults + optional extras)."""
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=mcp_allowed_hosts(),
        allowed_origins=mcp_allowed_origins(),
    )


mcp = FastMCP(
    "nadir-mlx",
    stateless_http=True,
    streamable_http_path=MCP_HTTP_PATH,
    transport_security=_mcp_transport_security(),
)
register_tools(mcp)


@dataclass
class _HttpState:
    """ASGI handler and session manager, created on first use."""

    application: Any | None = None
    session_manager_ready: bool = False


_http = _HttpState()


def mcp_django_mount_enabled() -> bool:
    """Return True when ``/mcp`` should be mounted on Django ASGI.

    Defaults to **false** (opt-in). Prefer ``manage.py run_mcp`` on loopback.
    Set ``NADIR_MCP_ENABLED=true`` only when the ASGI bind is intentional and
    auth/Host rules are configured.

    This flag does **not** control ``mcp_session_lifespan`` — ``run_mcp`` always
    needs the session manager regardless of Django mount.
    """
    return os.environ.get("NADIR_MCP_ENABLED", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def mcp_http_enabled() -> bool:
    """Alias for :func:`mcp_django_mount_enabled` (backward compatible name)."""
    return mcp_django_mount_enabled()


def mcp_http_mount_path() -> str:
    """Return the URL mount path for the MCP ASGI sub-application."""
    normalized = MCP_HTTP_PATH if MCP_HTTP_PATH.startswith("/") else f"/{MCP_HTTP_PATH}"
    return normalized.rstrip("/") or "/mcp"


def ensure_mcp_session_manager() -> None:
    """Initialize the Streamable HTTP session manager (idempotent)."""
    if _http.session_manager_ready:
        return
    mcp.streamable_http_app()
    _http.session_manager_ready = True


@asynccontextmanager
async def mcp_session_lifespan() -> AsyncIterator[None]:
    """Keep the MCP session manager task group alive for the ASGI process.

    Always starts the session manager. Django ASGI mount is gated separately by
    :func:`mcp_django_mount_enabled`.
    """
    ensure_mcp_session_manager()
    async with mcp.session_manager.run():
        yield


def get_mcp_http_application() -> Any:
    """Return the authenticated Streamable HTTP ASGI handler."""
    if _http.application is None:
        ensure_mcp_session_manager()
        handler = StreamableHTTPASGIApp(mcp.session_manager)
        _http.application = NadirMcpAuthMiddleware(handler)
    return _http.application


def reset_mcp_http_application_cache() -> None:
    """Clear the cached ASGI handler (tests only)."""
    _http.application = None
    _http.session_manager_ready = False
