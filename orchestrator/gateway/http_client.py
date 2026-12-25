"""Shared httpx client lifecycle for the Nadir Gateway."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import AsyncIterator

import httpx
from django.conf import settings
from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from orchestrator.env_utils import env_float
from orchestrator.macs.server import keep_the_door
from orchestrator.usage import close_register


@dataclass
class _ClientHolder:
    """The process-wide client, once created."""

    client: httpx.AsyncClient | None = None


_shared = _ClientHolder()


def _client_timeout() -> httpx.Timeout:
    seconds = env_float(
        "NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS",
        float(settings.NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS),
    )
    return httpx.Timeout(seconds)


def get_http_client() -> httpx.AsyncClient:
    """Return the process-wide client, creating one on demand for tests."""
    if _shared.client is None or _shared.client.is_closed:
        _shared.client = httpx.AsyncClient(timeout=_client_timeout())
    return _shared.client


def startup_http_client() -> None:
    """Create the shared upstream HTTP client."""
    if _shared.client is None or _shared.client.is_closed:
        _shared.client = httpx.AsyncClient(timeout=_client_timeout())


async def shutdown_http_client() -> None:
    """Close the shared upstream HTTP client."""
    if _shared.client is not None and not _shared.client.is_closed:
        await _shared.client.aclose()
    _shared.client = None


@asynccontextmanager
async def gateway_lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """FastAPI lifespan hook that owns the shared httpx client."""
    startup_http_client()
    link = asyncio.create_task(keep_the_door())
    try:
        yield
    finally:
        link.cancel()
        with suppress(asyncio.CancelledError):
            await link
        await shutdown_http_client()
        await run_in_threadpool(close_register)
