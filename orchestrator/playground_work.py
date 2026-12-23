"""Work of the Playground that gives its result at the end: an image, a sound, a text."""

from __future__ import annotations

import struct
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx

from orchestrator.batch_services import local_gateway_url
from orchestrator.gateway_client_auth import gateway_auth_headers
from orchestrator.playground import CUT, UNREACHABLE, refusal

# How often the page is told that work goes on. It also notices that the user stopped.
_BEAT_SECONDS = 1.0

Read = Callable[[httpx.Response], dict[str, Any]]
Explain = Callable[[httpx.Response], str | None]


def do_work(path: str, request: dict[str, Any], read: Read, explain: Explain) -> Iterator[dict[str, Any]]:
    """Empty events while the model works, then its result with ``done``, or ``error``.

    Args:
        path: Service of the gateway.
        request: What httpx sends: ``json``, or ``data`` and ``files``.
        read: Makes the event of the page from a good answer.
        explain: The reason of a refusal, when it is one of this kind of work.
    """
    started = time.perf_counter()
    result: dict[str, Any] = {}
    # Alone in its thread: a stopped page must not wait for the end of the work.
    work = threading.Thread(
        target=lambda: result.update(_ask(path, request, read, explain)), name="playground-work", daemon=True
    )
    work.start()
    while work.is_alive():
        yield {}
        work.join(_BEAT_SECONDS)
    if "done" in result:
        result["done"]["seconds"] = round(time.perf_counter() - started, 1)
    yield result or {"error": CUT}


def _ask(path: str, request: dict[str, Any], read: Read, explain: Explain) -> dict[str, Any]:
    try:
        # The gateway has its own limit for the time of the work.
        with httpx.Client(timeout=httpx.Timeout(None, connect=5.0), trust_env=False) as client:
            answer = client.post(local_gateway_url(path), headers=gateway_auth_headers(), **request)
    except httpx.ConnectError:
        return {"error": UNREACHABLE}
    except httpx.HTTPError:
        return {"error": CUT}
    if answer.is_error:
        return {"error": explain(answer) or refusal(answer)}
    try:
        return read(answer)
    except (ValueError, LookupError, TypeError, struct.error):
        return {"error": CUT}
