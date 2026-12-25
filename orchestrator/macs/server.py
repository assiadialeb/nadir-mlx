"""What a helper answers to its main Nadir, and to nobody else (MLX-225).

It is a program of its own, that only exists with a link. It ends with the link, and closes all it had open.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Any

import uvicorn
from django.conf import settings
from django.db import DatabaseError, connection
from fastapi import FastAPI

from orchestrator.macs import links
from orchestrator.macs.identity import tls
from orchestrator.models import MacLink
from orchestrator.serve_supervisor import start_children, stop_children

logger = logging.getLogger(__name__)

_LOOK_SECONDS = 0.5
_START_AGAIN_SECONDS = 5.0


def create_app(link_id: int) -> FastAPI:
    app = FastAPI(openapi_url=None)

    @app.get("/state")
    def state() -> dict[str, Any]:
        MacLink.objects.filter(pk=link_id, is_accepted=False).update(is_accepted=True)
        return links.about_me()

    @app.delete("/link")
    def end() -> dict[str, bool]:
        MacLink.objects.filter(pk=link_id).delete()
        return {"ended": True}

    return app


def serve(link: MacLink) -> None:
    threading.Thread(target=_leave_with, args=(link.pk,), name="nadir-link-watch", daemon=True).start()
    uvicorn.run(
        create_app(link.pk), host="0.0.0.0", port=settings.NADIR_LINK_PORT, access_log=False, server_header=False,
        timeout_graceful_shutdown=1, ssl_context_factory=lambda *_: tls(is_server=True, peer=link.certificate),
    )


def _leave_with(link_id: int) -> None:
    while _exists(link_id):
        time.sleep(_LOOK_SECONDS)
    logger.info("The link is ended: the port for the main Mac closes.")
    os._exit(0)  # The answers in progress stop too.


def _exists(link_id: int) -> bool:
    try:
        return MacLink.objects.filter(pk=link_id).exists()
    except DatabaseError:
        return True  # Busy for a moment.
    finally:
        connection.close()


class LinkKeeper:
    """Called by ``serve`` several times a second: starts the program above when there is a link."""

    def __init__(self) -> None:
        self._processes: list[Any] = []
        self._next_look = 0.0

    def __call__(self) -> None:
        now = time.monotonic()
        if now < self._next_look or any(process.poll() is None for process in self._processes):
            return
        self._next_look = now + 1.0
        try:
            is_helper = links.main_link() is not None
        except DatabaseError:
            return
        finally:
            connection.close()
        if is_helper:
            self._next_look = now + _START_AGAIN_SECONDS
            self._processes = start_children([[sys.executable, str(settings.BASE_DIR / "manage.py"), "run_link"]])

    def stop(self) -> None:
        stop_children(self._processes)
