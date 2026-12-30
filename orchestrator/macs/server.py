"""What a helper answers to its main Nadir, and to nobody else (MLX-225).

The gateway listens here, on a port of its own, only while there is a link. It is in the gateway because the requests
of the main Mac wait in the same queue as those of this Mac.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
from collections.abc import Callable, Iterator
from typing import Any

import uvicorn
from asgiref.sync import sync_to_async
from django.conf import settings
from django.db import DatabaseError
from fastapi import Depends, FastAPI, HTTPException, Request
from starlette.responses import Response

from orchestrator.macs import files, links, orders, parts
from orchestrator.macs.engines import my_engines
from orchestrator.macs.identity import LinkError, tls
from orchestrator.macs.load import my_load
from orchestrator.macs.place import Wish, install, my_place
from orchestrator.models import MacLink

logger = logging.getLogger(__name__)

_LOOK_SECONDS = 0.5
_CLOSE_SECONDS = 2.0


def create_app(link_id: int) -> FastAPI:
    def is_linked() -> None:
        """The certificate says who asks. The link can have ended since the port opened: 503, so that the main Mac asks another one."""
        if not MacLink.objects.filter(pk=link_id, role=MacLink.MAIN).exists():
            raise HTTPException(503, "This link has ended.")

    app = FastAPI(openapi_url=None, dependencies=[Depends(is_linked)])

    @app.get("/state")
    def state() -> dict[str, Any]:
        MacLink.objects.filter(pk=link_id, is_accepted=False).update(is_accepted=True)
        may_manage = MacLink.objects.filter(pk=link_id, may_manage=True).exists()
        return {
            **links.about_me(), "addresses": links.my_addresses(), "load": my_load(), "engines": my_engines(), "may_manage": may_manage,
            "place": my_place() if may_manage else {},
        }

    @app.post("/engines/{number}/{path:path}")
    async def use(number: int, path: str, request: Request) -> Response:
        from orchestrator.macs.engine_door import use_engine  # It needs the gateway, that needs this file.

        return await use_engine(number, f"/{path}", request)

    def may_manage() -> None:
        """Read at each order: the permission can be taken back at any time."""
        if not MacLink.objects.filter(pk=link_id, may_manage=True).exists():
            raise HTTPException(403, "This Mac does not let the main Mac manage its models.")

    @app.post("/models/{number}/settings", dependencies=[Depends(may_manage)])
    def change(number: int, settings: orders.Settings) -> dict[str, bool]:
        return _done(orders.change, number, settings)

    @app.post("/models/{number}/specialized", dependencies=[Depends(may_manage)])
    def specialize(number: int, asked: orders.Specialized) -> dict[str, bool]:
        return _done(orders.specialize, number, asked)

    @app.post("/parts", dependencies=[Depends(may_manage)])
    def run_part(asked: parts.Part) -> dict[str, Any]:
        return _done(orders.run_part, asked)

    @app.post("/parts/files", dependencies=[Depends(may_manage)])
    def download_part(wanted: files.Wanted) -> dict[str, Any]:
        return _done(files.download_part, wanted)

    @app.post("/parts/stop", dependencies=[Depends(may_manage)])
    def stop_part(asked: parts.Model) -> dict[str, Any]:
        return _done(parts.stop, asked.model)

    @app.post("/models/{number}/{order}", dependencies=[Depends(may_manage)])
    def manage(number: int, order: orders.Order) -> dict[str, bool]:
        return _done(orders.obey, number, order)

    @app.post("/downloads", dependencies=[Depends(may_manage)])
    def download(wish: Wish) -> dict[str, bool]:
        return _done(install, wish)

    @app.delete("/link")
    def end() -> dict[str, bool]:
        MacLink.objects.filter(pk=link_id).delete()
        return {"ended": True}

    return app


def _done(work: Callable[..., dict[str, Any] | None], *given: Any) -> dict[str, Any]:
    """The reason of a refusal is for the administrator of the main Mac."""
    try:
        said = work(*given)
    except LookupError as error:
        raise HTTPException(404, "This model is no longer there.") from error
    except (ValueError, RuntimeError) as error:
        raise HTTPException(409, str(error)) from error
    return {"done": True, **(said or {})}


class Door(uvicorn.Server):
    """The port of the link."""

    def __init__(self, link: MacLink) -> None:
        self.link_id = link.pk
        only_the_main_mac = tls(is_server=True, peer=link.certificate)
        self._socket = socket.create_server(("0.0.0.0", settings.NADIR_LINK_PORT))
        super().__init__(uvicorn.Config(
            create_app(link.pk), log_config=None, access_log=False, server_header=False, lifespan="off",
            ssl_context_factory=lambda *_: only_the_main_mac,
        ))
        self._work = asyncio.create_task(self.serve(sockets=[self._socket]))

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield  # The signals are for the gateway.

    @property
    def is_open(self) -> bool:
        return not self._work.done()

    async def close(self) -> None:
        """At once: the answers in progress stop too."""
        self.should_exit = self.force_exit = True
        for listener in getattr(self, "servers", ()):
            listener.close()
        self._socket.close()
        for connection in list(self.server_state.connections):
            connection.transport.abort()
        await asyncio.wait({self._work}, timeout=_CLOSE_SECONDS)
        self._work.cancel()
        await asyncio.to_thread(parts.stop_all)


async def keep_the_door() -> None:
    """Works with the gateway: opens the port when a link is made, and closes it when the link ends."""
    door: Door | None = None
    try:
        while True:
            door = await _follow(door)
            await asyncio.to_thread(parts.tell_memory)
            await asyncio.sleep(_LOOK_SECONDS)
    finally:
        if door:
            await door.close()


async def _follow(door: Door | None) -> Door | None:
    try:
        link = await sync_to_async(links.main_link, thread_sensitive=False)()
    except DatabaseError:
        return door  # Busy for a moment.
    if door and (link is None or link.pk != door.link_id or not door.is_open):
        await door.close()
        door = None
    if door or link is None:
        return door
    try:
        return Door(link)
    except (OSError, LinkError) as error:
        logger.warning("The main Mac cannot reach this one: %s", error)
        return None
