"""The helpers of this Mac, followed by its gateway (MLX-226).

The gateway reads the state of each one every two seconds, and sends its requests through a road that only accepts the
certificate of the link. Without a helper, nothing here runs in the path of a request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import ssl
from dataclasses import dataclass, field
from typing import Any

import httpx
from asgiref.sync import sync_to_async
from django.db import DatabaseError

from orchestrator.gateway.gpu_scheduler import PRIORITY_HEADER, current_request_priority
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.macs import engines, links
from orchestrator.macs.identity import LinkError, tls
from orchestrator.models import MacLink

logger = logging.getLogger(__name__)

_LOOK_SECONDS = 2.0
_ANSWER_SECONDS = 3.0
_MOST_FAILURES = 2


@dataclass
class _Helper:
    link: MacLink
    road: httpx.AsyncHTTPTransport
    failures: int = 0
    announced: Any = None


@dataclass
class Fleet(httpx.AsyncBaseTransport):
    """The road of each helper, by its address. The shared client of the gateway uses it for ``https``."""

    helpers: dict[str, _Helper] = field(default_factory=dict)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        helper = self.helpers.get(_place(request.url))
        if helper is None:
            raise httpx.ConnectError("This Mac is no longer linked.", request=request)
        request.headers[PRIORITY_HEADER] = current_request_priority()
        # The key of the engines of this Mac stays on this Mac.
        request.headers.pop("authorization", None)
        times = request.extensions.get("timeout", {})
        request.extensions = {**request.extensions, "timeout": {**times, "connect": _ANSWER_SECONDS}}
        return await helper.road.handle_async_request(request)

    async def aclose(self) -> None:
        for helper in self.helpers.values():
            await helper.road.aclose()
        self.helpers.clear()

    async def follow(self) -> None:
        """Works with the gateway."""
        while True:
            try:
                await self.look()
            except DatabaseError:
                pass  # Busy for a moment.
            except Exception:
                logger.exception("The helpers could not be followed")
            await asyncio.sleep(_LOOK_SECONDS)

    async def look(self) -> None:
        """Read the state of every helper, once."""
        found = {_place(httpx.URL(links.base_url(link.address, link.port))): link for link in await _in_thread(_helpers)}
        for place in [place for place, helper in self.helpers.items() if found.get(place) != helper.link]:
            await self.helpers.pop(place).road.aclose()
        for place in found.keys() - self.helpers.keys():
            try:
                trust = await _in_thread(_trust, found[place])
            except LinkError as error:
                logger.warning("%s cannot be used: %s", found[place].name, error)
                continue
            self.helpers[place] = _Helper(found[place], httpx.AsyncHTTPTransport(verify=trust, trust_env=False))
        if not found:
            return
        changes = await asyncio.gather(*map(_look_at, list(self.helpers.values())))
        if await _in_thread(engines.compare) or any(changes):
            await _in_thread(clear_gateway_route_cache)


def _place(url: httpx.URL) -> str:
    return url.netloc.decode("ascii")


def _in_thread(work: Any, *given: Any) -> Any:
    return sync_to_async(work, thread_sensitive=False)(*given)


def _helpers() -> list[MacLink]:
    return list(links.helpers())


def _trust(link: MacLink) -> ssl.SSLContext:
    return tls(is_server=False, peer=link.certificate)


async def _look_at(helper: _Helper) -> bool:
    """Says whether something changed."""
    try:
        state = await _ask(helper)
        links.check_version(state)
        read = engines.Engines.model_validate(state).engines
    except (httpx.HTTPError, LinkError, ValueError) as error:
        helper.failures += 1
        if helper.failures < _MOST_FAILURES and helper.link.is_here:
            return False
        if helper.link.is_here:
            logger.warning("%s does not answer: %s", helper.link.name, type(error).__name__)
        return await _in_thread(_say_here, helper.link, False)
    helper.failures = 0
    changed = False
    if state != helper.announced:
        changed = await _in_thread(engines.keep_engines, helper.link, read)
        helper.announced = state
    return await _in_thread(_say_here, helper.link, True) or changed


async def _ask(helper: _Helper) -> dict[str, Any]:
    request = httpx.Request(
        "GET", f"{links.base_url(helper.link.address, helper.link.port)}/state",
        extensions={"timeout": httpx.Timeout(_ANSWER_SECONDS).as_dict()},
    )
    async with asyncio.timeout(_ANSWER_SECONDS):
        answer = await helper.road.handle_async_request(request)
        try:
            state = json.loads(await answer.aread())
        finally:
            await answer.aclose()
    if answer.status_code != 200 or not isinstance(state, dict):
        raise LinkError("Its answer cannot be read.")
    return state


def _say_here(link: MacLink, is_here: bool) -> bool:
    if link.is_here == is_here:
        return False
    link.is_here = is_here
    # The link can be gone in the meantime: nothing is written then.
    return bool(MacLink.objects.filter(pk=link.pk).update(is_here=is_here))


fleet = Fleet()
