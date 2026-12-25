"""The helpers of this Mac, followed by its gateway (MLX-226).

The gateway reads the state of each one every two seconds, and sends its requests through a road that only accepts the
certificate of the link. A request for a model that helpers have comes here to receive its Mac (MLX-227). Without a
helper, nothing here runs in the path of a request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import ssl
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

import httpx
from asgiref.sync import sync_to_async
from django.db import DatabaseError

from orchestrator.gateway.caller import current_caller
from orchestrator.gateway.errors import openai_error_envelope
from orchestrator.gateway.gpu_scheduler import PRIORITY_HEADER, current_request_priority
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.gateway.router import GatewayTarget
from orchestrator.gateway.selectors import engines_of
from orchestrator.gateway.upstream_concurrency import UpstreamQueueTimeoutError, engine_load, free_seat, seat_of
from orchestrator.macs import engines, links
from orchestrator.macs.choice import Asked, Choice, asked_by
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


class _Answer(httpx.AsyncByteStream):
    """Keeps the place on the engine until the end, and measures it."""

    def __init__(self, stream: Any, held: AsyncExitStack, measure: Callable[[int], None]) -> None:
        self._stream, self._held, self._measure, self._size = stream, held, measure, 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for piece in self._stream:
            self._size += len(piece)
            yield piece
        self._measure(self._size)

    async def aclose(self) -> None:
        await self._held.aclose()


@dataclass
class Fleet(httpx.AsyncBaseTransport):
    """The road to each engine. The shared client of the gateway uses it for the addresses that ``on_macs`` gives."""

    helpers: dict[str, _Helper] = field(default_factory=dict)
    choice: Choice = field(default_factory=Choice)
    here: httpx.AsyncBaseTransport = field(default_factory=lambda: httpx.AsyncHTTPTransport(trust_env=False))

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        _, number, path = request.url.path.split("/", 2)
        found = {target.instance_id: target for target in await _in_thread(engines_of, int(number))}
        if not found:
            raise httpx.ConnectError("No Mac has this model now.", request=request)
        is_json = request.headers.get("content-type", "").startswith("application/json")
        asked = asked_by(request.content, current_caller().person_id) if is_json and len(found) > 1 else Asked()
        held = AsyncExitStack()
        try:
            seat = await held.enter_async_context(free_seat(
                [seat_of(target) for target in found.values()], lambda free, busy: self.choice.best(free, busy, asked),
            ))
            self.choice.remember(asked, seat.instance_id)
            return await self._send(request, found[seat.instance_id], f"/{path}", asked, held)
        except UpstreamQueueTimeoutError as error:
            return httpx.Response(503, json=openai_error_envelope(error.message, "upstream_queue_timeout"))
        except BaseException:
            await held.aclose()
            raise

    async def _send(
        self, request: httpx.Request, target: GatewayTarget, path: str, asked: Asked, held: AsyncExitStack,
    ) -> httpx.Response:
        from orchestrator.gateway.services.http_proxy import activity_heartbeat, touch_target_last_used_at

        held.push_async_callback(touch_target_last_used_at, target)
        await held.enter_async_context(activity_heartbeat(target))
        url = httpx.URL(f"{target.base_url}{path}")
        road, headers, times = self.here, request.headers.copy(), request.extensions.get("timeout", {})
        headers["host"] = _place(url)
        if target.helper:
            helper = self.helpers.get(_place(url))
            if helper is None:
                raise httpx.ConnectError("This Mac is no longer linked.", request=request)
            road, times = helper.road, {**times, "connect": _ANSWER_SECONDS}
            headers[PRIORITY_HEADER] = current_request_priority()
            # The key of the engines of this Mac stays on this Mac.
            headers.pop("authorization", None)
        since, at_once = time.monotonic(), engine_load(target.instance_id)
        answer = await road.handle_async_request(httpx.Request(
            request.method, url, headers=headers, stream=request.stream, extensions={**request.extensions, "timeout": times},
        ))
        held.push_async_callback(answer.aclose)

        def measure(size: int) -> None:
            if answer.status_code == 200:
                self.choice.measure(asked, target.instance_id, time.monotonic() - since, size, at_once)

        return httpx.Response(
            answer.status_code, headers=answer.headers, stream=_Answer(answer.stream, held, measure), extensions=answer.extensions,
        )

    async def aclose(self) -> None:
        for helper in self.helpers.values():
            await helper.road.aclose()
        self.helpers.clear()
        await self.here.aclose()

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
