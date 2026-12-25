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
from collections.abc import AsyncIterator, Awaitable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, TypeVar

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
from orchestrator.lifecycle_services import engines_instead
from orchestrator.macs import copies, engines, links, orders
from orchestrator.macs.choice import Asked, Choice, asked_by
from orchestrator.macs.identity import LinkError, tls
from orchestrator.macs.load import tell_requests
from orchestrator.macs.place import Place
from orchestrator.models import MacLink

logger = logging.getLogger(__name__)

_LOOK_SECONDS = 2.0
_ANSWER_SECONDS = 3.0
_MOST_FAILURES = 2
_TRIES = 3
_TRY_AGAIN_SECONDS = 30.0
# The address in use is kept until another one is twice as fast: a cable is about five times faster than the Wi-Fi.
_FASTER = 0.5
# The Mac or its network stopped. A Mac that is only slow is not replaced.
_STOPPED = (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ConnectTimeout)
# The same, when a helper says it of its engine.
_ENGINE_STOPPED = (404, 502, 503)
_Given = TypeVar("_Given")


@dataclass
class _Helper:
    link: MacLink
    road: httpx.AsyncHTTPTransport
    failures: int = 0
    answers: int = 0
    # A copy of a model that receives settings: its Mac may have to load it again.
    telling: asyncio.Future[copies.Told | None] | None = None
    announced: Any = None
    # When to measure its addresses again. The network card of a new cable can be ready after the first try (MLX-241).
    measure_at: float = 0.0
    _waits: set[asyncio.Timeout] = field(default_factory=set)

    async def unless_it_stops(self, work: Awaitable[_Given]) -> _Given:
        """
        Raises:
            httpx.ReadError: this Mac does not answer any more. Without this, a sleeping Mac would be waited for.
        """
        try:
            async with asyncio.timeout(None) as wait:
                self._waits.add(wait)
                try:
                    return await work
                finally:
                    self._waits.discard(wait)
        except TimeoutError as error:
            raise httpx.ReadError("This Mac does not answer any more.") from error

    def has_answered(self) -> None:
        self.answers -= 1

    def stop_waiting(self) -> None:
        while self._waits:
            self._waits.pop().reschedule(0)


class _Call(httpx.AsyncByteStream):
    """One request, and the engine that answers it. Before the first word, another engine can replace one that stops.

    It keeps its place on the engine until the end of the answer, and measures it.
    """

    def __init__(self, fleet: Fleet, request: httpx.Request) -> None:
        self._fleet, self._request = fleet, request
        _, number, path = request.url.path.split("/", 2)
        self._number, self._path = int(number), f"/{path}"
        self._is_json = request.headers.get("content-type", "").startswith("application/json")
        self._engine = 0
        self._is_second = False
        self._held = AsyncExitStack()
        # ``mac``: the helper that answers, for the usage.
        self.extensions: dict[str, Any] = {}

    async def open(self) -> httpx.Response:
        """
        Raises:
            httpx.TransportError: no Mac can answer.
        """
        targets = await _in_thread(engines_of, self._number)
        if not targets:
            raise httpx.ConnectError("No Mac has this model now.")
        try:
            answer = await self._ask(targets)
        except _STOPPED:
            if other := await self._ask_another():
                return other
            raise
        other = await self._ask_another() if answer.status_code in _ENGINE_STOPPED else None
        return other or answer

    async def _ask_another(self) -> httpx.Response | None:
        """Once only: a request that stops an engine must not stop them all."""
        if self._is_second:
            return None
        self._is_second = True
        targets = await _in_thread(engines_instead, self._number, self._engine)
        if not targets:
            return None
        await self.aclose()
        try:
            return await self._ask(targets)
        except UpstreamQueueTimeoutError as error:
            raise httpx.ReadError("The other Macs are busy.") from error

    async def _ask(self, targets: list[GatewayTarget]) -> httpx.Response:
        found = {target.instance_id: target for target in targets}
        can_choose = self._is_json and len(found) > 1
        asked = asked_by(self._request.content, current_caller().person_id) if can_choose else Asked()
        choice = self._fleet.choice
        seat = await self._held.enter_async_context(free_seat(
            [seat_of(target) for target in targets], lambda free, busy: choice.best(free, busy, asked),
        ))
        self._engine = seat.instance_id
        choice.remember(asked, seat.instance_id)
        since, at_once, is_warm = time.monotonic(), engine_load(seat.instance_id), seat.instance_id in choice.warm
        answer = await self._send(found[seat.instance_id])

        def measure(size: int) -> None:
            if answer.status_code != 200:
                return
            choice.warm.add(seat.instance_id)
            if is_warm:
                choice.measure(asked, seat.instance_id, time.monotonic() - since, size, at_once)

        self._measure = measure
        self.extensions.update(answer.extensions)
        return answer

    async def _send(self, target: GatewayTarget) -> httpx.Response:
        from orchestrator.gateway.services.http_proxy import activity_heartbeat, touch_target_last_used_at

        self._held.push_async_callback(touch_target_last_used_at, target)
        await self._held.enter_async_context(activity_heartbeat(target))
        url = httpx.URL(f"{target.base_url}{self._path}")
        headers, extensions = self._request.headers.copy(), self._request.extensions
        headers["host"] = _place(url)
        road, self._helper = self._fleet.here, None
        if target.helper:
            self._helper = helper = self._fleet.helpers.get(_place(url))
            if helper is None or not helper.link.is_here:
                raise httpx.ConnectError("This Mac is not there.")
            helper.answers += 1
            self._held.callback(helper.has_answered)
            road, extensions = helper.road, {**extensions, "timeout": {**extensions.get("timeout", {}), "connect": _ANSWER_SECONDS}}
            headers[PRIORITY_HEADER] = current_request_priority()
            # The key of the engines of this Mac stays on this Mac.
            headers.pop("authorization", None)
        self.extensions["mac"] = self._helper and self._helper.link.pk
        request = httpx.Request(self._request.method, url, headers=headers, stream=self._request.stream, extensions=extensions)
        try:
            answer = await self._unless_it_stops(road.handle_async_request(request))
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if self._helper and await _in_thread(_note, self._helper.link, is_here=False):
                await _in_thread(clear_gateway_route_cache)
            raise
        self._held.push_async_callback(answer.aclose)
        self._pieces = aiter(answer.stream)
        return answer

    async def _unless_it_stops(self, work: Awaitable[_Given]) -> _Given:
        return await (self._helper.unless_it_stops(work) if self._helper else work)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        has_started, size = False, 0
        while True:
            try:
                piece = await self._unless_it_stops(anext(self._pieces, None))
            except _STOPPED:
                other = None if has_started else await self._ask_another()
                if other is None or other.status_code != 200:
                    raise
                size = 0
                continue
            if piece is None:
                self._measure(size)
                return
            has_started = has_started or not _is_comment(piece)
            size += len(piece)
            yield piece

    async def aclose(self) -> None:
        await self._held.aclose()


def _is_comment(piece: bytes) -> bool:
    """Whole lines that only say that the engine works."""
    *lines, rest = piece.split(b"\n")
    return not rest and all(not line or line.startswith(b":") for line in lines)


@dataclass
class Fleet(httpx.AsyncBaseTransport):
    """The road to each engine. The shared client of the gateway uses it for the addresses that ``on_macs`` gives."""

    helpers: dict[str, _Helper] = field(default_factory=dict)
    choice: Choice = field(default_factory=Choice)
    here: httpx.AsyncBaseTransport = field(default_factory=lambda: httpx.AsyncHTTPTransport(trust_env=False))
    _told: int | None = None
    # At their former address: they finish their answers (MLX-240).
    _leaving: list[_Helper] = field(default_factory=list)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        call = _Call(self, request)
        try:
            answer = await call.open()
        except UpstreamQueueTimeoutError as error:
            return httpx.Response(503, json=openai_error_envelope(error.message, "upstream_queue_timeout"))
        except BaseException:
            await call.aclose()
            raise
        shown = httpx.Response(answer.status_code, headers=answer.headers, stream=call)
        shown.extensions = call.extensions  # Not a copy: the engine can still change.
        return shown

    async def aclose(self) -> None:
        for helper in [*self.helpers.values(), *self._leaving]:
            await helper.road.aclose()
        self.helpers.clear()
        self._leaving.clear()
        await self.here.aclose()

    async def follow(self) -> None:
        """Works with the gateway."""
        while True:
            since = time.monotonic()
            try:
                await self.look()
            except DatabaseError:
                pass  # Busy for a moment.
            except Exception:
                logger.exception("The helpers could not be followed")
            await asyncio.sleep(max(0.0, _LOOK_SECONDS - (time.monotonic() - since)))

    async def look(self) -> None:
        """Read the state of every helper, once."""
        await self._meet()
        if not self.helpers:
            return
        self._told = await _in_thread(tell_requests, self._told)
        changes = await asyncio.gather(*map(_look_at, list(self.helpers.values())))
        if any(changes):
            await self._meet()  # An address can be new.
        has_told = await self._share_settings()
        if await _in_thread(engines.compare) or has_told or any(changes):
            await _in_thread(clear_gateway_route_cache)

    async def _share_settings(self) -> bool:
        """The copies of a model receive its settings, without making the other Macs wait. Says whether one answered."""
        has_told = False
        waiting = await _in_thread(copies.waiting)
        for helper in self.helpers.values():
            if helper.telling is None:
                if helper.link.pk in waiting:
                    helper.telling = asyncio.ensure_future(_in_thread(orders.tell, *waiting[helper.link.pk]))
            elif helper.telling.done():
                done, helper.telling = helper.telling, None
                if told := done.result():
                    await _in_thread(copies.note, told)
                    has_told = True
        return has_told

    async def _meet(self) -> None:
        """One road to the address of each helper."""
        found = {_place(httpx.URL(links.base_url(link.address, link.port))): link for link in await _in_thread(_helpers)}
        for place in [place for place, helper in self.helpers.items() if found.get(place) != helper.link]:
            helper = self.helpers.pop(place)
            self._leaving.append(helper)
            if helper.link not in found.values():
                helper.answers = 0
                helper.stop_waiting()
        for helper in [helper for helper in self._leaving if not helper.answers]:
            self._leaving.remove(helper)
            await helper.road.aclose()
        for place, helper in self.helpers.items():
            helper.link = found[place]
        for place in found.keys() - self.helpers.keys():
            try:
                trust = await _in_thread(_trust, found[place])
            except LinkError as error:
                logger.warning("%s cannot be used: %s", found[place].name, error)
                continue
            self.helpers[place] = _Helper(found[place], httpx.AsyncHTTPTransport(verify=trust, trust_env=False))


def _place(url: httpx.URL) -> str:
    return url.netloc.decode("ascii")


def _in_thread(work: Any, *given: Any, **named: Any) -> Any:
    return sync_to_async(work, thread_sensitive=False)(*given, **named)


def _helpers() -> list[MacLink]:
    return list(links.helpers())


def _trust(link: MacLink) -> ssl.SSLContext:
    return tls(is_server=False, peer=link.certificate)


async def _look_at(helper: _Helper) -> bool:
    """Says whether something changed."""
    if helper.failures >= _MOST_FAILURES and await _move(helper, helper.link.addresses):
        return True
    try:
        state = await _ask(helper)
        links.check_version(state)
        read = engines.Engines.model_validate(state).engines
        place = Place.model_validate(state.get("place") or {}).model_dump()
    except (httpx.HTTPError, TimeoutError, LinkError, ValueError) as error:
        helper.failures += 1
        if helper.failures < _MOST_FAILURES:
            return False
        helper.stop_waiting()
        if helper.link.is_here:
            logger.warning("%s does not answer: %s", helper.link.name, type(error).__name__)
        return await _in_thread(_note, helper.link, is_here=False)
    helper.failures = 0
    changed = False
    if state["engines"] != helper.announced:
        changed = await _in_thread(engines.keep_engines, helper.link, read)
        helper.announced = state["engines"]
    changed = await _in_thread(_note, helper.link, is_here=True, may_manage=state.get("may_manage") is True) or changed
    await _in_thread(_note, helper.link, place=place)  # For the pages only: the requests take the same road.
    addresses = links.clean_addresses(state.get("addresses"))
    is_time = addresses != helper.link.addresses or time.monotonic() >= helper.measure_at
    return is_time and await _move(helper, addresses) or changed


async def _move(helper: _Helper, addresses: list[str]) -> bool:
    """Use the address that answers the fastest, for example a new cable. Says whether it is another one."""
    former = helper.link.address
    times = await asyncio.gather(*(_time(helper, address) for address in addresses))
    helper.measure_at = time.monotonic() + _TRY_AGAIN_SECONDS
    # A local name must be searched on the network at each connection: only when nothing else answers.
    answered = [
        (address.endswith(".local"), seconds * (_FASTER if address == former else 1), address)
        for address, seconds in zip(addresses, times, strict=True) if seconds is not None
    ]
    address = min(answered)[2] if answered else former
    if (address, addresses) != (former, helper.link.addresses):
        link = MacLink.objects.filter(pk=helper.link.pk)
        await _in_thread(lambda: link.update(address=address, addresses=addresses))
        helper.link.addresses = addresses
    return address != former


async def _time(helper: _Helper, address: str) -> float | None:
    """Seconds to connect. Its answer proves who it is, but takes longer to prepare than to travel (MLX-241)."""
    times = []
    try:
        await _ask(helper, address)
        async with asyncio.timeout(_ANSWER_SECONDS):
            for _ in range(_TRIES):
                since = time.monotonic()
                await _connect(address, helper.link.port)
                times.append(time.monotonic() - since)
    except (httpx.HTTPError, OSError, LinkError, ValueError):
        return None
    return min(times)


async def _connect(address: str, port: int) -> None:
    _reader, writer = await asyncio.open_connection(address, port)
    writer.close()


async def _ask(helper: _Helper, address: str = "") -> dict[str, Any]:
    request = httpx.Request(
        "GET", f"{links.base_url(address or helper.link.address, helper.link.port)}/state",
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


def _note(link: MacLink, **news: Any) -> bool:
    """Says whether something changed."""
    if all(getattr(link, name) == value for name, value in news.items()):
        return False
    for name, value in news.items():
        setattr(link, name, value)
    # The link can be gone in the meantime: nothing is written then.
    return bool(MacLink.objects.filter(pk=link.pk).update(**news))


fleet = Fleet()
