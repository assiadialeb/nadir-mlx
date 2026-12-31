"""The roads between the engines of a shared model: TLS, with the certificates of the link (MLX-270).

An engine sends its numbers without protection. So it only talks to its own Mac, on 127.0.0.1, and Nadir carries them.
The engines form a ring: each one sends to the next. The main Mac opens every road, because a helper never calls it
(ADR 010): one that arrives at the engine of the helper, and one that leaves it.

When a road ends, the shared model is over, but mlx can wait for ever for the engine that is gone. So ``ended`` is
called at the end of each road: it stops the engine of this Mac.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import ssl
import sys
from collections.abc import Awaitable, Callable

Road = tuple[asyncio.StreamReader, asyncio.StreamWriter]
Opening = Callable[[], Awaitable[Road]]

# The first byte of a road says which one it is.
ARRIVES, LEAVES = b">", b"<"
_BLOCK = 1024 * 1024
SECONDS_TO_WAIT = 60  # The other engine starts before it answers.
# A cable that is removed closes nothing: without these limits, the engines would wait for minutes.
_SILENT, _EACH, _TRIES = 4, 2, 3  # Seconds before the first question "are you there?", then between them.
_NO_ANSWER = getattr(socket, "TCP_RXT_CONNDROPTIME", 0x80)  # macOS: seconds before what is sent is given up.


def port_of(server: asyncio.Server) -> int:
    return server.sockets[0].getsockname()[1]


async def open_exit() -> tuple[asyncio.Server, Opening]:
    """Where the engine of this Mac sends its numbers. The road is given once the engine is there."""
    came: asyncio.Queue[Road] = asyncio.Queue()
    server = await asyncio.start_server(lambda *road: came.put_nowait(road), "127.0.0.1", 0, limit=_BLOCK)
    return server, came.get


async def open_gate(
    host: str, engine_port: int, leaving: Opening, tls: ssl.SSLContext, ended: Callable[[], None],
    ways: bytes = ARRIVES + LEAVES,
) -> asyncio.Server:
    """On a helper: the main Mac opens its roads here. Without them, the engine would wait for ever."""
    both = {ARRIVES: to_engine(engine_port), LEAVES: leaving}
    expected = {way: both[way] for way in (ARRIVES, LEAVES) if way in ways}

    async def _open(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        way = b""
        with contextlib.suppress(OSError, TimeoutError):
            way = await asyncio.wait_for(reader.read(1), SECONDS_TO_WAIT)
        if engine := expected.pop(way, None):
            await carry(_already((reader, writer)), engine, ended)
        else:
            writer.close()

    def _give_up() -> None:
        if expected:
            ended()

    server = await asyncio.start_server(_open, host, 0, ssl=tls, limit=_BLOCK)
    asyncio.get_running_loop().call_later(SECONDS_TO_WAIT, _give_up)
    return server


def to_engine(port: int) -> Opening:
    return lambda: _reach("127.0.0.1", port, None)


def to_helper(host: str, port: int, tls: ssl.SSLContext, way: bytes) -> Opening:
    async def _open() -> Road:
        road = await _reach(host, port, tls)
        road[1].write(way)
        return road

    return _open


async def carry(one: Opening, other: Opening, ended: Callable[[], None]) -> None:
    """Both directions, until one side ends: the other side is then closed, so that no engine waits for ever."""
    roads: list[Road] = []
    try:
        with contextlib.suppress(OSError, TimeoutError):
            async with asyncio.timeout(SECONDS_TO_WAIT):
                for opening in (one, other):
                    roads.append(await opening())
            await _exchange(*roads)
    finally:
        for _reader, writer in roads:
            writer.close()
        ended()


async def _exchange(one: Road, other: Road) -> None:
    for _reader, writer in (one, other):
        _notice_a_cut(writer.get_extra_info("socket"))
    both = {asyncio.create_task(_copy(one[0], other[1])), asyncio.create_task(_copy(other[0], one[1]))}
    try:
        await asyncio.wait(both, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in both:
            task.cancel()


def _already(road: Road) -> Opening:
    async def _open() -> Road:
        return road

    return _open


def _notice_a_cut(road: socket.socket) -> None:
    road.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for option, value in (
        (getattr(socket, "TCP_KEEPALIVE", getattr(socket, "TCP_KEEPIDLE", None)), _SILENT),
        (socket.TCP_KEEPINTVL, _EACH), (socket.TCP_KEEPCNT, _TRIES),
    ):
        road.setsockopt(socket.IPPROTO_TCP, option, value)
    if sys.platform == "darwin":
        road.setsockopt(socket.IPPROTO_TCP, _NO_ANSWER, _SILENT + _EACH * _TRIES)


async def _reach(host: str, port: int, tls: ssl.SSLContext | None) -> Road:
    while True:
        try:
            return await asyncio.open_connection(host, port, ssl=tls, limit=_BLOCK)
        except ConnectionRefusedError:
            if tls:
                raise  # A helper gives its port when it is ready: its part is already over.
            await asyncio.sleep(0.2)


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while block := await reader.read(_BLOCK):
            writer.write(block)
            await writer.drain()
    except OSError as error:
        print(f"The road between the Macs closed: {error}", file=sys.stderr, flush=True)  # In the log of the model.
