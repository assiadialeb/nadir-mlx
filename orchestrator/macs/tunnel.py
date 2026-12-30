"""The road between the engines of a shared model: TLS, with the certificates of the link (MLX-270).

An engine sends its numbers without protection. So it only talks to its own Mac, on 127.0.0.1, and Nadir carries them.
When a road ends, the shared model is over, but mlx can wait for ever for the engine that is gone. So both functions
take ``ended``, called at the end of each road: it stops the engine of this Mac.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import ssl
import sys
from collections.abc import Callable

_BLOCK = 1024 * 1024
_SECONDS_TO_WAIT = 60  # The other engine reads its files before it answers.
# A cable that is removed closes nothing: without these limits, the engines would wait for minutes.
_SILENT, _EACH, _TRIES = 4, 2, 3  # Seconds before the first question "are you there?", then between them.
_NO_ANSWER = getattr(socket, "TCP_RXT_CONNDROPTIME", 0x80)  # macOS: seconds before what is sent is given up.


async def open_exit(
    host: str, port: int, engine_port: int, tls: ssl.SSLContext, ended: Callable[[], None],
) -> asyncio.Server:
    """What arrives from the other Mac, given to the engine of this one."""

    async def _arrive(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await _carry(reader, writer, "127.0.0.1", engine_port, None)
        ended()

    return await asyncio.start_server(_arrive, host, port, ssl=tls, limit=_BLOCK)


async def open_entry(
    port: int, host: str, exit_port: int, tls: ssl.SSLContext, ended: Callable[[], None],
) -> asyncio.Server:
    """What the engine of this Mac sends, given to the other Mac."""

    async def _leave(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await _carry(reader, writer, host, exit_port, tls)
        ended()

    return await asyncio.start_server(_leave, "127.0.0.1", port, limit=_BLOCK)


async def _carry(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, host: str, port: int, tls: ssl.SSLContext | None,
) -> None:
    """Both directions, until one side ends: the other side is then closed, so that no engine waits for ever."""
    others: list[asyncio.StreamWriter] = [writer]
    with contextlib.suppress(OSError, TimeoutError, asyncio.IncompleteReadError):
        far_reader, far_writer = await asyncio.wait_for(_reach(host, port, tls), _SECONDS_TO_WAIT)
        others.append(far_writer)
        for end in others:
            _notice_a_cut(end.get_extra_info("socket"))
        there = asyncio.create_task(_copy(reader, far_writer))
        back = asyncio.create_task(_copy(far_reader, writer))
        _, unfinished = await asyncio.wait({there, back}, return_when=asyncio.FIRST_COMPLETED)
        for task in unfinished:
            task.cancel()
    for end in others:
        end.close()


def _notice_a_cut(road: socket.socket) -> None:
    road.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for option, value in (
        (getattr(socket, "TCP_KEEPALIVE", getattr(socket, "TCP_KEEPIDLE", None)), _SILENT),
        (socket.TCP_KEEPINTVL, _EACH), (socket.TCP_KEEPCNT, _TRIES),
    ):
        road.setsockopt(socket.IPPROTO_TCP, option, value)
    if sys.platform == "darwin":
        road.setsockopt(socket.IPPROTO_TCP, _NO_ANSWER, _SILENT + _EACH * _TRIES)


async def _reach(host: str, port: int, tls: ssl.SSLContext | None) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    while True:
        try:
            return await asyncio.open_connection(host, port, ssl=tls, limit=_BLOCK)
        except ConnectionRefusedError:
            await asyncio.sleep(0.2)


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    with contextlib.suppress(OSError):
        while block := await reader.read(_BLOCK):
            writer.write(block)
            await writer.drain()
