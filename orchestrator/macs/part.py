"""The program that runs the part of one Mac in a shared model: its engine, and the roads to the others (MLX-293).

They end together: a road that ends stops the engine, and an engine that stops closes the roads, so the other Macs
stop too. It receives its job on its input. On a helper, the input stays open: when Nadir closes it, or stops,
everything ends. On the main Mac, it is the process of the model, stopped like the others.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import signal
import socket
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import IO

from pydantic import BaseModel

from orchestrator.macs import tunnel
from orchestrator.macs.identity import tls
from orchestrator.start_failure import note_in_log

_SECONDS_TO_STOP = 3
# Below the ports that macOS and Linux give to any program that connects: no one takes it before the engine opens it.
_PORTS = range(20000, 32000)


class Helper(BaseModel):
    host: str
    port: int
    certificate: str


class Job(BaseModel):
    command: list[str]
    log: str
    rank: int
    macs: int
    # On a helper: the certificate of the main Mac. On the main Mac: its helpers, in the order of their rank.
    main: str | None = None
    helpers: list[Helper] = []


async def run(job: Job, orders: IO[str], tell: Callable[[int], None]) -> bool:
    """``tell`` receives the port where a helper waits for the main Mac. Says whether its own engine ended everything."""
    over = asyncio.Event()
    loop = asyncio.get_running_loop()
    leaving, leaves = await tunnel.open_exit()
    engine_port, servers, roads = _free_port(), [leaving], []
    if job.main:
        threading.Thread(target=_wait_for_the_end, args=(orders, loop, over.set), daemon=True).start()
        gate = await tunnel.open_gate("0.0.0.0", engine_port, leaves, tls(is_server=True, peer=job.main), over.set)
        tell(tunnel.port_of(gate))
        servers.append(gate)
    else:
        loop.add_signal_handler(signal.SIGTERM, over.set)
        roads = [asyncio.create_task(tunnel.carry(*ends, over.set)) for ends in _ring(job.helpers, engine_port, leaves)]
    with tempfile.NamedTemporaryFile("w", suffix=".json") as hosts, open(job.log, "a", encoding="utf-8") as log:
        json.dump(_addresses(job, engine_port, tunnel.port_of(leaving)), hosts)
        hosts.flush()
        engine = await asyncio.create_subprocess_exec(
            *job.command, stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=log,
            env={**os.environ, "MLX_HOSTFILE": hosts.name, "MLX_RANK": str(job.rank)},
        )
        ends = {asyncio.create_task(over.wait()), asyncio.create_task(engine.wait())}
        await asyncio.wait(ends, return_when=asyncio.FIRST_COMPLETED)
        is_alone = not over.is_set()
        for road in roads:
            road.cancel()  # An engine that waits for the others only stops when its road is closed.
        await _stop(engine)
    if is_alone and engine.returncode < 0 and engine.returncode != -signal.SIGTERM:
        note_in_log(Path(job.log), f"macOS stopped the server (signal {-engine.returncode}).")
    for server in servers:
        server.close()
    return is_alone


def _ring(helpers: list[Helper], engine_port: int, leaves: tunnel.Opening) -> list[tuple[tunnel.Opening, tunnel.Opening]]:
    """What leaves each engine arrives at the next one. Between two helpers too, it passes here: they do not know each other."""
    known = [(helper, tls(is_server=False, peer=helper.certificate)) for helper in helpers]

    def to_each(way: bytes) -> list[tunnel.Opening]:
        return [tunnel.to_helper(helper.host, helper.port, trust, way) for helper, trust in known]

    return list(zip([leaves, *to_each(tunnel.LEAVES)], [*to_each(tunnel.ARRIVES), tunnel.to_engine(engine_port)], strict=True))


def _addresses(job: Job, engine_port: int, exit_port: int) -> list[list[str]]:
    """For mlx: where this engine listens, and the next one, that is behind the exit."""
    return [[f"127.0.0.1:{engine_port if rank == job.rank else exit_port}"] for rank in range(job.macs)]


def _free_port() -> int:
    for port in random.sample(_PORTS, 100):
        try:
            with socket.create_server(("127.0.0.1", port)):
                return port
        except OSError:
            continue
    raise RuntimeError("No free port for the engine")


def _wait_for_the_end(orders: IO[str], loop: asyncio.AbstractEventLoop, end: Callable[[], None]) -> None:
    orders.read()
    if not loop.is_closed():
        loop.call_soon_threadsafe(end)


async def _stop(engine: asyncio.subprocess.Process) -> None:
    if engine.returncode is None:
        engine.terminate()
    try:
        await asyncio.wait_for(engine.wait(), _SECONDS_TO_STOP)
    except TimeoutError:
        engine.kill()
        await engine.wait()


def main() -> None:
    job = Job.model_validate_json(sys.stdin.readline())
    is_alone = asyncio.run(run(job, sys.stdin, lambda port: print(port, flush=True)))
    os._exit(1 if is_alone else 0)  # A thread still waits for the input.


if __name__ == "__main__":
    main()
