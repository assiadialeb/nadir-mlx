"""Find a linked Mac again when its address changes (MLX-240)."""

from __future__ import annotations

import asyncio
import socket
import subprocess
from types import SimpleNamespace

import httpx
import pytest

from orchestrator.macs import fleet as fleet_module
from orchestrator.macs import links, server
from orchestrator.models import MacLink

pytestmark = [pytest.mark.ticket("MLX-240"), pytest.mark.django_db(transaction=True)]

CABLE, NEW_CABLE, WIFI, NAME = "10.0.0.2", "169.254.82.70", "192.168.1.110", "laptop.local"


@pytest.fixture()
def network(two_macs, monkeypatch):
    """``at``: seconds to answer at each address of the helper. The others are silent."""
    network = SimpleNamespace(at={CABLE: 0.0}, gives=[CABLE, WIFI, NAME], closed=[], error=httpx.ConnectTimeout("silent"))

    class Road(httpx.MockTransport):
        def __init__(self, **_options):
            super().__init__(answer)

        async def aclose(self):
            network.closed.append(self)

    async def answer(request):
        if request.url.host not in network.at:
            raise network.error
        await asyncio.sleep(network.at[request.url.host])
        if request.url.path == "/state":
            given = {} if network.gives is None else {"addresses": network.gives}
            return httpx.Response(200, json={**links.about_me(), "engines": [], **given})
        return await two_macs.instead[request.url.host](request)

    async def connect(address, _port):
        await asyncio.sleep(network.at[address])

    monkeypatch.setattr(fleet_module, "_connect", connect)
    monkeypatch.setattr(fleet_module, "_trust", lambda _link: "trust")
    monkeypatch.setattr("orchestrator.macs.engines.keep_engines", lambda *_: False)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", Road)
    two_macs.helper.road = Road()
    return network


async def look(two_macs, times=1):
    for _ in range(times):
        await two_macs.fleet.look()
    return await asyncio.to_thread(lambda: MacLink.objects.get())


@pytest.mark.anyio
@pytest.mark.ac("AC1")
@pytest.mark.parametrize(("left", "found"), [
    ({WIFI: 0.0, NAME: 0.0}, WIFI),
    ({NAME: 0.0}, NAME),  # The cable has a new address, and there is no other network.
])
async def test_ac1_a_lost_mac_is_found_at_another_address(two_macs, network, left, found):
    assert (await look(two_macs)).addresses == [CABLE, WIFI, NAME]
    network.at = left
    assert not (await look(two_macs, 2)).is_here
    link = await look(two_macs, 2)
    assert (link.address, link.is_here) == (found, True)
    assert list(two_macs.fleet.helpers) == [f"{found}:11382"]


@pytest.mark.anyio
@pytest.mark.ac("AC1")
async def test_ac1_a_mac_that_is_off_keeps_its_address(two_macs, network):
    await look(two_macs)
    network.at = {}
    link = await look(two_macs, 4)
    assert (link.address, link.is_here) == (CABLE, False)
    network.at = {CABLE: 0.0}
    assert (await look(two_macs)).is_here


@pytest.mark.anyio
@pytest.mark.ac("AC2")
async def test_ac2_a_new_cable_is_used_when_it_is_faster(two_macs, network):
    network.at = {CABLE: 0.03, NEW_CABLE: 0.0, NAME: 0.0}
    network.gives = [CABLE, NEW_CABLE, NAME]
    assert (await look(two_macs)).address == NEW_CABLE
    network.at[CABLE] = 0.0
    assert (await look(two_macs, 3)).address == NEW_CABLE  # Nothing new: nothing to compare.


@pytest.mark.anyio
@pytest.mark.ticket("MLX-241")
@pytest.mark.ac("MLX-241:AC1")
async def test_an_address_that_was_not_ready_is_tried_again(two_macs, network):
    network.at, network.gives = {CABLE: 0.03}, [CABLE, NEW_CABLE]
    assert (await look(two_macs)).address == CABLE
    network.at[NEW_CABLE] = 0.0
    assert (await look(two_macs)).address == CABLE  # Not at each look.
    two_macs.helper.measure_at = 0
    assert (await look(two_macs)).address == NEW_CABLE


@pytest.mark.anyio
@pytest.mark.ticket("MLX-241")
@pytest.mark.ac("MLX-241:AC2")
@pytest.mark.parametrize(("seconds", "used"), [(0.6, CABLE), (0.4, NEW_CABLE)])
async def test_the_address_stays_for_a_small_difference(two_macs, network, monkeypatch, seconds, used):
    async def time(_helper, address):
        return {CABLE: 1.0, NEW_CABLE: seconds}[address]

    monkeypatch.setattr(fleet_module, "_time", time)
    network.gives = [CABLE, NEW_CABLE]
    assert (await look(two_macs)).address == used


@pytest.mark.anyio
@pytest.mark.ac("AC3")
async def test_ac3_the_answers_in_progress_end_at_the_former_address(two_macs, network):
    end = asyncio.Event()

    async def words():
        yield b"Hello"
        await end.wait()
        yield b" you"

    async def answer(_request):
        return httpx.Response(200, content=words())

    two_macs.instead[CABLE] = answer
    two_macs.fleet.choice.measure(fleet_module.Asked(), two_macs.here.pk, 9, 1, 1)
    async with httpx.AsyncClient(transport=two_macs.fleet) as client:
        asked = asyncio.create_task(client.post(f"{two_macs.address}/v1/chat/completions", json={}))
        while not two_macs.helper.answers:
            await asyncio.sleep(0.01)
        network.at, network.gives = {CABLE: 0.03, NEW_CABLE: 0.0}, [CABLE, NEW_CABLE]
        assert (await look(two_macs, 2)).address == NEW_CABLE
        assert network.closed == []
        end.set()
        assert (await asked).text == "Hello you"
    await look(two_macs)
    assert network.closed[-1] is two_macs.helper.road


@pytest.mark.anyio
@pytest.mark.ac("AC4")
async def test_ac4_another_computer_at_a_known_address_is_not_used(two_macs, network):
    await look(two_macs)
    network.at, network.error = {}, httpx.ConnectError("certificate verify failed")
    link = await look(two_macs, 4)
    assert (link.address, link.is_here) == (CABLE, False)


@pytest.mark.anyio
@pytest.mark.ac("AC5")
async def test_ac5_a_former_version_gives_no_address(two_macs, network):
    network.gives = None
    link = await look(two_macs)
    assert (link.address, link.addresses, link.is_here) == (CABLE, [], True)


@pytest.mark.ac("AC2")
def test_ac2_a_helper_gives_all_its_addresses(monkeypatch):
    def card(address, family=socket.AF_INET):
        return [SimpleNamespace(family=family, address=address)]

    cards = {"lo0": card("127.0.0.1"), "en0": card(WIFI), "en8": card(NEW_CABLE), "en9": card("fe80::1", socket.AF_INET6)}
    monkeypatch.setattr("psutil.net_if_addrs", lambda: cards)
    links._local_name.cache_clear()
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: SimpleNamespace(stdout="laptop\n"))
    monkeypatch.setattr(server, "my_load", dict)
    state = next(route.endpoint for route in server.create_app(1).routes if route.path == "/state")
    assert state()["addresses"] == [NEW_CABLE, WIFI, NAME]

    def fail(*_, **__):
        raise OSError

    links._local_name.cache_clear()
    monkeypatch.setattr(subprocess, "run", fail)
    assert links.my_addresses() == [NEW_CABLE, WIFI]
    links._local_name.cache_clear()


@pytest.mark.ac("AC4")
@pytest.mark.parametrize("given", [
    None, "10.0.0.2", [7, None], ["127.0.0.1"], ["0.0.0.0"], ["224.0.0.1"], ["example.com"], ["a.b.local"], ["10.0.0.2:80"], [".local"],
])
def test_ac4_only_addresses_of_a_local_network_are_kept(given):
    assert links.clean_addresses(given) == []
    assert len(links.clean_addresses([WIFI] * 99)) == 16


@pytest.mark.anyio
@pytest.mark.ticket("MLX-241")
@pytest.mark.ac("MLX-241:AC1")
async def test_the_time_to_prepare_an_answer_does_not_hide_the_cable(two_macs, network, monkeypatch):
    """Two real Macs: 1 ms by the cable, 5 ms by the Wi-Fi, and much more to prepare an answer."""
    network.at, network.gives = {CABLE: 0.05, NEW_CABLE: 0.05}, [CABLE, NEW_CABLE]
    waits = {CABLE: 0.005, NEW_CABLE: 0.005}
    monkeypatch.setattr(fleet_module, "_connect", lambda address, _port: asyncio.sleep(waits[address]))
    assert (await look(two_macs)).address == CABLE
    waits[NEW_CABLE] = 0.0
    two_macs.helper.measure_at = 0  # Both answered, and they are measured again.
    assert (await look(two_macs)).address == NEW_CABLE


@pytest.mark.anyio
@pytest.mark.ticket("MLX-241")
async def test_the_time_to_connect_is_measured_on_a_real_port(two_macs, network, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(fleet_module, "_ask", lambda *_: asyncio.sleep(0))
    listener = await asyncio.start_server(lambda _reader, writer: writer.close(), "127.0.0.1", 0)
    two_macs.helper.link.port = listener.sockets[0].getsockname()[1]
    assert 0 < await fleet_module._time(two_macs.helper, "127.0.0.1") < 1
    listener.close()
    await listener.wait_closed()
    assert await fleet_module._time(two_macs.helper, "127.0.0.1") is None
