"""MLX-270: one model in the engines of several Macs, with unequal parts and an encrypted road between them."""

from __future__ import annotations

import asyncio
import json
import socket
import ssl
import struct
import sys
from types import ModuleType, SimpleNamespace

import pytest

from orchestrator import engine_shared, secret_store
from orchestrator.macs import tunnel
from orchestrator.macs.identity import own_certificate, tls
from orchestrator.macs.split import Mac, Part, Weights, read_weights, share

pytestmark = pytest.mark.ticket("MLX-270")

BIG, SMALL = Mac("studio", room=100, speed=10), Mac("book", room=50, speed=2)


def _layers(parts):
    return [(part.mac.name, part.layers) for part in parts]


@pytest.mark.ac("MLX-270:AC1")
def test_the_fastest_mac_takes_as_much_as_it_can():
    model = Weights(layers=(10,) * 12, shared=5)

    assert _layers(share(model, 0, [BIG, SMALL])) == [("studio", 9), ("book", 3)]
    assert _layers(share(model, 12, [BIG, SMALL])) == [("studio", 8), ("book", 4)]  # The conversations take room too.


@pytest.mark.ac("MLX-270:AC1")
def test_a_mac_that_is_not_needed_is_left_out():
    small, big = Weights(layers=(10,) * 4, shared=5), Weights(layers=(10,) * 12, shared=5)
    fast = Mac("other", room=60, speed=8)

    assert share(small, 0, [BIG, SMALL]) == [Part(BIG, 4)]
    assert _layers(share(big, 0, [BIG, SMALL, fast])) == [("studio", 9), ("other", 3)]


@pytest.mark.ac("MLX-270:AC1")
def test_the_main_mac_always_has_a_part():
    model = Weights(layers=(10,) * 5, shared=5)

    assert _layers(share(model, 0, [SMALL, BIG])) == [("book", 1), ("studio", 4)]


def test_macs_that_are_too_small_together_say_how_much_is_missing():
    gb = 1024**3
    with pytest.raises(ValueError, match="needs 45 GB, and the linked Macs have 30 GB"):
        share(Weights((10 * gb,) * 4, 5 * gb), 0, [Mac("a", 20 * gb, 1), Mac("b", 10 * gb, 1)])


def test_the_size_of_the_layers_is_read_without_the_weights(tmp_path):
    sizes = {
        "model.embed_tokens.weight": 7, "model.layers.0.mlp.weight": 3, "model.layers.1.mlp.weight": 5,
        "model.layers.1.norm.weight": 1, "vision_tower.layers.0.weight": 90, "mtp.layers.0.weight": 90,
    }
    header, place = {"__metadata__": {"format": "mlx"}}, 0
    for name, size in sizes.items():
        header[name] = {"dtype": "U8", "shape": [size], "data_offsets": [place, place + size]}
        place += size
    text = json.dumps(header).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text)

    assert read_weights(tmp_path) == Weights(layers=(3, 6), shared=7)


def test_the_engine_receives_the_parts(monkeypatch):
    asked = []
    module = ModuleType("mlx_lm.models.pipeline")
    module.PipelineMixin = type("PipelineMixin", (), {"pipeline": lambda self, group, split=None: asked.append((group, split))})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    engine_shared.install_in_mlx_lm(SimpleNamespace(sharded_load=None), "46,18")
    module.PipelineMixin().pipeline("group")
    module.PipelineMixin().pipeline("group", [1, 2])

    assert asked == [("group", [46, 18]), ("group", [1, 2])]


# --- The road ---


@pytest.fixture()
def macs(settings, tmp_path, monkeypatch):
    """``macs("studio", "book", is_server=True)``: how the first Mac recognizes the second one."""
    monkeypatch.setenv(secret_store.LINK_KEY_NAME, "test-password")
    certificates = {}

    def _is(name):
        settings.NADIR_HOME = tmp_path / name
        certificates[name] = own_certificate()

    def _tls(me, peer, *, is_server):
        _is(peer)
        _is(me)
        return tls(is_server=is_server, peer=certificates[peer])

    return _tls


async def _engine(received):
    """Repeats what it receives, twice as long."""
    async def _answer(reader, writer):
        try:
            while block := await reader.read(65536):
                received.append(block)
                writer.write(block * 2)
        finally:
            writer.close()

    server = await asyncio.start_server(_answer, "127.0.0.1", 0)
    return server, tunnel.port_of(server)


@pytest.fixture()
def ends():
    return []


async def _helper(macs, ends, engine_port, leaving=None):
    """The gate of the book, and where its engine sends its numbers."""
    exit_, leaves = await tunnel.open_exit()
    gate = await tunnel.open_gate(
        "127.0.0.1", engine_port, leaving or leaves, macs("book", "studio", is_server=True), lambda: ends.append("book"),
    )
    return gate, exit_


_ROADS = set()  # asyncio does not keep its tasks: Python could remove a road in the middle of a test.


def _road(macs, ends, gate, one, way=tunnel.ARRIVES, me="studio"):
    """The studio carries what ``one`` gives."""
    other = tunnel.to_helper("127.0.0.1", tunnel.port_of(gate), macs(me, "book", is_server=False), way)
    road = asyncio.create_task(tunnel.carry(one, other, lambda: ends.append(me)))
    _ROADS.add(road)
    road.add_done_callback(_ROADS.discard)
    return road


async def _until(ready):
    for _ in range(500):
        if ready():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("Too long.")


@pytest.mark.ac("MLX-270:AC4")
def test_the_numbers_cross_the_encrypted_road_in_both_directions(macs, ends):
    async def _run():
        received = []
        engine, engine_port = await _engine(received)
        gate, exit_ = await _helper(macs, ends, engine_port)
        near, leaves = await tunnel.open_exit()
        _road(macs, ends, gate, leaves)
        reader, writer = await asyncio.open_connection("127.0.0.1", tunnel.port_of(near))
        writer.write(b"numbers" * 1000)
        back = await asyncio.wait_for(reader.readexactly(14000), 10)
        writer.close()
        await _until(lambda: len(ends) == 2)
        for server in (near, gate, exit_, engine):
            server.close()
        return back, b"".join(received)

    assert asyncio.run(_run()) == (b"numbers" * 2000, b"numbers" * 1000)


@pytest.mark.ac("MLX-293:AC4")
def test_the_main_mac_also_opens_the_road_that_leaves_the_helper(macs, ends):
    async def _run():
        received = []
        engine, engine_port = await _engine(received)  # The one of the studio.
        gate, exit_ = await _helper(macs, ends, 1)
        _road(macs, ends, gate, tunnel.to_engine(engine_port), tunnel.LEAVES)
        reader, writer = await asyncio.open_connection("127.0.0.1", tunnel.port_of(exit_))
        writer.write(b"numbers")
        back = await asyncio.wait_for(reader.readexactly(14), 10)
        writer.close()
        await _until(lambda: len(ends) == 2)
        for server in (gate, exit_, engine):
            server.close()
        return back

    assert asyncio.run(_run()) == b"numbersnumbers"


@pytest.mark.ac("MLX-270:AC3")
def test_when_one_engine_stops_the_other_one_knows_it(macs, ends):
    async def _run():
        async def _stop(_reader, writer):
            writer.close()

        engine = await asyncio.start_server(_stop, "127.0.0.1", 0)
        gate, exit_ = await _helper(macs, ends, tunnel.port_of(engine))
        near, leaves = await tunnel.open_exit()
        _road(macs, ends, gate, leaves)
        reader, writer = await asyncio.open_connection("127.0.0.1", tunnel.port_of(near))
        rest = await asyncio.wait_for(reader.read(), 10)
        writer.close()
        await _until(lambda: len(ends) == 2)
        for server in (near, gate, exit_, engine):
            server.close()
        return rest

    assert asyncio.run(_run()) == b"" and sorted(ends) == ["book", "studio"]  # Each Mac can stop its own engine.


@pytest.mark.ac("MLX-270:AC4")
def test_another_mac_reaches_no_engine(macs, ends):
    async def _run():
        received = []
        engine, engine_port = await _engine(received)
        gate, exit_ = await _helper(macs, ends, engine_port)
        stranger = macs("stranger", "book", is_server=False)
        with pytest.raises((ssl.SSLError, ConnectionError)):
            reader, writer = await asyncio.open_connection("127.0.0.1", tunnel.port_of(gate), ssl=stranger)
            writer.write(tunnel.ARRIVES + b"numbers")
            if await asyncio.wait_for(reader.read(), 10) == b"":
                raise ConnectionResetError
        for server in (gate, exit_, engine):
            server.close()
        return received

    assert asyncio.run(_run()) == [] and not ends  # A stranger stops nothing.


@pytest.mark.ac("MLX-293:AC4")
def test_a_road_that_is_not_expected_is_closed(macs, ends):
    async def _run():
        gate, exit_ = await _helper(macs, ends, 1)
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", tunnel.port_of(gate), ssl=macs("studio", "book", is_server=False))
        writer.write(b"?")
        rest = await asyncio.wait_for(reader.read(), 10)
        writer.close()
        for server in (gate, exit_):
            server.close()
        return rest

    assert asyncio.run(_run()) == b"" and not ends


@pytest.mark.ac("MLX-270:AC3")
def test_an_engine_that_is_not_ready_is_waited_for_and_not_for_ever(monkeypatch, ends):
    with socket.create_server(("127.0.0.1", 0)) as door:
        closed = door.getsockname()[1]
    monkeypatch.setattr(tunnel, "SECONDS_TO_WAIT", 0.5)

    async def _run():
        near, leaves = await tunnel.open_exit()
        road = asyncio.create_task(tunnel.carry(leaves, tunnel.to_engine(closed), lambda: ends.append("over")))
        reader, writer = await asyncio.open_connection("127.0.0.1", tunnel.port_of(near))
        rest = await asyncio.wait_for(reader.read(), 10)
        writer.close()
        await road
        near.close()
        return rest

    assert asyncio.run(_run()) == b"" and ends == ["over"]


@pytest.mark.ac("MLX-293:AC5")
def test_a_helper_does_not_wait_for_ever_for_the_main_mac(macs, monkeypatch, ends):
    monkeypatch.setattr(tunnel, "SECONDS_TO_WAIT", 0.1)

    async def _run():
        gate, exit_ = await _helper(macs, ends, 1)
        await _until(lambda: ends)
        for server in (gate, exit_):
            server.close()

    asyncio.run(_run())
    assert ends == ["book"]


@pytest.mark.ac("MLX-270:AC3")
@pytest.mark.parametrize("system", ["darwin", "linux"])
def test_a_removed_cable_is_noticed_in_seconds(monkeypatch, system):
    monkeypatch.setattr(tunnel.sys, "platform", system)
    asked = []
    tunnel._notice_a_cut(SimpleNamespace(setsockopt=lambda *option: asked.append(option)))

    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in asked
    assert max(value for _level, _option, value in asked) <= 10
    assert ((socket.IPPROTO_TCP, tunnel._NO_ANSWER, 10) in asked) == (system == "darwin")
