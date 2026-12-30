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
    engine_shared.install_in_mlx_lm("46,18")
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
    return server, server.sockets[0].getsockname()[1]


def _port(server):
    return server.sockets[0].getsockname()[1]


@pytest.mark.ac("MLX-270:AC4")
def test_the_numbers_cross_the_encrypted_road_in_both_directions(macs):
    ends = []

    def over():
        ends.append("over")

    async def _run():
        received = []
        engine, engine_port = await _engine(received)
        far = await tunnel.open_exit("127.0.0.1", 0, engine_port, macs("book", "studio", is_server=True), over)
        near = await tunnel.open_entry(0, "127.0.0.1", _port(far), macs("studio", "book", is_server=False), over)
        reader, writer = await asyncio.open_connection("127.0.0.1", _port(near))
        writer.write(b"numbers" * 1000)
        back = await asyncio.wait_for(reader.readexactly(14000), 10)
        writer.close()
        for server in (near, far, engine):
            server.close()
        return back, b"".join(received)

    assert asyncio.run(_run()) == (b"numbers" * 2000, b"numbers" * 1000)


@pytest.mark.ac("MLX-270:AC3")
def test_when_one_engine_stops_the_other_one_knows_it(macs):
    ends = []

    def over():
        ends.append("over")

    async def _run():
        async def _stop(_reader, writer):
            writer.close()

        engine = await asyncio.start_server(_stop, "127.0.0.1", 0)
        far = await tunnel.open_exit("127.0.0.1", 0, _port(engine), macs("book", "studio", is_server=True), over)
        near = await tunnel.open_entry(0, "127.0.0.1", _port(far), macs("studio", "book", is_server=False), over)
        reader, writer = await asyncio.open_connection("127.0.0.1", _port(near))
        rest = await asyncio.wait_for(reader.read(), 10)
        writer.close()
        for _ in range(100):
            await asyncio.sleep(0.01 * (len(ends) < 2))
        for server in (near, far, engine):
            server.close()
        return rest

    assert asyncio.run(_run()) == b"" and ends == ["over", "over"]  # Each Mac can stop its own engine.


@pytest.mark.ac("MLX-270:AC4")
def test_another_mac_reaches_no_engine(macs):
    ends = []

    def over():
        ends.append("over")

    async def _run():
        received = []
        engine, engine_port = await _engine(received)
        far = await tunnel.open_exit("127.0.0.1", 0, engine_port, macs("book", "studio", is_server=True), over)
        stranger = macs("stranger", "book", is_server=False)
        with pytest.raises((ssl.SSLError, ConnectionError)):
            reader, writer = await asyncio.open_connection("127.0.0.1", _port(far), ssl=stranger)
            writer.write(b"numbers")
            if await asyncio.wait_for(reader.read(), 10) == b"":
                raise ConnectionResetError
        for server in (far, engine):
            server.close()
        return received

    assert asyncio.run(_run()) == [] and not ends  # A stranger stops nothing.


@pytest.mark.ac("MLX-270:AC3")
def test_an_engine_that_is_not_ready_is_waited_for_and_not_for_ever(macs, monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as door:
        closed = door.getsockname()[1]
    monkeypatch.setattr(tunnel, "_SECONDS_TO_WAIT", 0.5)
    ends = []

    def over():
        ends.append("over")

    async def _run():
        near = await tunnel.open_entry(0, "127.0.0.1", closed, macs("studio", "book", is_server=False), over)
        reader, writer = await asyncio.open_connection("127.0.0.1", _port(near))
        rest = await asyncio.wait_for(reader.read(), 10)
        writer.close()
        await asyncio.sleep(0.01)
        near.close()
        return rest

    assert asyncio.run(_run()) == b"" and ends == ["over"]


@pytest.mark.ac("MLX-270:AC3")
@pytest.mark.parametrize("system", ["darwin", "linux"])
def test_a_removed_cable_is_noticed_in_seconds(monkeypatch, system):
    monkeypatch.setattr(tunnel.sys, "platform", system)
    asked = []
    tunnel._notice_a_cut(SimpleNamespace(setsockopt=lambda *option: asked.append(option)))

    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in asked
    assert max(value for _level, _option, value in asked) <= 10
    assert ((socket.IPPROTO_TCP, tunnel._NO_ANSWER, 10) in asked) == (system == "darwin")
