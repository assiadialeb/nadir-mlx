"""A port is busy when a program listens on it, not after its last connections (MLX-158)."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from contextlib import closing

import pytest

from orchestrator.server_manager import _wait_for_port_release, is_port_free

pytestmark = pytest.mark.ticket("MLX-158")


def _listen(host: str) -> socket.socket:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    server = socket.socket(family, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, 0))
    server.listen()
    return server


@pytest.fixture(params=["127.0.0.1", "0.0.0.0"])
def released_port(request) -> Iterator[int]:
    """Port of a stopped server that closed its last connection first (TIME_WAIT)."""
    with closing(_listen(request.param)) as server:
        port = server.getsockname()[1]
        with closing(socket.create_connection(("127.0.0.1", port))) as client:
            accepted, _ = server.accept()
            accepted.close()
            assert client.recv(1) == b""
    with closing(socket.socket()) as plain, pytest.raises(OSError):
        plain.bind(("127.0.0.1", port))
    yield port


@pytest.mark.ac("MLX-158:AC1")
def test_a_port_is_free_right_after_its_server_stopped(released_port: int) -> None:
    assert is_port_free(released_port)
    assert _wait_for_port_release(released_port, 0)


@pytest.mark.ac("MLX-158:AC2")
@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0", "::"])
def test_a_listening_program_keeps_the_port_busy(host: str) -> None:
    with closing(_listen(host)) as server:
        assert not is_port_free(server.getsockname()[1])
