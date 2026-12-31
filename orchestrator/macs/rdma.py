"""The direct cable between two Macs: RDMA over Thunderbolt (MLX-297, ADR 011).

It answers about five times faster than the network of the same cable, so two Macs can work together on each layer.
Nothing encrypts it: it is used only when both Macs allow it. macOS turns it on, and its port needs an address: Nadir has
not the right to do either, so it says what is missing.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import subprocess
from dataclasses import dataclass

import psutil

from orchestrator.models import MacLink

_PORT = re.compile(r"hca_id:\s*(rdma_\w+).*?state:\s*PORT_(\w+)", re.DOTALL)
OFF = "RDMA is off in macOS"
NO_CABLE = "no Thunderbolt cable to another Mac"
NO_ADDRESS = "the port of the cable has no address"


@dataclass(frozen=True)
class Road:
    here: str  # The RDMA port of this Mac, and the one of the other.
    there: str
    address: str  # Of the other Mac, on this cable.


def ready() -> dict[str, str]:
    """The ports of this Mac that can be used now, each with its address and its network, as ``10.0.0.1/30``."""
    cards = psutil.net_if_addrs()
    found = {}
    for port in _connected():
        for address in cards.get(port.removeprefix("rdma_"), []):
            if address.family == socket.AF_INET and address.netmask:
                found[port] = str(ipaddress.IPv4Interface(f"{address.address}/{address.netmask}"))
    return found


def missing() -> str:
    """Why this Mac cannot use it. Empty: it can."""
    if "enabled" not in _ask("rdma_ctl", "status"):
        return OFF
    if not _connected():
        return NO_CABLE
    return "" if ready() else NO_ADDRESS


def road_to(link: MacLink) -> Road | None:
    """When both Macs allow it and have a port on the same cable. Its certificate is checked there before any use."""
    if not link.is_direct:
        return None
    mine = {ipaddress.IPv4Interface(address).network: port for port, address in ready().items()}
    for there, address in (link.place.get("rdma") or {}).items():
        other = ipaddress.IPv4Interface(address)
        if here := mine.get(other.network):
            return Road(here, there, str(other.ip))
    return None


def _connected() -> list[str]:
    return [port for port, state in _PORT.findall(_ask("ibv_devinfo")) if state == "ACTIVE"]


def _ask(program: str, *words: str) -> str:
    try:
        return subprocess.run([f"/usr/bin/{program}", *words], capture_output=True, text=True, timeout=3, check=False).stdout
    except (OSError, subprocess.SubprocessError):  # Before macOS 26.2.
        return ""
