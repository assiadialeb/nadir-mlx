"""The links of this Nadir with other Macs (MLX-225)."""

from __future__ import annotations

import ipaddress
import re
import socket
import subprocess
from functools import lru_cache
from typing import Any

import httpx
import psutil
from django.db.models import QuerySet

from mlx_orchestrator.version import nadir_version
from orchestrator.macs.identity import LinkError, tls
from orchestrator.models import MacLink

# It changes only when the messages between two Macs change: two versions of Nadir with the same number work together.
PROTOCOL = 1
_LONGEST_NAME = 60
_SECONDS = 3.0
_MOST_ADDRESSES = 16
_LOCAL_NAME = re.compile(r"[A-Za-z0-9-]{1,63}\.local")


def main_link() -> MacLink | None:
    """The link to the main Nadir, when this Mac is a helper."""
    return MacLink.objects.filter(role=MacLink.MAIN).first()


def helpers() -> QuerySet[MacLink]:
    return MacLink.objects.filter(role=MacLink.HELPER)


def about_me() -> dict[str, Any]:
    return {"protocol": PROTOCOL, "version": nadir_version(), "name": clean_name(socket.gethostname().removesuffix(".local"))}


def my_addresses() -> list[str]:
    """Where the main Mac can find this one: its networks, cables included, and its local name for a new cable."""
    found = {address.address for card in psutil.net_if_addrs().values() for address in card if address.family == socket.AF_INET}
    return clean_addresses([*sorted(found), _local_name()])


@lru_cache(maxsize=1)
def _local_name() -> str:
    try:
        said = subprocess.run(["/usr/sbin/scutil", "--get", "LocalHostName"], capture_output=True, text=True, timeout=2, check=True)
    except (OSError, subprocess.SubprocessError):
        return ""
    return f"{said.stdout.strip()}.local"


def clean_addresses(given: object) -> list[str]:
    """Those that another Mac gives. Its certificate is checked at each one, so a wrong address is only useless."""
    texts = [text for text in given if isinstance(text, str)] if isinstance(given, list) else []
    return [text for text in texts if _is_address(text)][:_MOST_ADDRESSES]


def _is_address(text: str) -> bool:
    try:
        address = ipaddress.IPv4Address(text)
    except ValueError:
        return bool(_LOCAL_NAME.fullmatch(text))
    return not (address.is_loopback or address.is_unspecified or address.is_multicast)


def clean_name(name: object) -> str:
    """A name that another Mac gives."""
    return "".join(letter for letter in str(name or "") if letter.isprintable()).strip()[:_LONGEST_NAME] or "Mac"


def check_version(about: dict[str, Any]) -> None:
    """
    Raises:
        LinkError: the two versions of Nadir do not speak the same language.
    """
    theirs = about.get("protocol")
    if theirs == PROTOCOL:
        return
    name, version = clean_name(about.get("name")), clean_name(about.get("version"))
    if isinstance(theirs, int) and theirs > PROTOCOL:
        raise LinkError(f"Update Nadir on this Mac: {name} has a newer version ({version}).")
    raise LinkError(f"Update Nadir on {name}: its version ({version}) is too old for this Mac.")


def base_url(address: str, port: int) -> str:
    return f"https://[{address}]:{port}" if ":" in address else f"https://{address}:{port}"


def client(link: MacLink) -> httpx.Client:
    """To speak to a linked Mac. It refuses every other one, whatever its address."""
    return httpx.Client(
        base_url=base_url(link.address, link.port), verify=tls(is_server=False, peer=link.certificate),
        timeout=_SECONDS, trust_env=False,
    )


def read_state(link: MacLink) -> dict[str, Any]:
    """What a helper says of itself.

    Raises:
        LinkError: with the reason for the user.
    """
    try:
        with client(link) as helper:
            state = helper.get("/state").raise_for_status().json()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
        raise LinkError("It does not answer. It may be off, or it ended the link.") from error
    if not isinstance(state, dict):
        raise LinkError("Its answer cannot be read.")
    check_version(state)
    return state


def end(link: MacLink) -> None:
    """Nothing goes through this link from now on. A helper is told, if it answers."""
    link_was = MacLink(role=link.role, address=link.address, port=link.port, certificate=link.certificate)
    link.delete()
    if link_was.role == MacLink.HELPER:
        say_goodbye(link_was)


def say_goodbye(link: MacLink) -> None:
    try:
        with client(link) as helper:
            helper.delete("/link")
    except (httpx.HTTPError, httpx.InvalidURL, LinkError):
        pass  # Off, or already gone: it is not used any more anyway.
