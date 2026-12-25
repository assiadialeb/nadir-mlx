"""The images and sounds of a chat travel inside the request to the engine (MLX-237).

An engine opens whatever it is given. So the gateway gives it contents only: it never passes a place.
"""

from __future__ import annotations

import base64
import binascii
import ipaddress
import re
import socket
from collections.abc import Mapping
from typing import Any
from urllib.parse import urljoin, urlsplit

import anyio
import httpx
from starlette.concurrency import run_in_threadpool

from orchestrator.gateway.caller import current_caller
from orchestrator.gateway.protocol.request_checks import refuse
from orchestrator.gateway.router import IMAGE_FILES_PATH
from orchestrator.image_assets import image_owner, resolve_image_png_path

LARGEST_IMAGE = 20 * 1024 * 1024
MOST_WEB_IMAGES = 20
_SECONDS, _MOST_HOPS = 15, 4
_IMAGES = ("image_url", "input_image")
_VIDEOS = ("video", "video_url", "input_video")
_OWN_LINK = re.compile(rf"https?://[^/?#]+{IMAGE_FILES_PATH}/([a-f0-9]{{32}})")
_WHERE = "put the image in the request (data:image/png;base64,…), or give a public web address."


async def with_media_inside(chat: dict[str, Any], *, may_fetch: bool = True) -> dict[str, Any]:
    """The same chat, without any place to open. Raises a 400 for the others, and without ``may_fetch`` for any place."""
    messages = chat.get("messages")
    if not isinstance(messages, list):
        return chat
    downloads = _Downloads() if may_fetch else None
    return {**chat, "messages": [await _message(message, downloads) for message in messages]}


async def _message(message: Any, downloads: _Downloads | None) -> Any:
    if not isinstance(message, dict) or not isinstance(message.get("content"), list):
        return message
    return {**message, "content": [await _part(part, downloads) for part in message["content"]]}


async def _part(part: Any, downloads: _Downloads | None) -> Any:
    kind = part.get("type") if isinstance(part, dict) else None
    if kind in _IMAGES:
        value = part.get("image_url")
        address = value.get("url") if isinstance(value, dict) else value
        inside = await _image(address, downloads)
        return {**part, "image_url": {**value, "url": inside} if isinstance(value, dict) else inside}
    if kind == "input_audio":
        return {**part, "input_audio": _sound(part.get("input_audio"))}
    if kind in _VIDEOS:
        raise refuse("messages", "a video cannot be read. Send some of its images.")
    return part


async def _image(address: Any, downloads: _Downloads | None) -> str:
    if not isinstance(address, str):
        raise refuse("messages", _WHERE)
    if address.startswith("data:image/"):
        return address
    if downloads is None:
        raise refuse("messages", _WHERE)
    if own := _OWN_LINK.fullmatch(address):
        return await run_in_threadpool(_own_image, own[1])
    if address.startswith(("http://", "https://")):
        return await downloads.image(address)
    raise refuse("messages", _WHERE)


def _own_image(file_id: str) -> str:
    """An image that Nadir made. That of a person is for this person only."""
    path, owner = resolve_image_png_path(file_id), image_owner(file_id)
    if path is None or (owner and owner != str(current_caller().person_id)):
        raise refuse("messages", "this image does not exist, or no longer.")
    return _data("image/png", path.read_bytes())


def _sound(sound: Any) -> dict[str, Any]:
    data = sound.get("data") if isinstance(sound, dict) else None
    encoded = str(data or "").strip()
    if encoded.startswith("data:audio/"):
        encoded = encoded.partition(";base64,")[2]
    try:
        content = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        content = b""
    if not content:
        raise refuse("messages", "put the sound in the request, in base64.")
    # With its kind before it, the engine cannot take the content for a place.
    return {**sound, "data": _data("audio/wav", content)}


def _data(kind: str, content: bytes) -> str:
    return f"data:{kind};base64,{base64.b64encode(content).decode('ascii')}"


class _Downloads:
    """The images at a web address, for one request."""

    def __init__(self) -> None:
        self._count = 0

    async def image(self, address: str) -> str:
        self._count += 1
        if self._count > MOST_WEB_IMAGES:
            raise refuse("messages", f"{MOST_WEB_IMAGES} images at a web address at most.")
        try:
            with anyio.fail_after(_SECONDS):
                return await _download(address)
        except (OSError, TimeoutError, ValueError, httpx.HTTPError, httpx.InvalidURL) as error:
            # One answer for all: it must not help to explore a network.
            raise refuse("messages", f"the image at a web address could not be read: {_WHERE}") from error


async def _download(address: str) -> str:
    async with web_client() as client:
        for _hop in range(_MOST_HOPS):
            url, extra = await _checked(address)
            async with client.stream("GET", url, **extra) as response:
                if response.is_redirect:
                    address = urljoin(address, response.headers["location"])
                    continue
                kind = response.headers.get("content-type", "").partition(";")[0].strip().lower()
                if response.status_code != 200 or not re.fullmatch(r"image/[a-z0-9.+-]+", kind):
                    raise ValueError("Not an image.")
                content = bytearray()
                async for piece in response.aiter_bytes():
                    content += piece
                    if len(content) > LARGEST_IMAGE:
                        raise ValueError("Too large.")
                return _data(kind, bytes(content))
    raise ValueError("Too many redirections.")


def web_client() -> httpx.AsyncClient:
    """Without the proxies of the Mac: they would choose the address themselves."""
    return httpx.AsyncClient(timeout=_SECONDS, trust_env=False, follow_redirects=False)


async def _checked(address: str) -> tuple[httpx.URL, Mapping[str, Any]]:
    """The address with the number that was checked in place of the name, so that it cannot change in between."""
    parts = urlsplit(address)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        raise ValueError("Not a web address.")
    found = await anyio.getaddrinfo(parts.hostname, parts.port or parts.scheme, type=socket.SOCK_STREAM)
    numbers = [str(place[0]) for *_kind, place in found]
    if not numbers or not all(is_public(number) for number in numbers):
        raise ValueError("Not a public address.")
    url = httpx.URL(address)
    return url.copy_with(host=numbers[0]), {
        "headers": {"Host": url.netloc.decode("ascii")}, "extensions": {"sni_hostname": url.raw_host.decode("ascii")},
    }


def is_public(number: str) -> bool:
    ip = ipaddress.ip_address(number)
    if isinstance(ip, ipaddress.IPv6Address):
        # An address of the old kind can hide in a new one.
        inside = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if inside is None and ip in _NAT64:
            inside = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if inside is not None:
            return is_public(str(inside))
    return ip.is_global and not ip.is_multicast


_NAT64 = ipaddress.IPv6Network("64:ff9b::/96")
