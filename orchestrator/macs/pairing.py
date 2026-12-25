"""Link two Macs with a code (MLX-225, ADR 010 part 3).

The main Mac shows a code and listens for a few minutes. The code is never sent: each side proves that it knows it,
and the proof covers the certificates of both. A computer in the middle has another certificate.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import logging
import secrets
import socket
import ssl
import threading
import time
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import httpx
import uvicorn
from django.conf import settings
from django.utils import timezone
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from orchestrator.macs import links
from orchestrator.macs.identity import LinkError, checked_certificate, fingerprint, own_certificate, tls
from orchestrator.models import MacLink

logger = logging.getLogger(__name__)

CODE_BYTES = 10
OPEN_SECONDS = 300
MOST_TRIES = 5
_SECONDS = 10.0
_LONGEST_MESSAGE = 16_384
_REFUSED = "The other Mac refused. Check the code, or ask for a new one: a code works once, for a few minutes."


def written(code: bytes) -> str:
    text = base64.b32encode(code).decode("ascii")
    return "-".join(text[start:start + 4] for start in range(0, len(text), 4))


def read_code(text: str) -> bytes:
    letters = "".join(letter for letter in text.upper() if letter.isalnum()).translate(str.maketrans("018", "OIB"))
    try:
        code = base64.b32decode(letters)
    except (binascii.Error, ValueError):
        code = b""
    if len(code) != CODE_BYTES:
        raise LinkError("The code has 16 letters and digits. Copy it from the main Mac.")
    return code


def proof(code: bytes, side: str, main: str, helper: str, *nonces: str) -> str:
    """That ``side`` knows the code, for these two certificates only."""
    said = json.dumps([side, fingerprint(main).hex(), fingerprint(helper).hex(), *nonces])
    return hmac.new(code, said.encode(), "sha256").hexdigest()


# --- On the main Mac ---


class Invitation:
    """A code, and the door that is open for it. It is only in the memory of this program."""

    def __init__(self) -> None:
        self._code = secrets.token_bytes(CODE_BYTES)
        self._nonce = secrets.token_hex(16)
        self._certificate = own_certificate()
        self._closes_at = time.monotonic() + OPEN_SECONDS
        self._tries = MOST_TRIES
        self._lock = threading.Lock()
        self.until: datetime = timezone.now() + timedelta(seconds=OPEN_SECONDS)
        # The Mac that knows the code. The administrator has not accepted it yet.
        self.candidate: MacLink | None = None
        self._server = uvicorn.Server(uvicorn.Config(
            Starlette(routes=[
                Route("/link", self._about, methods=["GET"]), Route("/link", self._answer, methods=["POST"]),
            ]),
            log_config=None, access_log=False, lifespan="off", server_header=False, limit_concurrency=20,
            timeout_graceful_shutdown=2, ssl_context_factory=lambda *_: tls(is_server=True),
        ))

    @property
    def code(self) -> str:
        """Empty when it does not work any more."""
        return written(self._code) if self._is_open() else ""

    def _is_open(self) -> bool:
        return self.candidate is None and self._tries > 0 and time.monotonic() < self._closes_at

    def open(self) -> None:
        try:
            door = socket.create_server(("0.0.0.0", settings.NADIR_LINK_PORT))
        except OSError as error:
            raise LinkError(f"Another program of this Mac uses the port {settings.NADIR_LINK_PORT}.") from error
        threading.Thread(target=self._server.run, args=([door],), name="nadir-link-code", daemon=True).start()
        timer = threading.Timer(OPEN_SECONDS, self.close)
        timer.daemon = True
        timer.start()

    def close(self) -> None:
        with self._lock:
            self._tries = 0
        self._server.should_exit = True

    async def _about(self, _request: Request) -> Response:
        return JSONResponse({**links.about_me(), "nonce": self._nonce})

    async def _answer(self, request: Request) -> Response:
        message = bytearray()
        async for piece in request.stream():
            message += piece
            if len(message) > _LONGEST_MESSAGE:
                break
        try:
            found = self._try(json.loads(message), request.client.host if request.client else "")
        except (ValueError, KeyError, TypeError, AttributeError):
            found = self._refuse()
        # The same answer for all the refusals.
        return JSONResponse(found) if found else JSONResponse({"error": "refused"}, status_code=403)

    def _try(self, sent: dict[str, Any], address: str) -> dict[str, str] | None:
        certificate, nonce, port = checked_certificate(sent["certificate"]), str(sent["nonce"]), int(sent["port"])
        nonces = (self._nonce, nonce)
        if not 0 < port < 65536:
            raise ValueError("Not a port.")
        with self._lock:
            expected = proof(self._code, "helper", self._certificate, certificate, *nonces)
            if self._is_open() and hmac.compare_digest(expected.encode(), str(sent["proof"]).encode()):
                self.candidate = MacLink(
                    role=MacLink.HELPER, name=links.clean_name(sent["name"]), address=address, port=port, certificate=certificate,
                )
        if self.candidate is None or self.candidate.certificate != certificate:
            return self._refuse()
        self._server.should_exit = True
        return {"proof": proof(self._code, "main", self._certificate, certificate, *nonces)}

    def _refuse(self) -> None:
        with self._lock:
            self._tries -= 1
        logger.warning("A Mac tried to link with a wrong code.")
        if self._tries <= 0:
            self._server.should_exit = True


class _Desk:
    invitation: Invitation | None = None


def invitation() -> Invitation | None:
    """The one that waits: for a Mac, or for the administrator."""
    current = _Desk.invitation
    return current if current and (current.code or current.candidate) else None


def invite() -> None:
    """Show a new code. The former one stops working."""
    if links.main_link():
        raise LinkError("This Mac already helps another one. End this link first.")
    forget_invitation()
    new = Invitation()
    new.open()
    _Desk.invitation = new


def forget_invitation() -> None:
    """Close the door. A Mac that was waiting is refused."""
    former, _Desk.invitation = _Desk.invitation, None
    if former:
        former.close()
        if former.candidate:
            links.say_goodbye(former.candidate)


def accept() -> MacLink:
    current = _Desk.invitation
    if current is None or current.candidate is None:
        raise LinkError("No Mac is waiting. Ask for a new code.")
    link, _Desk.invitation = current.candidate, None
    links.helpers().filter(certificate=link.certificate).delete()  # The same Mac, linked again.
    link.save()
    return link


# --- On the Mac that helps ---


def join(typed_address: str, typed_code: str) -> MacLink:
    """Become a helper of the Mac that shows this code.

    Raises:
        LinkError: with the reason for the user.
    """
    if links.main_link() or links.helpers().exists():
        raise LinkError("This Mac is already linked. End its links first.")
    code, (address, port) = read_code(typed_code), _place(typed_address)
    mine, nonce = own_certificate(), secrets.token_hex(16)
    try:
        theirs = checked_certificate(ssl.get_server_certificate((address, port), timeout=_SECONDS))
        # From here, only the owner of this certificate can answer. The proofs say if it is the main Mac.
        with httpx.Client(
            base_url=links.base_url(address, port), verify=tls(is_server=False, peer=theirs), timeout=_SECONDS, trust_env=False,
        ) as main:
            about = main.get("/link").raise_for_status().json()
            links.check_version(about)
            nonces = (str(about["nonce"]), nonce)
            answer = main.post("/link", json={
                **links.about_me(), "certificate": mine, "nonce": nonce, "port": settings.NADIR_LINK_PORT,
                "proof": proof(code, "helper", theirs, mine, *nonces),
            })
            received = str(answer.json().get("proof", ""))
    except (OSError, httpx.HTTPError, httpx.InvalidURL) as error:
        raise LinkError("The other Mac does not answer. Show a code on it first, then check its address.") from error
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise LinkError("The program at this address is not Nadir.") from error
    if not hmac.compare_digest(received.encode(), proof(code, "main", theirs, mine, *nonces).encode()):
        raise LinkError(_REFUSED)
    return MacLink.objects.create(
        role=MacLink.MAIN, name=links.clean_name(about.get("name")), address=address, port=port, certificate=theirs,
    )


def _place(typed: str) -> tuple[str, int]:
    try:
        parts = urlsplit(f"//{typed.strip()}")
        address, port = parts.hostname, parts.port or settings.NADIR_LINK_PORT
    except ValueError:
        address = None
    if not address or parts.path or parts.query or parts.username:
        raise LinkError("Write the address of the main Mac, for example 192.168.1.20.")
    return address, port
