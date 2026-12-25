"""The sign-in to an MCP server that has its own page for it, with OAuth 2 (MLX-253).

The library does the first exchange, while the user is on the page of the server. Nadir then renews
the access by itself: what the library keeps in memory would not serve the other processes.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from urllib.parse import parse_qs, quote, urljoin, urlsplit

import anyio
import httpx
from mcp.client.auth import OAuthClientProvider
from mcp.client.auth.utils import issuers_match
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken
from mcp.shared.auth_utils import calculate_token_expiry
from mcp.types import Tool
from pydantic import AnyUrl, ValidationError

from orchestrator import mcp_link
from orchestrator.mcp_link import LinkError, SignInNeeded

# Time for the user to sign in, and for the server to give its page.
_SIGN_IN_SECONDS, _PAGE_SECONDS = 600, 25
_RENEW_SECONDS = 15
# Renewed a little early: the clocks of two computers differ.
_EARLY_SECONDS = 60
_FAILED = "The sign-in did not work. Try again."


@dataclass(frozen=True)
class Access:
    """What opens a server for Nadir. It is only kept in the Keychain."""

    client_id: str
    client_secret: str = field(default="", repr=False)
    # How Nadir shows the secret of its client: "none", "client_secret_basic" or "client_secret_post".
    method: str = "none"
    # The user gave the client: it is kept after Sign Out.
    is_given: bool = False
    renew_at: str = ""
    resource: str = ""
    token: str = field(default="", repr=False)
    refresh: str = field(default="", repr=False)
    until: float | None = None

    @property
    def is_valid(self) -> bool:
        return bool(self.token) and (self.until is None or time.time() < self.until - _EARLY_SECONDS)

    def signed_out(self) -> Access:
        return replace(self, token="", refresh="", until=None)


def renewed(access: Access) -> Access:
    """The same access, for some more time.

    Raises:
        SignInNeeded: the user has to sign in again.
        LinkError: no answer. The access can still be good later.
    """
    if not access.refresh:
        raise SignInNeeded("Sign in again.")
    data = {"grant_type": "refresh_token", "refresh_token": access.refresh, "client_id": access.client_id}
    if access.resource:
        data["resource"] = access.resource
    if access.method == "client_secret_post":
        data["client_secret"] = access.client_secret
    is_basic = access.method == "client_secret_basic"
    auth = httpx.BasicAuth(quote(access.client_id, safe=""), quote(access.client_secret, safe="")) if is_basic else None
    try:
        answer = httpx.post(
            access.renew_at, data=data, auth=auth, headers={"Accept": "application/json"}, timeout=_RENEW_SECONDS,
        )
    except httpx.HTTPError as error:
        raise LinkError("The server that gives the access does not answer. Try again later.") from error
    if answer.status_code == 429 or answer.status_code >= 500:
        raise LinkError("The server that gives the access has a problem. Try again later.")
    try:
        token = OAuthToken.model_validate_json(answer.content if answer.status_code == 200 else b"")
    except ValidationError:
        raise SignInNeeded("Sign in again.") from None
    return _with_token(access, token)


def _with_token(access: Access, token: OAuthToken) -> Access:
    return replace(
        access, token=token.access_token, refresh=token.refresh_token or access.refresh,
        until=calculate_token_expiry(token.expires_in),
    )


# --- The first exchange ---


class _Client:
    """The storage that the library asks for: only the client, for the time of a sign-in."""

    def __init__(self, given: OAuthClientInformationFull | None) -> None:
        self._given = given

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return self._given

    async def get_tokens(self) -> None:
        return None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        """Nadir reads it at the end."""

    async def set_tokens(self, tokens: OAuthToken) -> None:
        """Nadir reads them at the end."""


class SignIn:
    """One sign-in, from the page of the server to the list of its tools."""

    def __init__(
        self, address: str, back_to: str, client: Access | None, done: Callable[[Access, list[Tool]], None],
    ) -> None:
        self.page = ""
        self.error = _FAILED
        self.is_over = self.is_stopped = False
        self._address, self._given, self._done = address, client, done
        self._has_page = threading.Event()
        self._state = self._code = ""
        about = OAuthClientMetadata(client_name="Nadir-MLX", redirect_uris=[AnyUrl(back_to)])
        known = client and OAuthClientInformationFull(
            client_id=client.client_id, client_secret=client.client_secret or None, redirect_uris=[AnyUrl(back_to)],
        )
        self._provider = OAuthClientProvider(address, about, _Client(known), self._show, self._wait_for_the_user)

    @property
    def host(self) -> str:
        return urlsplit(self.page).hostname or ""

    def start(self) -> None:
        """
        Raises:
            LinkError: there is no page, with the reason for the user.
        """
        threading.Thread(target=self._run, daemon=True).start()
        self._has_page.wait(_PAGE_SECONDS)
        if not self.page:
            self.is_stopped = True
            raise LinkError(self.error if self.is_over else "The server did not give its sign-in page.")

    def _run(self) -> None:
        try:
            tools = mcp_link.list_tools(self._address, (), {}, auth=self._provider, seconds=_SIGN_IN_SECONDS)
            if not self.is_stopped:
                self._done(self._access(), tools)
                self.error = ""
        except (LinkError, ValueError) as error:
            self.error = str(error)
        finally:
            self.is_over = True
            self._has_page.set()

    async def _show(self, page: str) -> None:
        mcp_link.check_next(self._address, page)
        self._state = parse_qs(urlsplit(page).query)["state"][0]
        client = self._provider.context.client_info
        client.token_endpoint_auth_method = self._method(client)
        self.page = page
        self._has_page.set()

    def _method(self, client: OAuthClientInformationFull) -> str:
        """How to show the secret, when the server did not say it with the client."""
        if not client.client_secret:
            return "none"
        if client.token_endpoint_auth_method in ("client_secret_basic", "client_secret_post"):
            return client.token_endpoint_auth_method
        about = self._provider.context.oauth_metadata
        accepted = (about and about.token_endpoint_auth_methods_supported) or []
        return "client_secret_post" if "client_secret_post" in accepted else "client_secret_basic"

    async def _wait_for_the_user(self) -> tuple[str, str]:
        while not self._code:
            if self.is_stopped:
                raise LinkError("The sign-in was stopped, or refused on the page of the server.")
            await anyio.sleep(0.1)
        return self._code, self._state

    def is_for(self, state: str) -> bool:
        return bool(self._state) and not self._code and not self.is_over and secrets.compare_digest(state.encode(), self._state.encode())

    def answer(self, code: str, issuer: str) -> bool:
        """What the page of the server gave. False: the user or Nadir refused.

        ``issuer`` says which server answers, when it does: a dishonest one could send the user to the page of another.
        """
        about = self._provider.context.oauth_metadata
        is_expected = not issuer or about is None or issuers_match(issuer, str(about.issuer))
        if not code or not is_expected:
            self.is_stopped = True
            return False
        self._code = code
        return True

    def _access(self) -> Access:
        context = self._provider.context
        client, about = context.client_info, context.oauth_metadata
        access = Access(
            client_id=client.client_id or "", client_secret=client.client_secret or "",
            method=client.token_endpoint_auth_method or "none", is_given=self._given is not None,
            renew_at=str(about.token_endpoint) if about else urljoin(self._address, "/token"),
            resource=context.get_resource_url() if context.should_include_resource_param(context.protocol_version) else "",
        )
        return _with_token(access, context.current_tokens)


# --- Those that wait for the user, by the name of their server ---

_sign_ins: dict[str, SignIn] = {}


def begin(name: str, sign_in: SignIn) -> None:
    """Same error as ``SignIn.start``."""
    stop(name)
    sign_in.start()
    _sign_ins[name] = sign_in


def stop(name: str) -> None:
    if sign_in := _sign_ins.pop(name, None):
        sign_in.is_stopped = True


def waiting() -> dict[str, SignIn]:
    return {name: sign_in for name, sign_in in list(_sign_ins.items()) if not sign_in.is_over}


def take_finished() -> dict[str, str]:
    """The reason of each failure, empty after a success. Given once."""
    over = [name for name, sign_in in list(_sign_ins.items()) if sign_in.is_over]
    return {name: _sign_ins.pop(name).error for name in over}


def answer(state: str, code: str, issuer: str) -> bool:
    """The user comes back from the page of a server."""
    sign_in = next((item for item in waiting().values() if item.is_for(state)), None)
    return sign_in is not None and sign_in.answer(code, issuer)


# --- The log ---

# The library writes what the servers answer.
logging.getLogger("mcp.client.auth").setLevel(logging.CRITICAL + 1)


def _without_code(record: logging.LogRecord) -> bool:
    """The address of the return holds a code: the log of the pages does not keep it."""
    if isinstance(record.args, tuple):
        record.args = tuple(
            part.partition("?")[0] if isinstance(part, str) and "/tools/signed-in/?" in part else part
            for part in record.args
        )
    return True


logging.getLogger("django.server").addFilter(_without_code)
