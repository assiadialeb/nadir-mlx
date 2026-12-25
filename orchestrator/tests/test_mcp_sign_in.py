"""The sign-in to an MCP server on its own page (MLX-253). The service is a real one, on this Mac."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import parse_qs, parse_qsl, urlsplit

import httpx
import pytest
from django.test import Client
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from orchestrator import mcp_link, mcp_servers, mcp_sign_in, secret_store
from orchestrator.tests.test_mcp_servers import PAGE, add, home, keep, keychain, page, served

__all__ = ["home", "keychain", "page"]
pytestmark = [pytest.mark.ticket("MLX-253"), pytest.mark.django_db(transaction=True)]

BACK = "http://127.0.0.1/tools/signed-in/"  # The library leaves out the usual port.


class Service:
    """A server with a sign-in page: what it accepts can be changed by a test."""

    def __init__(self) -> None:
        self.takes_new_apps, self.methods = True, ["none"]
        self.seconds: int | None = 3600
        self.problem = 0
        self.secret = ""
        self.codes: dict[str, str] = {}
        self.good, self.renewals = {"access": "", "refresh": ""}, 0
        self.asked: list[dict[str, str]] = []
        self.origin = ""
        notes = FastMCP("cloud notes")
        notes.tool(name="read_note")(lambda name: f"note {name} {self.good['access']}")
        self._tools = notes.streamable_http_app()
        self._pages = Starlette(routes=[
            Route("/.well-known/oauth-protected-resource/mcp", self.about_resource),
            Route("/.well-known/oauth-authorization-server", self.about_sign_in),
            Route("/register", self.register, methods=["POST"]),
            Route("/token", self.token, methods=["POST"]),
        ])

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http" and scope["path"] != "/mcp":
            return await self._pages(scope, receive, send)
        if scope["type"] == "http" and (b"authorization", f"Bearer {self.good['access']}".encode()) not in scope["headers"]:
            return await JSONResponse({}, 401)(scope, receive, send)
        return await self._tools(scope, receive, send)

    async def about_resource(self, _request) -> JSONResponse:
        return JSONResponse({"resource": f"{self.origin}/mcp", "authorization_servers": [self.origin]})

    async def about_sign_in(self, _request) -> JSONResponse:
        return JSONResponse({
            "issuer": self.origin, "authorization_endpoint": f"{self.origin}/page", "token_endpoint": f"{self.origin}/token",
            "token_endpoint_auth_methods_supported": self.methods, "response_types_supported": ["code"],
            **({"registration_endpoint": f"{self.origin}/register"} if self.takes_new_apps else {}),
        })

    async def register(self, request) -> JSONResponse:
        if not self.takes_new_apps:
            return JSONResponse({"error": "no"}, 403)
        return JSONResponse({**await request.json(), "client_id": "new-app"}, 201)

    async def token(self, request) -> JSONResponse:
        form = dict(parse_qsl((await request.body()).decode()))
        self.asked.append({**form, "basic": request.headers.get("authorization", "")})
        if self.problem:
            return JSONResponse({}, self.problem)
        if form["grant_type"] == "authorization_code":
            proof = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).decode().rstrip("=")
            is_right = self.codes.pop(form["code"], None) == proof
        else:
            is_right = form["refresh_token"] == self.good["refresh"]
            self.renewals += 1
        if not is_right:
            return JSONResponse({"error": "invalid_grant"}, 400)
        # A long one, as many services give. The former ones no longer work.
        number = len(self.asked)
        self.good = {"access": f"access-{number}-" + "a" * 4000, "refresh": f"refresh-{number}"}
        return JSONResponse({
            "access_token": self.good["access"], "refresh_token": self.good["refresh"], "token_type": "bearer",
            **({"expires_in": self.seconds} if self.seconds else {}),
        })

    def user_accepts(self, shown: str) -> dict[str, str]:
        """What the page of the service sends to the return address."""
        asked = {name: values[0] for name, values in parse_qs(urlsplit(shown).query).items()}
        assert asked["redirect_uri"] == BACK
        self.codes["code-1"] = asked["code_challenge"]
        return {"code": "code-1", "state": asked["state"], "iss": self.origin}


@pytest.fixture
def service() -> Iterator[Service]:
    service = Service()
    with served(service) as service.origin:
        yield service
        for name in list(mcp_sign_in.waiting()):
            mcp_sign_in.stop(name)


def wait_until_over() -> None:
    end = time.monotonic() + 10
    while mcp_sign_in.waiting() and time.monotonic() < end:
        time.sleep(0.02)
    assert not mcp_sign_in.waiting()


def sign_in(page, service, **fields) -> str:
    """The Tools page, after the user signed in with another browser."""
    assert add(page, follow=False, address=f"{service.origin}/mcp", **fields).url == "/tools/?open=notes"
    (waiting,) = mcp_sign_in.waiting().values()
    assert Client().get("/tools/signed-in/", service.user_accepts(waiting.page)).status_code == 200
    wait_until_over()
    return page.get(PAGE).content.decode()


def read_note() -> tuple[str, bool]:
    return mcp_servers.run_tool(mcp_servers.get_server("notes"), "read_note", {"name": "x"})


@pytest.mark.ac("MLX-253:AC1")
@pytest.mark.ac("MLX-253:AC4")
def test_the_user_signs_in_then_nadir_connects(page, service, keychain, home, caplog) -> None:
    caplog.set_level(logging.INFO)  # The service of this test writes in the same log, with more details.
    html = add(page, address=f"{service.origin}/mcp").content.decode()
    assert "waits for you to sign in on" in html
    assert "127.0.0.1" in html
    assert mcp_servers.all_servers() == []
    assert page.get("/tools/sign-ins/").json() == {"waiting": ["notes"]}
    (waiting,) = mcp_sign_in.waiting().values()
    answer = service.user_accepts(waiting.page)
    assert "You can close this page" in Client().get("/tools/signed-in/", answer).content.decode()
    wait_until_over()
    html = page.get(PAGE).content.decode()
    assert "notes is connected. Choose the tools" in html
    assert "signed in" in html
    server = mcp_servers.get_server("notes")
    assert ([tool.name for tool in server.tools], server.allowed) == (["read_note"], ())
    # A model does not see the access, even when the server repeats it.
    assert read_note() == ("note x •••", False)
    kept = "".join(keychain.items.values())
    assert service.good["access"] in kept
    assert max(map(len, keychain.items.values())) <= 1500
    everywhere = html + caplog.text + "".join(file.read_text() for file in home.rglob("*") if file.is_file())
    for secret in (*service.good.values(), "code-1"):
        assert secret not in everywhere


@pytest.mark.ac("MLX-253:AC1")
def test_only_the_right_answer_is_accepted(page, service) -> None:
    add(page, address=f"{service.origin}/mcp")
    (waiting,) = mcp_sign_in.waiting().values()
    answer = service.user_accepts(waiting.page)
    for wrong in ({}, {**answer, "state": "other"}, {**answer, "state": "é"}):
        assert Client().get("/tools/signed-in/", wrong).status_code == 400
        assert mcp_sign_in.waiting()
    # The answer of another service, then the same address again.
    assert Client().get("/tools/signed-in/", {**answer, "iss": "https://other.example"}).status_code == 400
    wait_until_over()
    assert Client().get("/tools/signed-in/", answer).status_code == 400
    assert "stopped, or refused" in page.get(PAGE).content.decode()
    assert mcp_servers.all_servers() == []


@pytest.mark.ac("MLX-253:AC1")
def test_a_sign_in_can_be_stopped(page, service) -> None:
    add(page, address=f"{service.origin}/mcp")
    assert "waits for you" not in page.post(f"{PAGE}notes/sign-in/stop/", follow=True).content.decode()
    assert page.get("/tools/sign-ins/").json() == {"waiting": []}


@pytest.mark.ac("MLX-253:AC2")
@pytest.mark.parametrize("ends", ["soon", "without a word"])
def test_the_access_is_renewed_without_the_user(page, service, ends) -> None:
    service.seconds = 30 if ends == "soon" else None
    sign_in(page, service)
    first = service.good["access"]
    service.seconds = 3600
    if ends == "without a word":
        assert read_note()[0] == "note x •••"
        assert service.renewals == 0
        service.good["access"] = "none"
    assert read_note()[0] == "note x •••"
    assert (service.renewals, service.good["access"] != first) == (1, True)
    assert service.asked[-1]["resource"] == f"{service.origin}/mcp"
    assert read_note()[0] == "note x •••"
    assert service.renewals == 1


@pytest.mark.ac("MLX-253:AC2")
def test_requests_at_the_same_time_renew_once(page, service) -> None:
    service.seconds = 30
    sign_in(page, service)
    service.seconds = 3600
    with ThreadPoolExecutor(4) as pool:
        texts = [text for text, _failed in pool.map(lambda _number: read_note(), range(4))]
    assert texts == ["note x •••"] * 4
    assert service.renewals == 1


@pytest.mark.ac("MLX-253:AC2")
def test_a_refused_renewal_asks_to_sign_in_again(page, service) -> None:
    sign_in(page, service)
    page.post(f"{PAGE}notes/allow/", {"tool": "read_note"})
    service.good = {"access": "none", "refresh": "none"}
    with pytest.raises(mcp_servers.ServerError, match="asks to sign in again"):
        read_note()
    assert not mcp_servers.get_server("notes").is_ready
    html = page.get(PAGE).content.decode()
    assert "Signed out: no model can use it" in html
    assert "/tools/notes/sign-in/" in html
    assert page.post(f"{PAGE}notes/sign-in/").url == "/tools/?open=notes"
    (waiting,) = mcp_sign_in.waiting().values()
    Client().get("/tools/signed-in/", service.user_accepts(waiting.page))
    wait_until_over()
    # The tools that were allowed still are.
    assert mcp_servers.get_server("notes").is_ready
    assert read_note()[0] == "note x •••"


@pytest.mark.ac("MLX-253:AC2")
def test_a_service_that_has_a_problem_does_not_sign_the_user_out(page, service, monkeypatch) -> None:
    service.seconds = 30
    sign_in(page, service)
    service.problem = 503
    with pytest.raises(mcp_servers.ServerError, match="has a problem"):
        read_note()

    def cut(*_all, **_more):
        raise httpx.ConnectError("no")

    monkeypatch.setattr(mcp_sign_in.httpx, "post", cut)
    with pytest.raises(mcp_servers.ServerError, match="does not answer"):
        read_note()
    assert not mcp_servers.get_server("notes").is_signed_out


@pytest.mark.ac("MLX-253:AC3")
@pytest.mark.parametrize("method", ["client_secret_post", "client_secret_basic"])
def test_a_client_given_by_the_user(page, service, keychain, method) -> None:
    service.takes_new_apps, service.methods = False, [method]
    html = add(page, address=f"{service.origin}/mcp").content.decode()
    assert "a client ID that you create on its site" in html
    assert "http://127.0.0.1:80/tools/signed-in/" in html
    service.seconds = 30
    sign_in(page, service, client_id="my app", client_secret="my secret")
    read_note()
    basic = "Basic " + base64.b64encode(b"my%20app:my%20secret").decode()
    for asked in service.asked[-2:]:
        assert (asked.get("client_secret"), asked["basic"]) == (("my secret", "") if method.endswith("post") else (None, basic))
    # Sign Out keeps the client, and nothing else.
    page.post(f"{PAGE}notes/sign-out/")
    kept = json.loads("".join(keychain.items.values()))
    assert (kept["client_id"], kept["client_secret"], kept["token"], kept["refresh"]) == ("my app", "my secret", "", "")
    page.post(f"{PAGE}notes/sign-in/")
    (waiting,) = mcp_sign_in.waiting().values()
    assert "client_id=my+app" in waiting.page


@pytest.mark.ac("MLX-253:AC5")
def test_sign_out_forgets_the_access(page, service, keychain) -> None:
    sign_in(page, service)
    assert keychain.items
    assert "You are signed out of notes." in page.post(f"{PAGE}notes/sign-out/", follow=True).content.decode()
    assert keychain.items == {}
    with pytest.raises(mcp_servers.ServerError, match="asks to sign in again"):
        read_note()
    page.post(f"{PAGE}notes/remove/")
    assert mcp_servers.all_servers() == []


def test_a_server_with_a_key_has_no_sign_in(page) -> None:
    keep()
    for action in ("sign-in", "sign-out"):
        assert "notes" in page.post(f"{PAGE}notes/{action}/", follow=True).content.decode()
        assert "no longer there" in page.post(f"{PAGE}gone/{action}/", follow=True).content.decode()
    assert mcp_sign_in.waiting() == {}
    html = add(page, address="https://example.com/mcp", client_id="x").content.decode()
    assert "already a server named notes" in html


@pytest.mark.ac("MLX-253:AC4")
def test_a_far_server_cannot_send_nadir_into_the_local_network() -> None:
    far = "https://mcp.example.com/mcp"
    mcp_link.check_next(far, "https://login.example.org/token")
    mcp_link.check_next("http://127.0.0.1:9/mcp", "http://127.0.0.1:9/token")
    for wrong in ("https://192.168.1.1/admin", "https://localhost/x", "http://login.example.org/token", "javascript:alert(1)"):
        with pytest.raises(mcp_link.LinkError, match="not safe"):
            mcp_link.check_next(far, wrong)


@pytest.mark.ac("MLX-253:AC4")
def test_the_code_of_the_return_is_not_in_the_log() -> None:
    record = SimpleNamespace(args=("GET /tools/signed-in/?code=abc&state=def HTTP/1.1", "200", "10"))
    assert mcp_sign_in._without_code(record)
    assert "abc" not in str(record.args)
    assert mcp_sign_in._without_code(SimpleNamespace(args={}))


@pytest.mark.parametrize("size", [1500, 1501, 4000])
def test_a_long_secret_is_kept_in_parts(home, keychain, size) -> None:
    value = "ab" * (size // 2) + "c" * (size % 2)
    secret_store.store_secret("LONG", value)
    secret_store._cache.clear()
    assert secret_store.secret_value("LONG") == value
    assert len(keychain.items) == (size + 1499) // 1500
    secret_store.remove_secret("LONG")
    assert keychain.items == {}
