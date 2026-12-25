"""The desktop app opens the dashboard without an account (MLX-154)."""

from __future__ import annotations

import hashlib
import os
import re

import pytest
from django.contrib.auth import get_user_model
from django.contrib.sessions.models import Session
from django.test import Client
from django.urls import get_resolver

from orchestrator import app_access
from orchestrator.app_access import APP_SECRET_HASH_ENV
from orchestrator.tests.test_serve_command import _patched_serve_runtime

pytestmark = [pytest.mark.ticket("MLX-154"), pytest.mark.django_db]

SECRET = "app-secret-for-tests"
HASH = hashlib.sha256(SECRET.encode()).hexdigest()
CSRF = "a" * 32


@pytest.fixture(autouse=True)
def _no_link_left(monkeypatch):
    monkeypatch.setattr(app_access, "_links", {})


@pytest.fixture
def app_mode(settings):
    settings.NADIR_APP_SECRET_SHA256 = HASH
    return settings


def ask_link(client: Client | None = None, secret: str = SECRET, **extra):
    return (client or Client()).post("/app/link/", HTTP_AUTHORIZATION=f"Bearer {secret}", **extra)


def opened(client: Client | None = None) -> Client:
    client = client or Client()
    client.get(ask_link().json()["path"])
    return client


@pytest.mark.ac("MLX-154:AC1")
def test_the_app_opens_the_dashboard_without_an_account(app_mode) -> None:
    client = Client()
    response = client.get(ask_link().json()["path"], follow=True)

    assert response.status_code == 200
    assert response.request["PATH_INFO"] == "/servers/"
    assert client.get("/settings/").status_code == 200
    assert not get_user_model().objects.exists()


@pytest.mark.ac("MLX-154:AC2")
@pytest.mark.parametrize(("host", "kept"), [("127.0.0.1", True), ("localhost", True), ("0.0.0.0", False),
                                            ("192.168.1.10", False), ("::", False)])
def test_a_network_address_requires_an_account(host, kept, monkeypatch) -> None:
    from io import StringIO

    from django.core.management import call_command

    monkeypatch.setenv(APP_SECRET_HASH_ENV, HASH)
    out = StringIO()
    with _patched_serve_runtime():
        call_command("serve", ui_host=host, stdout=out)

    assert (APP_SECRET_HASH_ENV in os.environ) is kept
    assert ("sign in with an account" in out.getvalue()) is not kept


@pytest.mark.ac("MLX-154:AC2")
def test_another_machine_gets_no_link_and_opens_none(app_mode) -> None:
    path = ask_link().json()["path"]
    assert ask_link(REMOTE_ADDR="192.168.1.20").status_code == 404
    assert Client().get(path, REMOTE_ADDR="192.168.1.20").status_code == 404


@pytest.mark.ac("MLX-154:AC3")
@pytest.mark.ac("MLX-154:AC7")
@pytest.mark.parametrize("value", ["", "not-a-hash", HASH.upper()])
def test_without_the_app_the_sign_in_page_stays(value, settings) -> None:
    settings.NADIR_APP_SECRET_SHA256 = value

    assert ask_link().status_code == 404
    assert Client().get("/app/open/anything/").status_code == 404
    response = Client().get("/servers/", follow=True)
    assert response.request["PATH_INFO"] == "/login/"
    assert "No account?" not in response.content.decode()


@pytest.mark.ac("MLX-154:AC3")
def test_accounts_still_work_next_to_the_app(app_mode) -> None:
    get_user_model().objects.create_user("someone", password="a-test-password")
    client = Client()
    assert "No account?" in client.get("/login/").content.decode()
    client.post("/login/", {"username": "someone", "password": "a-test-password"})

    page = client.get("/servers/").content.decode()
    assert "someone" in page
    assert "Sign out" in page


@pytest.mark.ac("MLX-154:AC4")
def test_a_web_page_cannot_act_on_nadir(app_mode) -> None:
    strict = Client(enforce_csrf_checks=True)
    assert ask_link(strict).status_code == 403
    strict.cookies["csrftoken"] = CSRF
    assert ask_link(strict, HTTP_X_CSRFTOKEN=CSRF, HTTP_ORIGIN="https://evil.example").status_code == 403
    path = ask_link(strict, HTTP_X_CSRFTOKEN=CSRF).json()["path"]
    strict.get(path)

    assert strict.post("/settings/restart/", HTTP_ORIGIN="https://evil.example").status_code == 403
    assert strict.get("/servers/", HTTP_HOST="evil.example").status_code == 400
    cookie = strict.cookies["sessionid"]
    assert cookie["httponly"]
    assert cookie["samesite"] == "Lax"


@pytest.mark.ac("MLX-154:AC5")
@pytest.mark.parametrize("header", [None, "", "Bearer ", "Bearer wrong", f"Bearer {HASH}", SECRET, f"Basic {SECRET}"])
def test_a_request_without_the_secret_is_refused(header, app_mode) -> None:
    extra = {} if header is None else {"HTTP_AUTHORIZATION": header}
    assert Client().post("/app/link/", **extra).status_code == 403
    assert app_access._links == {}


@pytest.mark.ac("MLX-154:AC5")
def test_every_page_needs_a_session(app_mode) -> None:
    public = {"root", "login", "logout", "app_link", "app_open", "app_menu", "app_menu_switch", "mcp_signed_in"}
    checked = 0
    for pattern in get_resolver("orchestrator.urls").url_patterns:
        if pattern.name in public:
            continue
        path = "/" + re.sub(r"<(\w+):\w+>", lambda kind: "1" if kind[1] == "int" else "x", str(pattern.pattern))
        response = Client().get(path)
        assert response.status_code == 405 or response.url.startswith("/login/"), path
        if response.status_code == 405:
            assert Client().post(path).url.startswith("/login/"), path
        checked += 1
    assert checked > 20


@pytest.mark.ac("MLX-154:AC5")
def test_a_session_ends_with_the_secret_that_opened_it(app_mode) -> None:
    client = opened()
    assert client.get("/servers/").status_code == 200
    stored = Session.objects.get().session_data

    app_mode.NADIR_APP_SECRET_SHA256 = hashlib.sha256(b"next launch").hexdigest()
    assert client.get("/servers/").url.startswith("/login/")

    Session.objects.update(session_data=stored)
    app_mode.NADIR_APP_SECRET_SHA256 = ""
    assert client.get("/servers/").url.startswith("/login/")


@pytest.mark.ac("MLX-154:AC6")
def test_a_link_works_once(app_mode) -> None:
    path = ask_link().json()["path"]
    opened_first = Client()
    assert opened_first.get(path).url == "/servers/"

    second = Client()
    response = second.get(path, follow=True)
    assert response.request["PATH_INFO"] == "/login/"
    assert "already used or has expired" in response.content.decode()
    assert second.get("/servers/").url.startswith("/login/")
    assert opened_first.get(path, follow=True).request["PATH_INFO"] == "/servers/"


@pytest.mark.ac("MLX-154:AC6")
def test_a_link_expires(app_mode, monkeypatch) -> None:
    path = ask_link().json()["path"]
    later = app_access.time.monotonic() + app_access.LINK_SECONDS
    monkeypatch.setattr(app_access.time, "monotonic", lambda: later)

    client = Client()
    client.get(path)
    assert client.get("/servers/").url.startswith("/login/")
    app_access._links["old"] = later - 1
    ask_link()
    assert "old" not in app_access._links


@pytest.mark.ac("MLX-154:AC8")
def test_the_header_hides_the_user(app_mode) -> None:
    page = opened().get("/servers/").content.decode()
    assert "Signed in as" not in page
    assert "Sign out" not in page
    assert 'href="/settings/"' in page


@pytest.mark.ticket("MLX-172")
@pytest.mark.ac("MLX-172:AC1")
@pytest.mark.parametrize("address", ["/admin/", "/admin/login/"])
def test_there_is_no_django_admin(app_mode, client, django_user_model, address) -> None:
    assert client.get(address).status_code == 404
    assert opened().get(address).status_code == 404
    client.force_login(django_user_model.objects.create_superuser("owner"))
    assert client.get(address).status_code == 404


@pytest.mark.ticket("MLX-172")
@pytest.mark.ac("MLX-172:AC2")
def test_the_menu_names_the_user_without_a_link(client, django_user_model) -> None:
    client.force_login(django_user_model.objects.create_superuser("owner"))
    page = client.get("/servers/").content.decode()
    assert ">owner</span>" in page
    assert "/admin/" not in page
    assert "Sign out" in page
