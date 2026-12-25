"""Link two Macs with a code, then only with their certificates (MLX-225)."""

from __future__ import annotations

import base64
import json
import secrets
import socket
import ssl
import stat
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from django.db import DatabaseError
from django.urls import reverse
from fastapi.testclient import TestClient

from orchestrator import secret_store
from orchestrator.macs import identity, links, pairing, server
from orchestrator.macs.identity import LinkError, checked_certificate, own_certificate, tls
from orchestrator.models import MacLink

pytestmark = [pytest.mark.ticket("MLX-225"), pytest.mark.django_db]


def free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as door:
        return door.getsockname()[1]


@pytest.fixture(autouse=True)
def on(settings, tmp_path, monkeypatch):
    """``on("studio")``: from now on, this program is this Mac."""
    monkeypatch.setenv(secret_store.LINK_KEY_NAME, "test-password")
    settings.NADIR_LINK_PORT = free_port()

    def _on(mac: str) -> str:
        settings.NADIR_HOME = tmp_path / mac
        return own_certificate()

    _on("studio")
    yield _on
    pairing.forget_invitation()


def wait_for(ready) -> None:
    for _ in range(200):
        if ready():
            return
        time.sleep(0.02)
    raise AssertionError("Too long.")


def is_open(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


@pytest.fixture()
def code(on, settings) -> str:
    """The studio shows a code. This program is then the laptop."""
    pairing.invite()
    port = settings.NADIR_LINK_PORT
    ssl.get_server_certificate(("127.0.0.1", port), timeout=5)
    on("laptop")
    return pairing.invitation().code


def join(settings, code: str) -> MacLink:
    return pairing.join(f"127.0.0.1:{settings.NADIR_LINK_PORT}", code)


# --- The code ---


@pytest.mark.ac("AC1")
def test_ac1_a_code_links_two_macs_once(settings, on, code):
    laptop, studio = own_certificate(), on("studio")
    on("laptop")
    assert join(settings, code.lower().replace("-", " ")).certificate == studio
    waiting = pairing.invitation()
    assert (waiting.code, waiting.candidate.certificate, waiting.candidate.address) == ("", laptop, "127.0.0.1")
    assert not links.helpers().exists()  # The administrator has not accepted it.
    MacLink.objects.all().delete()
    link = pairing.accept()
    assert list(links.helpers()) == [link]
    assert pairing.invitation() is None
    wait_for(lambda: not is_open(settings.NADIR_LINK_PORT))
    with pytest.raises(LinkError, match="No Mac is waiting"):
        pairing.accept()


@pytest.mark.ac("AC1")
def test_ac1_a_code_stops_after_a_few_minutes(settings, monkeypatch):
    monkeypatch.setattr(pairing, "OPEN_SECONDS", 0.3)
    pairing.invite()
    wait_for(lambda: is_open(settings.NADIR_LINK_PORT))
    wait_for(lambda: pairing.invitation() is None)
    wait_for(lambda: not is_open(settings.NADIR_LINK_PORT))


@pytest.mark.ac("AC1")
@pytest.mark.parametrize("typed", ["", "ABCD", "A" * 17, "é" * 16])
def test_ac1_a_code_that_is_not_one_is_not_sent(typed):
    with pytest.raises(LinkError, match="16 letters"):
        pairing.read_code(typed)


def test_a_code_can_be_read_with_the_usual_mistakes():
    code = base64.b32decode("OOIIBB2233445566")
    assert pairing.read_code("0011-8822-3344-5566") == code
    assert pairing.read_code(pairing.written(code)) == code


@pytest.mark.ac("AC2")
def test_ac2_nothing_listens_without_a_code_nor_a_link(settings, monkeypatch):
    started = []
    monkeypatch.setattr(server, "start_children", lambda commands: started.append(commands) or [])
    server.LinkKeeper()()
    assert started == []
    assert not is_open(settings.NADIR_LINK_PORT)
    MacLink.objects.create(role=MacLink.HELPER, name="Laptop", address="a", port=1, certificate="x")
    server.LinkKeeper()()
    assert started == []  # The main Mac calls, it does not listen.
    MacLink.objects.create(role=MacLink.MAIN, name="Studio", address="a", port=1, certificate="x")
    keeper = server.LinkKeeper()
    keeper()
    keeper()
    assert [commands[0][-1] for commands in started] == ["run_link"]


def test_the_program_of_the_link_starts_again_and_stops_with_nadir(monkeypatch):
    started, stopped = [], []
    monkeypatch.setattr(server, "start_children", lambda commands: started.append(commands) or [SimpleNamespace(poll=lambda: 1)])
    monkeypatch.setattr(server, "stop_children", stopped.append)
    clock = iter((100.0, 102.0, 103.0, 108.0))
    monkeypatch.setattr(server, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    keeper = server.LinkKeeper()
    monkeypatch.setattr(links, "main_link", lambda: (_ for _ in ()).throw(DatabaseError))
    keeper()  # The database is busy: nothing stops for it.
    monkeypatch.setattr(links, "main_link", object)
    for _look in range(3):
        keeper()
    keeper.stop()
    assert (len(started), len(stopped)) == (2, 1)


# --- Attacks ---


@pytest.mark.ac("AC4")
def test_ac4_five_wrong_codes_close_the_door(settings, code, caplog):
    wrong = pairing.written(secrets.token_bytes(10))
    for _ in range(pairing.MOST_TRIES):
        with pytest.raises(LinkError, match="Check the code"):
            join(settings, wrong)
    wait_for(lambda: not is_open(settings.NADIR_LINK_PORT))
    with pytest.raises(LinkError, match="does not answer"):
        join(settings, code)
    assert pairing.invitation() is None
    assert not MacLink.objects.exists()
    assert code not in caplog.text


@pytest.mark.ac("AC4")
@pytest.mark.parametrize("sent", [b"", b"[]", b"{}", b"0" * 20_000, b'{"certificate": "no", "nonce": 1, "port": 1}', b"port"])
def test_ac4_every_refusal_is_the_same(settings, code, sent):
    if sent == b"port":
        sent = json.dumps({"certificate": own_certificate(), "nonce": "", "port": 0}).encode()
    with httpx.Client(verify=_blind()) as stranger:
        answer = stranger.post(f"https://127.0.0.1:{settings.NADIR_LINK_PORT}/link", content=sent)
    assert (answer.status_code, answer.json()) == (403, {"error": "refused"})


def _blind() -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


@pytest.mark.ac("AC3")
def test_ac3_a_proof_is_worth_nothing_with_another_certificate(on):
    code, studio, laptop, stranger = b"0" * 10, on("studio"), on("laptop"), on("stranger")
    good = pairing.proof(code, "helper", studio, laptop, "a", "b")
    others = [
        pairing.proof(code, "helper", stranger, laptop, "a", "b"), pairing.proof(code, "helper", studio, stranger, "a", "b"),
        pairing.proof(code, "main", studio, laptop, "a", "b"), pairing.proof(code, "helper", studio, laptop, "a", "c"),
        pairing.proof(b"1" * 10, "helper", studio, laptop, "a", "b"),
    ]
    assert good not in others
    assert len(set(others)) == len(others)


@pytest.mark.ac("AC3")
def test_ac3_a_false_main_mac_is_refused(settings, code, monkeypatch):
    """It accepts any code, and cannot prove that it knows this one."""
    real = pairing.Invitation._try
    monkeypatch.setattr(pairing.Invitation, "_try", lambda *arguments: {**(real(*arguments) or {}), "proof": "0" * 64})
    with pytest.raises(LinkError, match="refused"):
        join(settings, code)
    assert links.main_link() is None


# --- After the link ---


@pytest.fixture()
def linked(on, settings, monkeypatch):
    """The laptop listens for the studio, as the program of the link does."""
    studio, laptop = on("studio"), on("laptop")
    state = {**links.about_me(), "name": "Laptop"}
    app = server.create_app(0)
    monkeypatch.setattr(server.links, "about_me", lambda: state)
    monkeypatch.setattr(MacLink.objects, "filter", lambda **_kw: SimpleNamespace(update=lambda **_k: 1, delete=lambda: 1))
    port = free_port()
    running = uvicorn.Server(uvicorn.Config(
        app, port=port, log_config=None, timeout_graceful_shutdown=1,
        ssl_context_factory=lambda *_: tls(is_server=True, peer=studio),
    ))
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    wait_for(lambda: running.started)
    yield SimpleNamespace(link=MacLink(role=MacLink.HELPER, name="Laptop", address="127.0.0.1", port=port, certificate=laptop), state=state)
    running.should_exit = True
    thread.join(5)


@pytest.mark.ac("AC3")
def test_ac3_only_the_two_macs_of_the_link_can_speak(on, linked):
    on("studio")
    assert links.read_state(linked.link)["name"] == "Laptop"
    stranger = on("stranger")
    with pytest.raises(LinkError, match="does not answer"):
        links.read_state(linked.link)
    on("studio")
    linked.link.certificate = stranger  # Another Mac took the address.
    with pytest.raises(LinkError, match="does not answer"):
        links.read_state(linked.link)


@pytest.mark.ac("AC3")
def test_ac3_a_caller_without_a_certificate_and_an_old_encryption_are_refused(linked):
    url = f"https://127.0.0.1:{linked.link.port}/state"
    with pytest.raises(httpx.HTTPError), httpx.Client(verify=_blind()) as stranger:
        stranger.get(url)
    old = tls(is_server=False)
    old.verify_mode = ssl.CERT_NONE
    old.minimum_version, old.maximum_version = ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_2
    with pytest.raises(httpx.HTTPError), httpx.Client(verify=old) as former:
        former.get(url)


@pytest.mark.ac("AC7")
@pytest.mark.parametrize(("protocol", "said"), [
    (links.PROTOCOL + 1, "Update Nadir on this Mac"), (links.PROTOCOL - 1, "Update Nadir on Laptop"), (None, "Update Nadir on Laptop"),
])
def test_ac7_the_message_says_which_mac_to_update(on, linked, protocol, said):
    linked.state["protocol"] = protocol
    on("studio")
    with pytest.raises(LinkError, match=said):
        links.read_state(linked.link)


def test_an_answer_that_is_not_a_state_is_said(on, linked, monkeypatch):
    monkeypatch.setattr(server.links, "about_me", lambda: {"protocol": 1})
    on("studio")
    monkeypatch.setattr(httpx.Response, "json", lambda _answer: [])
    with pytest.raises(LinkError, match="cannot be read"):
        links.read_state(linked.link)


@pytest.mark.ac("AC5")
def test_ac5_the_end_of_the_link_closes_everything(monkeypatch):
    link = MacLink.objects.create(role=MacLink.MAIN, name="Studio", address="a", port=1, certificate="x")
    left, looks = [], []

    def look(_seconds) -> None:
        looks.append(1)
        links.end(link)

    monkeypatch.setattr(server, "time", SimpleNamespace(sleep=look))
    monkeypatch.setattr(server.connection, "close", lambda: None)
    monkeypatch.setattr(server.os, "_exit", left.append)
    server._leave_with(link.pk)
    assert (looks, left) == ([1], [0])


@pytest.mark.ac("AC3")
def test_ac3_the_program_of_the_link_only_accepts_the_main_mac(on, settings, monkeypatch):
    studio = on("studio")
    on("laptop")
    ran, watched = {}, []
    monkeypatch.setattr(server.uvicorn, "run", lambda _app, **options: ran.update(options))
    monkeypatch.setattr(server, "_leave_with", watched.append)
    server.serve(MacLink(pk=7, role=MacLink.MAIN, certificate=studio))
    context = ran["ssl_context_factory"]()
    assert (context.verify_mode, context.cert_store_stats()["x509"]) == (ssl.CERT_REQUIRED, 1)
    assert ran["port"] == settings.NADIR_LINK_PORT
    wait_for(lambda: watched == [7])


@pytest.mark.ac("AC5")
def test_ac5_a_busy_database_does_not_end_the_link(monkeypatch):
    monkeypatch.setattr(server.connection, "close", lambda: None)
    monkeypatch.setattr(MacLink.objects, "filter", lambda **_kw: (_ for _ in ()).throw(DatabaseError))
    assert server._exists(1)


@pytest.mark.ac("AC5")
@pytest.mark.django_db(transaction=True)
def test_ac5_the_main_mac_tells_its_helper():
    link = MacLink.objects.create(role=MacLink.MAIN, name="Studio", address="a", port=1, certificate="x")
    with TestClient(server.create_app(link.pk)) as main:
        assert main.get("/state").json()["protocol"] == links.PROTOCOL
        link.refresh_from_db()
        assert link.is_accepted
        assert main.delete("/link").status_code == 200
        assert main.get("/docs").status_code == 404
    assert links.main_link() is None


@pytest.mark.ac("AC5")
def test_ac5_a_helper_that_is_off_can_be_removed(on):
    link = MacLink.objects.create(role=MacLink.HELPER, name="Laptop", address="127.0.0.1", port=free_port(), certificate=on("laptop"))
    links.end(link)
    assert not links.helpers().exists()


# --- Secrets ---


@pytest.mark.ac("AC6")
def test_ac6_the_private_key_is_encrypted_and_for_this_user_only(settings):
    file = settings.NADIR_HOME / "data" / "link" / "identity.pem"
    assert "BEGIN ENCRYPTED PRIVATE KEY" in file.read_text()
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    assert "PRIVATE" not in checked_certificate(file.read_text())


@pytest.mark.ac("AC6")
def test_ac6_the_password_is_in_the_keychain(on, monkeypatch):
    monkeypatch.delenv(secret_store.LINK_KEY_NAME)
    kept = {}
    monkeypatch.setattr(secret_store, "is_configured", lambda name: name in kept)
    monkeypatch.setattr(secret_store, "store_secret", kept.__setitem__)
    monkeypatch.setattr(secret_store, "secret_value", lambda name: kept.get(name, ""))
    first = on("studio")  # Its former file has a password that is lost.
    assert list(kept) == [secret_store.LINK_KEY_NAME]
    assert on("studio") == first
    kept[secret_store.LINK_KEY_NAME] = ""
    with pytest.raises(LinkError, match="Keychain"):
        tls(is_server=True)


@pytest.mark.ac("AC6")
def test_ac6_a_keychain_that_refuses_is_said(monkeypatch):
    monkeypatch.delenv(secret_store.LINK_KEY_NAME)

    def refuse(*_arguments) -> None:
        raise secret_store.SecretStoreError("The macOS Keychain refused.")

    monkeypatch.setattr(secret_store, "is_configured", lambda _name: False)
    monkeypatch.setattr(secret_store, "store_secret", refuse)
    with pytest.raises(LinkError, match="refused"):
        identity.own_certificate()


# --- The rules ---


def test_a_helper_has_one_main_mac_and_no_helper(settings, code):
    MacLink.objects.create(role=MacLink.HELPER, name="Mini", address="a", port=1, certificate="x")
    with pytest.raises(LinkError, match="already linked"):
        join(settings, code)
    MacLink.objects.all().update(role=MacLink.MAIN)
    with pytest.raises(LinkError, match="already helps"):
        pairing.invite()


def test_a_port_in_use_is_said(settings):
    with socket.create_server(("0.0.0.0", settings.NADIR_LINK_PORT)), pytest.raises(LinkError, match="uses the port"):
        pairing.invite()


@pytest.mark.parametrize("typed", ["", "http://a", "a b/c", "a:99999", "user@host"])
def test_an_address_that_is_not_one_is_refused(typed):
    with pytest.raises(LinkError):
        pairing.join(typed, "A" * 16)


def test_another_program_at_this_address_is_said(settings, code, monkeypatch):
    monkeypatch.setattr(links, "about_me", lambda: {"protocol": links.PROTOCOL})
    monkeypatch.setattr(pairing.Invitation, "_try", lambda *_arguments: ["what"])
    with pytest.raises(LinkError, match="not Nadir"):
        join(settings, code)


def test_a_name_of_another_mac_is_cleaned():
    assert links.clean_name("My\x00 Mac\n" + "x" * 100) == ("My Mac" + "x" * 100)[:60]
    assert links.clean_name(None) == "Mac"
    assert links.base_url("fe80::1", 5) == "https://[fe80::1]:5"


# --- The page ---


@pytest.fixture()
def page(admin_client):
    def _page() -> str:
        return admin_client.get(reverse("settings_macs")).content.decode()
    return _page


def test_the_page_follows_the_link(settings, admin_client, page, on):
    assert "Show a Code" in page()
    admin_client.post(reverse("settings_macs_invite"))
    code = pairing.invitation().code
    assert code in page()
    assert admin_client.get(reverse("settings_macs_state")).json() == {"state": "code::"}
    ssl.get_server_certificate(("127.0.0.1", settings.NADIR_LINK_PORT), timeout=5)
    on("laptop")
    admin_client.post(reverse("settings_macs_join"), {"address": f"127.0.0.1:{settings.NADIR_LINK_PORT}", "code": code})
    assert "Now accept this Mac" in page()
    admin_client.post(reverse("settings_macs_end", args=[links.main_link().pk]))
    assert "It knows the code" in page()
    admin_client.post(reverse("settings_macs_accept"))
    text = page()
    assert "End the Link" in text
    assert "It does not answer" in text
    assert code not in text


def test_the_page_says_why_it_refuses(admin_client, page):
    admin_client.post(reverse("settings_macs_join"), {"address": "127.0.0.1", "code": "no"})
    assert "16 letters and digits" in page()
    admin_client.post(reverse("settings_macs_invite"))
    admin_client.post(reverse("settings_macs_cancel"))
    assert pairing.invitation() is None


def test_a_helper_that_answers_shows_its_version(page, monkeypatch):
    MacLink.objects.create(role=MacLink.HELPER, name="Laptop", address="a", port=1, certificate="x")
    monkeypatch.setattr(links, "read_state", lambda _link: {"version": "0.8.0"})
    assert "Nadir 0.8.0" in page()


@pytest.mark.ac("AC8")
def test_ac8_only_a_signed_in_administrator_links(client, django_user_model):
    addresses = [reverse(f"settings_macs_{name}") for name in ("invite", "accept", "join", "cancel")]
    client.force_login(django_user_model.objects.create_user("paul"))
    assert {client.post(address).status_code for address in addresses} == {403}
    client.logout()
    assert {client.post(address).status_code for address in addresses} == {302}
    assert pairing.invitation() is None


@pytest.mark.ac("AC8")
@pytest.mark.anyio
async def test_ac8_an_assistant_has_no_tool_for_the_links():
    from orchestrator.mcp.server import mcp

    names = [tool.name for tool in await mcp.list_tools()]
    assert names
    assert not [name for name in names if "link" in name or "mac" in name.replace("machine", "")]


def test_run_link_does_nothing_without_a_link(monkeypatch):
    from django.core.management import call_command

    served = []
    monkeypatch.setattr(server, "serve", served.append)
    call_command("run_link")
    link = MacLink.objects.create(role=MacLink.MAIN, name="Studio", address="a", port=1, certificate="x")
    call_command("run_link")
    assert served == [link]
    assert str(link) == "Studio (MAIN)"
