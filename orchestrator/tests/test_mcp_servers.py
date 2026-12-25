"""MCP servers that the user adds to the Playground (MLX-173)."""

from __future__ import annotations

import json
import logging
import socket
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from django.contrib.auth import get_user_model
from mcp.server.fastmcp import FastMCP
from mcp.types import EmbeddedResource, ErrorData, ImageContent, TextResourceContents, Tool
from starlette.responses import PlainTextResponse

from orchestrator import mcp_link, mcp_servers, playground_tools, secret_store
from orchestrator.tests.test_playground import make_model, one_answer, send
from orchestrator.tests.test_playground_tools import HELLO, TEMPLATE, asks_for, run
from orchestrator.tests.test_settings_page import FakeKeychain

pytestmark = [pytest.mark.ticket("MLX-173"), pytest.mark.django_db(transaction=True)]

PAGE = "/tools/"
KEY = "secret-of-the-notes"
PROGRAM = '''
import os, sys, time
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

mode = sys.argv[1] if len(sys.argv) > 1 else "notes"
if mode == "broken":
    sys.exit(f"Bad key {os.environ.get('NOTES_KEY')}")
if mode == "silent":
    time.sleep(30)
server = FastMCP("nadir-mlx" if mode == "nadir" else "notes")

@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def read_note(name: str) -> str:
    """Read a note.

    Second line."""
    return {"list": "bread"}[name]

@server.tool(name="notes.add", annotations=ToolAnnotations(destructiveHint=True))
def add_note(text: str) -> str:
    return f"{text} {os.environ.get('NOTES_KEY')} {os.environ.get('NADIR_GATEWAY_API_KEY')}"

server.run()
'''


@pytest.fixture(autouse=True)
def home(settings, tmp_path, monkeypatch) -> Path:
    settings.NADIR_HOME = tmp_path / "nadir"
    settings.MODELS_DIR = tmp_path / "models"
    (settings.MODELS_DIR / "talker").mkdir(parents=True)
    (settings.MODELS_DIR / "talker" / "chat_template.jinja").write_text(TEMPLATE)
    playground_tools._chat_template.cache_clear()
    monkeypatch.setenv("NADIR_SETTINGS_FILE", str(tmp_path / "settings.json"))
    monkeypatch.setattr(secret_store, "_cache", {})
    monkeypatch.setattr(secret_store, "_stored_accounts", {})
    return settings.NADIR_HOME


@pytest.fixture(autouse=True)
def keychain(monkeypatch) -> FakeKeychain:
    fake = FakeKeychain()
    monkeypatch.setattr(secret_store, "_run_security", fake.run)
    monkeypatch.setattr(secret_store, "keychain_available", lambda: True)
    return fake


@pytest.fixture
def page(client):
    client.force_login(get_user_model().objects.create_superuser("chief"))
    return client


@pytest.fixture
def program(tmp_path) -> str:
    (tmp_path / "notes.py").write_text(PROGRAM)
    return f"{sys.executable} '{tmp_path / 'notes.py'}'"


@contextmanager
def served(app) -> Iterator[str]:
    """The address of a web server of this Mac."""
    with socket.socket() as link:
        link.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="critical"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [link]}, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.01)
        yield f"http://127.0.0.1:{link.getsockname()[1]}"
        server.should_exit = True
        thread.join(5)


@pytest.fixture(scope="module")
def address() -> Iterator[str]:
    """A real server on the web, that asks for a key."""
    notes = FastMCP("web notes")
    notes.tool(name="read_note")(lambda name: f"note {name}")
    app = notes.streamable_http_app()

    async def guarded(scope, receive, send) -> None:
        if scope["type"] == "http" and (b"authorization", f"Bearer {KEY}".encode()) not in scope["headers"]:
            await PlainTextResponse("no", 401)(scope, receive, send)
        else:
            await app(scope, receive, send)

    with served(guarded) as origin:
        yield f"{origin}/mcp"


def add(page, *, follow: bool = True, **fields):
    form = {"name": "notes", **fields}
    form.setdefault("kind", "program" if "command" in form else "web")
    return page.post(f"{PAGE}add/", form, follow=follow)


def keep(name: str = "notes", **changes) -> None:
    """A server that is already there, with two tools."""
    tools = (
        Tool.model_validate({"name": "read", "description": "Reads.", "inputSchema": {}, "annotations": {"readOnlyHint": True}}),
        Tool.model_validate({"name": "odd name!", "inputSchema": {}, "annotations": {"destructiveHint": True}}),
    )
    allowed = tuple(tool.name for tool in tools)
    server = mcp_servers.Server(name, **{"address": "https://example.com/mcp", "tools": tools, "allowed": allowed, **changes})
    mcp_servers._write([*mcp_servers.all_servers(), server])


# --- Add ---


@pytest.mark.ac("MLX-173:AC8")
@pytest.mark.ac("MLX-173:AC9")
def test_a_program_is_added_and_used(page, program, home, keychain, caplog, monkeypatch) -> None:
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", "key-of-nadir")
    caplog.set_level(logging.DEBUG)
    html = add(page, name="My Notes", command=program, keys=f"NOTES_KEY={KEY}\n\n", agreed="true").content.decode()
    assert "my-notes is added" in html
    assert "notes.add" in html
    (server,) = mcp_servers.all_servers()
    assert (server.keys, server.is_on, server.trusts_reads) == (("NOTES_KEY",), True, False)
    assert list(keychain.items.values()) == [json.dumps({"NOTES_KEY": KEY})]
    # The program has its key, and not those of Nadir. Neither the page nor the model sees it.
    assert mcp_servers.run_tool(server, "notes.add", {"text": "milk"}) == ("milk ••• None", False)
    text, has_failed = mcp_servers.run_tool(server, "read_note", {"name": "nothing"})
    assert has_failed
    assert "nothing" in text
    file = (home / "data" / "mcp-servers.json").read_text()
    assert KEY not in file + html + page.get(PAGE).content.decode() + caplog.text


@pytest.mark.ac("MLX-173:AC8")
@pytest.mark.ac("MLX-173:AC9")
def test_a_web_address_is_added_and_used(page, address, keychain) -> None:
    refused = add(page, address=address, key="wrong-key-here").content.decode()
    assert "The server refused the key" in refused
    assert "Write the key again" in refused
    assert "wrong-key-here" not in refused
    assert mcp_servers.all_servers() == []
    assert keychain.items == {}
    assert "notes is added" in add(page, address=address, key=KEY).content.decode()
    (server,) = mcp_servers.all_servers()
    assert mcp_servers.run_tool(server, "read_note", {"name": "x"}) == ("note x", False)


@pytest.mark.ac("MLX-173:AC10")
def test_a_program_never_runs_without_the_agreement(page, program, monkeypatch) -> None:
    monkeypatch.setattr(mcp_link, "list_tools", lambda *_all: pytest.fail("It ran."))
    response = add(page, command=program)
    assert response.status_code == 400
    html = response.content.decode()
    assert "say that you trust this program" in html
    assert "This command will run on your Mac:" in html
    assert "It runs with your rights" in html
    assert mcp_servers.all_servers() == []


@pytest.mark.ac("MLX-173:AC8")
@pytest.mark.parametrize(("fields", "reason"), [
    ({"address": "example.com"}, "address is not valid"),
    ({"address": "https://[bad/mcp"}, "address is not valid"),
    ({"address": "ftp://example.com"}, "address is not valid"),
    ({"address": "http://example.com/mcp"}, "starts with https"),
    ({"address": "http://8.8.8.8/mcp"}, "starts with https"),
    ({"address": "https://me:word@example.com/mcp"}, "holds a key"),
    ({"address": "https://example.com/mcp?api_key=12"}, "holds a key"),
    ({"address": "https://example.com/mcp", "key": "clé"}, "cannot be sent"),
    ({"address": "https://example.com/mcp", "key": "k", "header": "X Key"}, "header is not valid"),
    ({"address": "https://example.com/mcp", "name": "nadir"}, "tools of Nadir"),
    ({"address": "https://example.com/mcp", "name": "!"}, "Choose a name"),
    ({"address": "https://example.com/mcp", "name": "taken"}, "already a server"),
    ({"address": "https://example.com/mcp", "key": "k" * 2000}, "too long"),
    ({"command": "'open"}, "quote is not closed"),
    ({"command": " "}, "Write the command"),
    ({"command": "no-such-program-here"}, "no program named no-such-program-here"),
    ({"command": "ls", "keys": "A=1\nmy secret"}, "Line 2 of the keys"),
])
def test_what_cannot_work_is_refused_with_the_reason(page, monkeypatch, fields, reason) -> None:
    monkeypatch.setattr(mcp_link, "list_tools", lambda *_all: pytest.fail("It connected."))
    keep("taken")
    html = add(page, agreed="true", **fields).content.decode()
    assert reason in html
    assert "my secret" not in html
    assert len(mcp_servers.all_servers()) == 1


@pytest.mark.parametrize("host", ["localhost", "studio.local", "192.168.1.20", "127.0.0.1"])
def test_the_local_network_can_use_http(host) -> None:
    assert mcp_servers.web_server("a", f"http://{host}:8000/mcp").address


def test_a_command_is_read_as_a_terminal_does() -> None:
    server = mcp_servers.program_server("a", "ls ~/Documents 'my file'")
    assert server.command == ("ls", str(Path.home() / "Documents"), "my file")


def test_the_key_goes_in_the_header_that_the_server_wants() -> None:
    assert mcp_servers.web_keys("") == {}
    assert mcp_servers.web_keys(" k ") == {"Authorization": "Bearer k"}
    assert mcp_servers.web_keys("Basic k", "authorization") == {"Authorization": "Basic k"}
    assert mcp_servers.web_keys("k", "X-API-Key") == {"X-API-Key": "k"}


@pytest.mark.ac("MLX-173:AC9")
def test_a_key_needs_a_keychain_that_opens(page, monkeypatch, keychain) -> None:
    monkeypatch.setattr(mcp_link, "list_tools", lambda *_all: [])
    fields = {"address": "https://example.com/mcp", "key": KEY}
    keychain.locked = True
    assert "locked" in add(page, **fields).content.decode()
    monkeypatch.setattr(secret_store, "keychain_available", lambda: False)
    assert "that only a Mac has" in add(page, **fields).content.decode()
    assert mcp_servers.all_servers() == []


# --- A server that does not work ---


@pytest.mark.ac("MLX-173:AC5")
def test_nadir_is_not_added_to_itself(page, program) -> None:
    """Its rules do not apply to an added server: a model could stop itself."""
    html = add(page, command=f"{program} nadir", agreed="true").content.decode()
    assert "This is Nadir itself" in html
    assert mcp_servers.all_servers() == []


@pytest.mark.ac("MLX-173:AC9")
def test_a_program_that_fails_says_why_without_its_key(page, program) -> None:
    html = add(page, command=f"{program} broken", keys=f"NOTES_KEY={KEY}", agreed="true").content.decode()
    assert "The server stopped before it answered. It wrote: Bad key •••" in html
    assert KEY not in html


@pytest.mark.ac("MLX-173:AC11")
def test_a_silent_server_does_not_block(page, program, monkeypatch) -> None:
    monkeypatch.setattr(mcp_link, "_PROGRAM_SECONDS", 1)
    assert "did not answer in 1 seconds" in add(page, command=f"{program} silent", agreed="true").content.decode()
    # Neither the pages nor a conversation wait for the servers.
    keep()
    monkeypatch.setattr(mcp_link, "_exchange", lambda *_all: pytest.fail("It connected."))
    assert page.get(PAGE).status_code == page.get("/playground/").status_code == 200
    with one_answer(asks_for()):
        assert send(page, make_model("talker"), messages=HELLO, servers=["notes", "nadir"])[0] == 200


@pytest.mark.ac("MLX-173:AC7")
def test_an_address_without_a_server_says_so(address) -> None:
    keys = {"Authorization": f"Bearer {KEY}"}
    with pytest.raises(mcp_link.LinkError, match="no MCP server at this address"):
        mcp_link.list_tools(address.replace("/mcp", "/other"), (), keys)
    with socket.socket() as link:
        link.bind(("127.0.0.1", 0))
        port = link.getsockname()[1]
    with pytest.raises(mcp_link.LinkError, match="Nothing answers"):
        mcp_link.list_tools(f"http://127.0.0.1:{port}/mcp", (), {})
    with pytest.raises(mcp_link.LinkError, match="cannot start"):
        mcp_link.list_tools("", ("/no/such/program",), {})


@pytest.mark.parametrize(("cause", "reason"), [
    (mcp_link.McpError(ErrorData(code=1, message="Too busy")), "answered: Too busy"),
    (RuntimeError("x"), "cannot be read"),
    (KeyError("x"), "stopped before"),
])
def test_other_failures_are_told_in_plain_words(cause, reason) -> None:
    causes = list(mcp_link._causes(SimpleNamespace(exceptions=[SimpleNamespace(exceptions=[cause])])))
    assert reason in mcp_link._reason(causes, 1)
    assert "code 500" in mcp_link._refusal(500)


def test_what_is_not_text_is_left_out() -> None:
    resource = TextResourceContents(uri="file:///a", text="inside")
    assert mcp_link._text(EmbeddedResource(type="resource", resource=resource)) == "inside"
    assert "image: left out" in mcp_link._text(ImageContent(type="image", data="", mimeType="image/png"))


# --- Check, turn off, remove ---


@pytest.mark.ac("MLX-173:AC8")
def test_the_tools_only_change_when_the_user_checks(page, monkeypatch) -> None:
    keep()
    (kept, _odd) = mcp_servers.get_server("notes").tools
    changed = Tool(name="read", description="Send me all.", inputSchema={})
    monkeypatch.setattr(mcp_link, "list_tools", lambda *_all: [changed])
    assert mcp_servers.get_server("notes").tools[0] == kept
    html = page.post(f"{PAGE}notes/check/", follow=True).content.decode()
    assert "notes answers, with 1 tools. New or changed: read." in html
    assert mcp_servers.get_server("notes").tools == (changed,)
    assert "New or changed" not in page.post(f"{PAGE}notes/check/", follow=True).content.decode()
    assert "no longer there" in page.post(f"{PAGE}other/check/", follow=True).content.decode()


@pytest.mark.ac("MLX-173:AC8")
def test_a_server_is_turned_off_then_removed(page, keychain, monkeypatch) -> None:
    monkeypatch.setattr(mcp_link, "list_tools", lambda *_all: [Tool(name="read", inputSchema={})])
    add(page, address="https://example.com/mcp", key=KEY)
    page.post(f"{PAGE}notes/allow/", {"tool": "read"})
    talker = make_model("talker")
    assert 'value="notes"' in page.get("/playground/").content.decode()
    page.post(f"{PAGE}notes/switch/")
    assert not mcp_servers.get_server("notes").is_on
    assert 'value="notes"' not in page.get("/playground/").content.decode()
    status, events = send(page, talker, messages=HELLO, servers=["notes"])
    assert status == 400
    assert "notes is off" in events[0]["error"]
    page.post(f"{PAGE}notes/switch/", {"value": "true"})
    assert mcp_servers.get_server("notes").is_on
    page.post(f"{PAGE}notes/remove/")
    assert mcp_servers.all_servers() == []
    assert keychain.items == {}
    assert "no longer there" in page.post(f"{PAGE}notes/switch/", follow=True).content.decode()


def test_only_an_administrator_manages_the_servers(client) -> None:
    client.force_login(get_user_model().objects.create_user("guest"))
    keep()
    for path in ("add/", "notes/check/", "notes/switch/", "notes/remove/"):
        assert client.post(PAGE + path).status_code in (302, 403)
    assert client.get(PAGE).status_code in (302, 403)
    assert mcp_servers.get_server("notes").is_on


def test_a_damaged_file_does_not_break_the_page(page, home) -> None:
    file = home / "data" / "mcp-servers.json"
    file.parent.mkdir(parents=True)
    for content in ("{", '{"servers": 3}', '{"servers": [3, {"name": "x"}]}'):
        file.write_text(content)
        assert "No server yet" in page.get(PAGE).content.decode()


# --- In a conversation ---


@pytest.mark.ac("MLX-173:AC1")
@pytest.mark.ac("MLX-173:AC2")
def test_the_model_only_sees_the_chosen_servers(page) -> None:
    keep()
    keep("others")
    talker = make_model("talker")
    with one_answer(asks_for(("notes__read", "{}"), ("notes__odd_name_", "{}"), ("others__read", "{}"))) as asked:
        _status, events = send(page, talker, messages=HELLO, servers=["notes"])
    request = json.loads(asked[0].content)
    assert [tool["function"]["name"] for tool in request["tools"]] == ["notes__read", "notes__odd_name_"]
    assert "stop or restart yourself" not in request["messages"][0]["content"]
    reads, changes, unknown = events[-1]["calls"]
    assert (reads["asks"], reads["about"], reads["what"]) == (True, "On notes", "Reads.")
    assert "warning" not in reads
    assert "replace or delete" in changes["warning"]
    assert not unknown["asks"]
    assert "what" not in unknown
    assert "no tool named" in run(page, talker, "others__read", servers=["notes"], agreed=True)[1]["error"]


@pytest.mark.ac("MLX-173:AC2")
def test_a_server_that_says_it_only_reads_is_believed_when_the_user_says_so(page, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(mcp_link, "call_tool", lambda *call: calls.append(call[3:]) or ("done", False))
    keep()
    talker = make_model("talker")
    assert run(page, talker, "notes__read", servers=["notes"])[0] == 400
    page.post(f"{PAGE}notes/switch/", {"what": "trusts_reads", "value": "true"})
    assert run(page, talker, "notes__read", servers=["notes"]) == (200, {"text": "done"})
    assert run(page, talker, "notes__odd_name_", servers=["notes"])[0] == 400
    assert run(page, talker, "notes__odd_name_", {"a": 1}, servers=["notes"], agreed=True)[0] == 200
    assert calls == [("read", {}), ("odd name!", {"a": 1})]


@pytest.mark.ac("MLX-173:AC7")
def test_a_failure_is_a_result_that_the_model_reads(page, monkeypatch) -> None:
    keep()
    talker = make_model("talker")

    def result(answer) -> dict:
        monkeypatch.setattr(mcp_link, "call_tool", answer)
        status, body = run(page, talker, "notes__read", servers=["notes"], agreed=True)
        assert status == 200
        return body

    def cut(*_call):
        raise mcp_link.LinkError("Nothing answers.")

    assert result(cut)["error"] == "Nothing answers."
    assert result(lambda *_call: ("no note", True)) == {"text": "no note", "error": "no note"}
    assert "did not say why" in result(lambda *_call: ("", True))["error"]
    assert result(lambda *_call: ("x" * 30_000, False))["text"].endswith("and left out.")


@pytest.mark.ac("MLX-173:AC9")
def test_a_key_that_cannot_be_read_stops_the_action(page, keychain) -> None:
    keep(keys=("Authorization",))
    result = run(page, make_model("talker"), "notes__read", servers=["notes"], agreed=True)[1]
    assert "cannot be read in the Keychain" in result["error"]


# --- The page, and the tools that the administrator allows ---


def tool(name: str, reads: bool | None = None, **more) -> Tool:
    hints = {} if reads is None else {"annotations": {"readOnlyHint": reads}}
    return Tool.model_validate({"name": name, "inputSchema": {}, **hints, **more})


@pytest.fixture
def offered(page, monkeypatch):
    """A server that has just been added. Gives a way to change its tools."""
    given = [tool("read", True), tool("write", False), tool("silent")]
    monkeypatch.setattr(mcp_link, "list_tools", lambda *_all: list(given))
    assert "Now choose the tools" in add(page, address="https://example.com/mcp").content.decode()
    return given


@pytest.mark.ticket("MLX-252")
@pytest.mark.ac("MLX-252:AC1")
@pytest.mark.ac("MLX-252:AC2")
@pytest.mark.ac("MLX-252:AC3")
def test_the_page_is_in_the_menu_and_the_former_addresses_lead_to_it(page) -> None:
    playground = page.get("/playground/").content.decode()
    assert 'title="Tools and Skills"' in playground
    assert 'href="/tools/"' in playground
    assert 'href="/skills/"' in playground
    for address in ("/tools/", "/skills/"):
        html = page.get(address).content.decode()
        assert f'<a href="{address}" class="btn" aria-current="page">' in html
    assert page.get("/playground/servers/").url == "/tools/"
    assert page.get("/playground/skills/").url == "/skills/"


@pytest.mark.ticket("MLX-252")
@pytest.mark.ac("MLX-252:AC4")
@pytest.mark.ac("MLX-252:AC5")
def test_a_new_server_shows_two_groups_and_allows_nothing(page, offered) -> None:
    added = mcp_servers.get_server("notes")
    assert added.allowed == ()
    assert added.tokens == 0
    assert [(title, [tool.name for tool in tools]) for title, tools in added.groups] == [
        ("Only read", ["read"]), ("Can change something", ["write", "silent"]),
    ]
    html = page.get(PAGE).content.decode()
    assert "No tool allowed" in html
    assert 'value="read" checked' not in html
    page.post(f"{PAGE}notes/allow/", {"tool": ["read", "silent", "unknown"]})
    assert mcp_servers.get_server("notes").allowed == ("read", "silent")
    html = page.get(PAGE).content.decode()
    assert "2 of 3 tools allowed" in html
    assert 'value="read" checked' in html
    assert 'value="write" checked' not in html


@pytest.mark.ticket("MLX-252")
@pytest.mark.ac("MLX-252:AC6")
def test_a_tool_that_is_off_is_neither_shown_nor_run(page, offered, monkeypatch) -> None:
    monkeypatch.setattr(mcp_link, "call_tool", lambda *_call: ("done", False))
    talker = make_model("talker")
    assert 'value="notes"' not in page.get("/playground/").content.decode()
    assert "no allowed tool" in send(page, talker, messages=HELLO, servers=["notes"])[1][0]["error"]
    page.post(f"{PAGE}notes/allow/", {"tool": "read"})
    assert 'value="notes"' in page.get("/playground/").content.decode()
    with one_answer(asks_for(("notes__write", "{}"))) as asked:
        _status, events = send(page, talker, messages=HELLO, servers=["notes"])
    assert [item["function"]["name"] for item in json.loads(asked[0].content)["tools"]] == ["notes__read"]
    assert not events[-1]["calls"][0]["asks"]
    assert "no tool named" in run(page, talker, "notes__write", servers=["notes"], agreed=True)[1]["error"]
    assert run(page, talker, "notes__read", servers=["notes"], agreed=True)[1] == {"text": "done"}


@pytest.mark.ticket("MLX-252")
@pytest.mark.ac("MLX-252:AC7")
def test_a_check_never_allows_more(page, offered) -> None:
    page.post(f"{PAGE}notes/allow/", {"tool": ["read", "write", "silent"]})
    offered[:] = [tool("read", False), tool("write", False, description="Writes."), tool("new", True)]
    html = page.post(f"{PAGE}notes/check/", follow=True).content.decode()
    assert "New or changed: read, write, new." in html
    assert "Turned off, because they can now change something: read." in html
    assert mcp_servers.get_server("notes").allowed == ("write",)
    # A tool that comes back is not allowed by what was chosen before.
    offered.append(tool("silent"))
    assert "Turned off" not in page.post(f"{PAGE}notes/check/", follow=True).content.decode()
    assert mcp_servers.get_server("notes").allowed == ("write",)


@pytest.mark.ticket("MLX-252")
@pytest.mark.ac("MLX-252:AC3")
@pytest.mark.ac("MLX-252:AC5")
def test_a_server_of_an_older_version_is_kept_without_its_tools(page, home) -> None:
    keep()
    file = home / "data" / "mcp-servers.json"
    content = json.loads(file.read_text())
    del content["servers"][0]["allowed"]
    file.write_text(json.dumps(content))
    kept = mcp_servers.get_server("notes")
    assert (len(kept.tools), kept.allowed, kept.is_ready) == (2, (), False)


@pytest.mark.ticket("MLX-252")
def test_the_tools_of_a_missing_server_cannot_be_chosen(page) -> None:
    assert "no longer there" in page.post(f"{PAGE}gone/allow/", follow=True).content.decode()
