"""An engine receives the images and sounds of a request, never a place to open (MLX-237)."""

from __future__ import annotations

import base64
import socket
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from orchestrator.embedding_response import for_texts
from orchestrator.gateway.caller import Caller, set_caller
from orchestrator.gateway.router import GatewayRouteError
from orchestrator.gateway.services import request_media
from orchestrator.gateway.services.request_media import is_public, with_media_inside
from orchestrator.image_assets import record_image_owner, store_image_png
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import MULTIMODAL, TEXT, gateway

pytestmark = [pytest.mark.ticket("MLX-237"), pytest.mark.django_db]

PNG = b"\x89PNG not really"
INSIDE = "data:image/png;base64," + base64.b64encode(PNG).decode()
SOUND = base64.b64encode(b"\xff\xfb a sound").decode()
PLACES = [
    "/etc/hosts", "note.png", "~/note.png", "file:///etc/hosts", "data:text/plain,hello", "", None,
    "http://127.0.0.1:11400/a.png", "http://localhost/a.png", "http://192.168.1.10/a.png", "http://[::1]/a.png",
    "http://169.254.1.1/a.png", "http://2130706433/a.png", "http://user:secret@93.184.215.14/a.png", "http:///a.png",
]


def _chat(url):
    return "/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]}


def _responses(url):
    return "/v1/responses", {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": url}]}]}


def _anthropic(url):
    image = {"type": "image", "source": {"type": "url", "url": url}}
    return "/v1/messages", {"max_tokens": 9, "messages": [{"role": "user", "content": [image]}]}


@pytest.fixture()
def engine(monkeypatch):
    return fake_engine.install(monkeypatch)


@pytest.fixture()
def web(monkeypatch):
    """A pretend web: the names that it knows, and what each address answers."""
    web = SimpleNamespace(names={"photos.example": ["93.184.215.14"]}, answers={}, asked=[])

    async def find(host, port, **_options):
        if host not in web.names:
            host = {"localhost": "127.0.0.1", "2130706433": "127.0.0.1"}.get(host, host)
            web.names[host] = [host]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (number, port)) for number in web.names[host]]

    def answer(request):
        web.asked.append(request)
        return web.answers[request.url.path]

    monkeypatch.setattr(request_media.anyio, "getaddrinfo", find)
    monkeypatch.setattr(request_media, "web_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer)))
    return web


async def _inside(url) -> str:
    chat = await with_media_inside(_chat(url)[1])
    return chat["messages"][0]["content"][0]["image_url"]["url"]


@pytest.mark.ac("AC1")
@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("api", [_chat, _responses, _anthropic])
def test_ac1_a_place_never_reaches_the_engine(engine, web, api, place):
    path, body = api(place)
    answer = gateway().post(f"http://testserver{path}", json={"model": "demo", **body})
    assert answer.status_code == 400
    assert engine.requests == []
    assert web.asked == []


@pytest.mark.ac("AC1")
def test_ac1_ollama_can_only_send_contents(engine):
    body = {"model": "demo", "stream": False, "messages": [{"role": "user", "content": "Read", "images": ["/etc/hosts"]}]}
    assert gateway().post("http://testserver/api/chat", json=body).status_code == 200
    assert engine.sent["messages"][-1]["content"][-1]["image_url"]["url"] == "data:image/png;base64,/etc/hosts"


@pytest.mark.ac("AC1")
def test_ac1_an_image_of_the_request_is_not_changed(engine):
    path, body = _chat(INSIDE)
    assert gateway().post(f"http://testserver{path}", json={"model": "demo", **body}).status_code == 200
    assert engine.sent["messages"][-1]["content"][-1]["image_url"]["url"] == INSIDE


@pytest.mark.ac("AC2")
@pytest.mark.anyio
async def test_ac2_the_gateway_downloads_from_the_address_that_it_checked(web):
    web.answers = {
        "/old.png": httpx.Response(302, headers={"location": "/new.png"}),
        "/new.png": httpx.Response(200, headers={"content-type": "image/png; x=1"}, content=PNG),
    }
    assert await _inside("https://photos.example/old.png") == INSIDE
    first, last = web.asked
    assert (first.url.host, first.headers["host"], first.extensions["sni_hostname"]) == ("93.184.215.14", "photos.example", "photos.example")
    assert last.url.path == "/new.png"


@pytest.mark.ac("AC2")
@pytest.mark.anyio
@pytest.mark.parametrize("answer", [
    httpx.Response(302, headers={"location": "http://127.0.0.1/secret.png"}),
    httpx.Response(302, headers={"location": "file:///etc/hosts"}),
    httpx.Response(302, headers={"location": "/a.png"}),
    httpx.Response(200, headers={"content-type": "text/html"}, content=b"<p>"),
    httpx.Response(404, headers={"content-type": "image/png"}, content=PNG),
    httpx.Response(200, headers={"content-type": "image/png"}, content=b"0" * 30),
], ids=["to this Mac", "to a file", "for ever", "not an image", "missing", "too large"])
async def test_ac2_a_bad_answer_of_the_web_is_refused(web, monkeypatch, answer):
    monkeypatch.setattr(request_media, "LARGEST_IMAGE", 20)
    web.answers = {"/a.png": answer}
    with pytest.raises(GatewayRouteError) as refused:
        await _inside("http://photos.example/a.png")
    assert refused.value.status_code == 400
    assert {request.url.host for request in web.asked} == {"93.184.215.14"}


@pytest.mark.ac("AC2")
@pytest.mark.anyio
async def test_ac2_a_name_with_one_private_address_is_refused(web):
    web.names["photos.example"].append("10.0.0.2")
    with pytest.raises(GatewayRouteError):
        await _inside("http://photos.example/a.png")
    assert web.asked == []


@pytest.mark.ac("AC2")
@pytest.mark.anyio
async def test_ac2_the_number_of_downloads_is_limited(web, monkeypatch):
    monkeypatch.setattr(request_media, "MOST_WEB_IMAGES", 1)
    web.answers = {"/a.png": httpx.Response(200, headers={"content-type": "image/png"}, content=PNG)}
    [message] = _chat("http://photos.example/a.png")[1]["messages"]
    with pytest.raises(GatewayRouteError) as refused:
        await with_media_inside({"messages": [message, message]})
    assert "at most" in refused.value.message


@pytest.mark.ac("AC2")
@pytest.mark.parametrize(("number", "public"), [
    ("8.8.8.8", True), ("2606:4700::1", True), ("10.1.1.1", False), ("100.64.0.1", False), ("224.0.0.1", False),
    ("0.0.0.0", False), ("fe80::1", False), ("fd00::1", False), ("::ffff:127.0.0.1", False), ("64:ff9b::7f00:1", False),
    ("2002:7f00:1::", False), ("64:ff9b::808:808", True),
])
def test_ac2_which_addresses_are_public(number, public):
    assert is_public(number) is public


def test_the_web_is_asked_without_a_proxy_nor_automatic_redirection():
    client = request_media.web_client()
    assert not client.follow_redirects
    assert not client.trust_env


@pytest.mark.ac("AC3")
@pytest.mark.anyio
async def test_ac3_an_image_of_nadir_is_for_its_owner(settings, tmp_path):
    settings.IMAGE_OUTPUT_DIR = str(tmp_path)
    made = store_image_png(PNG)
    link = f"http://127.0.0.1:11380/v1/images/files/{made}"
    assert await _inside(link) == INSIDE
    record_image_owner([made], 7)
    set_caller(Caller(person_id=7))
    assert await _inside(link) == INSIDE
    set_caller(Caller(person_id=8))
    with pytest.raises(GatewayRouteError) as refused:
        await _inside(link)
    assert "does not exist" in refused.value.message


async def _heard(data):
    part = {"type": "input_audio", "input_audio": {"data": data, "format": "mp3"}}
    chat = await with_media_inside({"messages": [{"role": "user", "content": [part, "text"]}]})
    return chat["messages"][0]["content"][0]["input_audio"]


@pytest.mark.ac("AC4")
@pytest.mark.anyio
@pytest.mark.parametrize("data", [SOUND, f"data:audio/mp3;base64,{SOUND}"])
async def test_ac4_a_sound_is_a_content(data):
    assert SOUND.startswith("/")  # As many MP3 files: the engine alone would take it for a place.
    assert await _heard(data) == {"data": f"data:audio/wav;base64,{SOUND}", "format": "mp3"}


@pytest.mark.ac("AC4")
@pytest.mark.anyio
@pytest.mark.parametrize("data", ["/tmp/a.wav", "https://photos.example/a.wav", "data:audio/mp3,abc", "", None])
async def test_ac4_the_place_of_a_sound_is_refused(data):
    with pytest.raises(GatewayRouteError):
        await _heard(data)


@pytest.mark.ac("AC4")
@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["video", "video_url", "input_video"])
async def test_ac4_a_video_is_refused(kind):
    with pytest.raises(GatewayRouteError) as refused:
        await with_media_inside({"messages": [{"role": "user", "content": [{"type": kind, "video": "a.mp4"}]}]})
    assert "video" in refused.value.message


@pytest.mark.anyio
@pytest.mark.parametrize("chat", [{"messages": "text"}, {"messages": ["text", {"content": "text"}]}])
async def test_other_chats_do_not_change(chat):
    assert await with_media_inside(chat) == chat


@pytest.mark.ac("AC5")
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
@pytest.mark.parametrize("field", ["adapters", "adapter_path", "draft_model", "distributed", "output_path"])
def test_ac5_a_request_does_not_choose_what_the_engine_loads(engine, path, field):
    engine.target = replace(TEXT)
    body = {"model": "demo", "prompt": "Hi", "messages": [{"role": "user", "content": "Hi"}]}
    refused = gateway().post(f"http://testserver{path}", json={**body, field: "someone/else"})
    assert (refused.status_code, refused.json()["error"]["param"]) == (400, field)
    assert engine.requests == []
    assert gateway().post(f"http://testserver{path}", json={**body, field: None}).status_code == 200
    assert field not in engine.sent


@pytest.mark.ac("AC6")
def test_ac6_a_search_model_that_reads_images_receives_a_text():
    received = {}

    class Processor:
        image_processor = object()

        def __call__(self, images=None, text=None, **options):
            received.update(images=images, text=text, **options)

    for_texts(Processor())(["/etc/hosts"], padding=True)
    assert received == {"images": None, "text": ["/etc/hosts"], "padding": True}
    plain = object()
    assert for_texts(plain) is plain


@pytest.mark.ac("AC1")
def test_ac1_counting_opens_nothing_either(engine, monkeypatch):
    running = SimpleNamespace(running_targets={"demo": MULTIMODAL})
    monkeypatch.setattr("orchestrator.gateway.services.anthropic_proxy.get_route_snapshot", lambda: running)
    engine.counted = httpx.Response(200, json={"input_tokens": 321})

    def count(source):
        image = {"type": "image", "source": source}
        call = {"type": "tool_use", "id": "a", "name": "look", "input": {}}
        messages = [
            {"role": "user", "content": "Look"}, {"role": "assistant", "content": [call]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": [image]}]},
        ]
        body = {"model": "demo", "messages": messages, "draft_model": "someone/else"}
        return gateway().post("http://testserver/v1/messages/count_tokens", json=body).json()["input_tokens"]

    assert count({"type": "url", "url": "http://127.0.0.1:11400/a.png"}) != 321
    assert engine.requests == []
    assert count({"type": "base64", "media_type": "image/png", "data": SOUND}) == 321
    assert "draft_model" not in engine.sent
