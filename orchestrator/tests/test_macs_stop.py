"""Continue when a Mac stops (MLX-228)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from orchestrator import usage
from orchestrator.gateway import upstream_concurrency
from orchestrator.gateway.app import create_app
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.gateway.router import GatewayRouteError
from orchestrator.gateway.upstream_concurrency import engine_load
from orchestrator.lifecycle_services import ensure_instance_ready
from orchestrator.macs import links
from orchestrator.macs.choice import Asked
from orchestrator.models import InferenceInstance, MacLink, UsageLine
from orchestrator.tests.company import ALL, CHAT

pytestmark = [pytest.mark.ticket("MLX-228"), pytest.mark.django_db(transaction=True), pytest.mark.anyio]

HERE, THERE = "127.0.0.1", "10.0.0.2"


def fails(error):
    async def instead(_request):
        raise error

    return instead


def answers(status, *pieces, then=None):
    """``then``: the pieces are followed by an error, or by a wait for an event."""

    async def stream():
        for piece in pieces:
            yield piece
        if isinstance(then, asyncio.Event):
            await then.wait()
        elif then:
            raise then

    async def instead(_request):
        return httpx.Response(status, content=stream(), headers={"content-type": "text/event-stream"})

    return instead


def words(text="Hello"):
    return f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': text}, 'finish_reason': None}]})}\n\n".encode()


END = b"data: [DONE]\n\n"


@pytest.fixture()
async def asks(two_macs, monkeypatch):
    """The gateway, with the helper chosen first."""
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", "only-the-administrator")
    # Two threads cannot write in the database of the tests.
    monkeypatch.setenv("NADIR_GATEWAY_TELEMETRY_ENABLED", "false")
    monkeypatch.setattr(usage, "_start_writer", lambda: None)
    two_macs.fleet.choice.measure(Asked(), two_macs.here.pk, 9, 1, 1)
    two_macs.fleet.choice.measure(Asked(is_streamed=True), two_macs.here.pk, 9, 1, 1)
    client = httpx.AsyncClient(transport=two_macs.fleet.here, mounts={"https://macs": two_macs.fleet})
    monkeypatch.setattr("orchestrator.gateway.services.http_proxy.get_http_client", lambda: client)
    clear_gateway_route_cache()

    async def ask(**body):
        gateway = httpx.AsyncClient(transport=httpx.ASGITransport(create_app()), base_url="http://localhost", headers=ALL)
        return await gateway.post("/v1/chat/completions", json={"model": "chat", "messages": CHAT, **body})

    yield ask
    await client.aclose()


def hosts(macs):
    return [request.url.host for request in macs.sent]


def lines():
    usage.write_waiting_lines()
    return list(UsageLine.objects.all())


async def in_thread(work):
    return await asyncio.to_thread(work)


def is_free(macs):
    return (engine_load(macs.here.pk), engine_load(macs.there.pk)) == (0, 0)


# --- A request goes to another Mac ---


@pytest.mark.ac("AC2")
@pytest.mark.parametrize("stopped", [
    fails(httpx.ConnectError("refused")), fails(httpx.ConnectTimeout("silent")), fails(httpx.ReadError("cut")),
    fails(httpx.RemoteProtocolError("killed")), answers(502), answers(503), answers(404),
    answers(200, then=httpx.ReadError("cut")),
])
async def test_ac2_a_request_without_an_answer_goes_to_another_mac(two_macs, asks, stopped):
    two_macs.instead[THERE] = stopped
    answer = await asks()
    assert (answer.status_code, answer.json()["choices"]) == (200, [])
    assert hosts(two_macs) == [THERE, HERE]
    [line] = await in_thread(lines)
    assert (line.requests, line.mac) == (1, None)
    assert is_free(two_macs)


@pytest.mark.ac("AC2")
async def test_ac2_a_stream_without_a_word_goes_to_another_mac(two_macs, asks):
    two_macs.instead[THERE] = answers(200, b": keepalive 1/9\n\n", then=httpx.ReadError("cut"))
    two_macs.instead[HERE] = answers(200, words(), END)
    answer = await asks(stream=True)
    assert "error" not in answer.text
    assert (answer.text.count("Hello"), answer.text.count("keepalive")) == (1, 1)
    assert [line.mac for line in await in_thread(lines)] == [None]
    assert is_free(two_macs)


@pytest.mark.ac("AC2")
@pytest.mark.parametrize("other", [fails(httpx.ReadError("cut")), answers(500), answers(200, then=httpx.ReadError("cut"))])
async def test_ac2_a_request_is_sent_again_only_once(two_macs, asks, other):
    two_macs.instead = {THERE: fails(httpx.ReadError("cut")), HERE: other}
    assert (await asks()).status_code in (500, 502)
    two_macs.instead[THERE] = answers(200, then=httpx.ReadError("cut"))
    assert "error" in (await asks(stream=True)).text
    assert len(two_macs.sent) == 4
    assert await in_thread(lines) == []
    assert is_free(two_macs)


@pytest.mark.ac("AC2")
@pytest.mark.parametrize("status, said", [(502, 502), (400, 400), (500, 500)])
async def test_ac2_the_answer_is_kept_when_no_other_mac_can(two_macs, asks, status, said):
    """``400`` and ``500`` are answers: the engine works."""
    two_macs.instead[THERE] = answers(status, b"{}")
    if status == 502:
        await in_thread(two_macs.here.delete)
        await in_thread(lambda: InferenceInstance.anywhere.update(same_as=None))
    assert (await asks()).status_code == said
    assert hosts(two_macs) == [THERE]


async def test_a_slow_mac_is_not_replaced(two_macs, asks):
    two_macs.instead[THERE] = fails(httpx.ReadTimeout("slow"))
    assert (await asks()).status_code == 504
    assert hosts(two_macs) == [THERE]


async def test_the_wait_for_another_mac_has_a_limit(two_macs, asks, monkeypatch):
    monkeypatch.setattr(upstream_concurrency, "queue_timeout_seconds", lambda: 0.05)
    two_macs.instead[THERE] = fails(httpx.ReadError("cut"))
    async with upstream_concurrency.free_seat([upstream_concurrency.Seat(two_macs.here.pk, 1)]):
        assert (await asks()).status_code == 502
    assert is_free(two_macs)


@pytest.mark.ac("AC2")
@pytest.mark.parametrize("life, wakes", [("on_demand", ["chat"]), ("manual", [])])
async def test_ac2_this_mac_wakes_its_model_when_the_helper_stops(two_macs, asks, started, life, wakes):
    await in_thread(lambda: InferenceInstance.objects.update(
        status="STOPPED", server_config={**two_macs.here.server_config, "ops": {"lifecycle_mode": life}}))
    two_macs.instead[THERE] = fails(httpx.ConnectError("refused"))
    assert (await asks()).status_code == 502  # The engines of the tests do not start.
    assert started == wakes


# --- An answer that has started ---


@pytest.mark.ac("AC3")
@pytest.mark.parametrize("first", [words(), b": keepalive 9/9\n\n" + words()])
async def test_ac3_an_answer_that_has_started_ends_with_an_error(two_macs, asks, first):
    two_macs.instead[THERE] = answers(200, first, then=httpx.ReadError("cut"))
    answer = await asks(stream=True)
    assert "Hello" in answer.text
    assert "stopped before its end" in json.loads(answer.text.strip().split("data: ")[-1])["error"]["message"]
    assert hosts(two_macs) == [THERE]
    [line] = await in_thread(lines)
    assert line.mac == two_macs.mac.pk
    assert is_free(two_macs)


# --- A Mac that says nothing any more ---


@pytest.fixture()
def looks(two_macs, monkeypatch):
    """The helper answers its state, or is silent."""
    state = SimpleNamespace(says={**links.about_me(), "engines": []})

    async def ask(_helper):
        if isinstance(state.says, Exception):
            raise state.says
        return state.says

    monkeypatch.setattr("orchestrator.macs.fleet._ask", ask)
    monkeypatch.setattr("orchestrator.macs.engines.keep_engines", lambda *_: False)
    return state


@pytest.mark.ac("AC1")
@pytest.mark.ac("AC4")
@pytest.mark.parametrize("silence", [httpx.ConnectTimeout("silent"), TimeoutError()])
async def test_ac1_a_mac_that_sleeps_is_left_and_comes_back(two_macs, asks, looks, silence):
    silent = asyncio.Event()
    two_macs.instead[THERE] = answers(200, words(), then=silent)
    started_there = asyncio.create_task(asks(stream=True))
    while not two_macs.sent:
        await asyncio.sleep(0.01)
    looks.says = silence
    await two_macs.fleet.look()
    assert not started_there.done()  # Once is not enough.
    await two_macs.fleet.look()
    assert "error" in (await started_there).text
    two_macs.instead.clear()
    await asks()
    assert hosts(two_macs) == [THERE, HERE]
    looks.says = {**links.about_me(), "engines": []}
    await two_macs.fleet.look()
    await asks()
    assert hosts(two_macs) == [THERE, HERE, THERE]


@pytest.mark.ac("AC1")
async def test_ac1_a_silent_mac_gives_its_waiting_requests_to_the_other(two_macs, asks, looks):
    two_macs.instead[THERE] = answers(200, b": keepalive\n\n", then=asyncio.Event())
    two_macs.instead[HERE] = answers(200, words(), END)
    asked = asyncio.create_task(asks(stream=True))
    while not two_macs.sent:
        await asyncio.sleep(0.01)
    looks.says = httpx.ReadTimeout("silent")
    for _ in range(2):
        await two_macs.fleet.look()
    assert "Hello" in (await asked).text


@pytest.mark.ac("AC1")
async def test_ac1_a_refused_connection_is_enough(two_macs, asks):
    two_macs.instead[THERE] = fails(httpx.ConnectError("refused"))
    for _ in range(3):
        assert (await asks()).status_code == 200
    assert hosts(two_macs) == [THERE, HERE, HERE, HERE]
    assert not (await in_thread(lambda: MacLink.objects.get())).is_here


async def test_a_mac_that_left_while_a_request_waited_receives_nothing(two_macs, asks):
    two_macs.helper.link = MacLink(pk=two_macs.mac.pk, address=THERE, is_here=False)
    assert (await asks()).status_code == 200
    assert hosts(two_macs) == [HERE]


# --- Put a Mac aside ---


@pytest.mark.ac("AC5")
async def test_ac5_a_mac_put_aside_finishes_and_receives_nothing(two_macs, asks, looks):
    two_macs.hold = asyncio.Event()
    started_there = asyncio.create_task(asks())
    while not two_macs.sent:
        await asyncio.sleep(0.01)
    await in_thread(lambda: MacLink.objects.update(is_aside=True))
    await two_macs.fleet.look()
    two_macs.hold.set()
    assert (await started_there).status_code == 200
    await asks()
    assert hosts(two_macs) == [THERE, HERE]


@pytest.mark.ac("AC5")
def test_ac5_a_model_that_only_a_mac_put_aside_has_is_not_available(two_macs):
    two_macs.here.delete()
    InferenceInstance.anywhere.update(same_as=None)
    assert ensure_instance_ready("chat").helper
    MacLink.objects.update(is_aside=True)
    with pytest.raises(GatewayRouteError) as refused:
        ensure_instance_ready("chat")
    assert refused.value.status_code == 503
