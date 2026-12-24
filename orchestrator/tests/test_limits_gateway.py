"""What an app receives above a budget, or above its requests at once (MLX-207)."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

import httpx
import pytest

from orchestrator import budgets, usage
from orchestrator.gateway import limits
from orchestrator.models import ModelPrice, PeopleGroup, Person, UsageLine
from orchestrator.tests.company import ADMIN, ALL, CHAT, model, person
from orchestrator.tests.test_people_gateway import MODEL_ROUTES

pytestmark = [pytest.mark.ticket("MLX-207"), pytest.mark.django_db(transaction=True)]


@pytest.fixture(autouse=True)
def read_each_time(monkeypatch) -> None:
    monkeypatch.setattr(budgets, "READ_EVERY_SECONDS", 0)


@pytest.fixture()
def ana(app) -> dict[str, str]:
    model("qwen")
    return person("Ana", "qwen")


def ask(app, headers: dict[str, str], name: str = "qwen", **more: Any) -> httpx.Response:
    return app.post("/v1/chat/completions", headers=headers, json={"model": name, "messages": CHAT, **more})


def set_budget(owner: Any, amount: str, *, in_tokens: bool = True, refuses: bool = True) -> None:
    owner.budget, owner.budget_in_tokens, owner.budget_refuses = Decimal(amount), in_tokens, refuses
    owner.save()


@pytest.mark.ac("MLX-207:AC5")
@pytest.mark.ac("MLX-207:AC6")
@pytest.mark.parametrize("path", MODEL_ROUTES)
def test_each_api_refuses_in_its_own_format(app, upstream, started, path) -> None:
    mode, request = MODEL_ROUTES[path]
    model("qwen", mode, status="STOPPED")
    key = person("Ana", "qwen")
    ana = Person.objects.get()
    set_budget(ana, "10")
    UsageLine.objects.create(at=budgets.timezone.now(), person=ana.pk, model="qwen", tokens_read=10)
    answer = app.post(path, headers=key, **request("qwen"))
    assert answer.status_code == 429
    assert answer.headers["x-should-retry"] == "false"
    body = answer.json()
    if path.startswith("/api/"):
        message = body["error"]
    else:
        message = body["error"]["message"]
        assert body["error"]["type"] == ("rate_limit_error" if path == "/v1/messages" else "insufficient_quota")
        assert body.get("type") == ("error" if path == "/v1/messages" else None)
    again = budgets.timezone.localtime(budgets.next_month(budgets.timezone.now()))
    assert message == f"Your budget for this month is used up. It starts again on 1 {again:%B %Y}."
    # The model that sleeps is not woken up.
    assert not upstream.requests and not started


@pytest.mark.ac("MLX-207:AC5")
@pytest.mark.parametrize("owner", [Person, PeopleGroup])
def test_the_first_limit_reached_applies(app, ana, owner) -> None:
    for each in (Person, PeopleGroup):
        set_budget(each.objects.get(), "2" if each is owner else "1000")
    assert ask(app, ana).status_code == 200  # 2 tokens.
    usage.write_waiting_lines()
    assert ask(app, ana).status_code == 429
    assert ask(app, ALL).status_code == 200


@pytest.mark.ac("MLX-207:AC3")
@pytest.mark.ac("MLX-207:AC5")
def test_a_budget_in_money_follows_the_price_of_the_request(app, ana, usage_lines) -> None:
    price = ModelPrice.objects.create(name="qwen", read=Decimal(1_000_000), written=Decimal(1_000_000))
    set_budget(Person.objects.get(), "2", in_tokens=False)
    assert ask(app, ana).status_code == 200
    assert ask(app, ALL).status_code == 200
    assert [line.price for line in usage_lines] == [price.pk, price.pk]
    usage.write_waiting_lines()
    assert ask(app, ana).status_code == 429


@pytest.mark.ac("MLX-207:AC6")
def test_a_budget_that_only_warns_refuses_nothing(app, ana) -> None:
    set_budget(Person.objects.get(), "1", refuses=False)
    for _ in range(2):
        assert ask(app, ana).status_code == 200
        usage.write_waiting_lines()


@pytest.mark.ac("MLX-207:AC6")
def test_a_budget_does_not_tell_that_another_model_exists(app, ana) -> None:
    model("secret")
    set_budget(Person.objects.get(), "1")
    ask(app, ana)
    usage.write_waiting_lines()
    assert ask(app, ana, "secret").status_code == ask(app, ana, "nothing").status_code == 404
    assert [row["id"] for row in app.get("/v1/models", headers=ana).json()["data"]] == ["qwen"]


@pytest.mark.ac("MLX-207:AC6")
def test_an_overnight_job_follows_the_budget_and_not_the_requests_at_once(app, ana, monkeypatch) -> None:
    somebody = Person.objects.get()
    Person.objects.update(requests_at_once=1)
    monkeypatch.setitem(limits._in_progress, somebody.pk, 1)
    job = {"Authorization": f"Bearer {ADMIN}", "X-Nadir-Person": str(somebody.pk)}
    assert ask(app, ana).status_code == 429
    assert ask(app, job).status_code == 200
    somebody.refresh_from_db()
    set_budget(somebody, "1")
    usage.write_waiting_lines()
    assert ask(app, job).status_code == 429


class Slow(httpx.AsyncByteStream):
    """An answer that waits in the middle."""

    def __init__(self, go_on: asyncio.Event) -> None:
        self.go_on = go_on

    async def __aiter__(self):
        yield b'data: {"choices":[{"index":0,"delta":{"content":"a"}}]}\n\n'
        await self.go_on.wait()
        yield b'data: {"choices":[{"index":0,"delta":{"content":"b"}}]}\n\ndata: [DONE]\n\n'


@pytest.mark.ac("MLX-207:AC7")
@pytest.mark.ac("MLX-207:AC8")
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_a_person_has_a_number_of_requests_at_once(app, ana, upstream, monkeypatch, path) -> None:
    Person.objects.update(requests_at_once=2)

    async def play() -> None:
        go_on = asyncio.Event()
        monkeypatch.setattr(upstream, "_reply", lambda _request: httpx.Response(
            200, stream=Slow(go_on), headers={"content-type": "text/event-stream"}))
        transport = httpx.ASGITransport(app=app.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:

            async def send(headers: dict[str, str]) -> httpx.Response:
                body = {"model": "qwen", "messages": CHAT, "stream": True, "max_tokens": 9}
                return await client.post(path, headers=headers, json=body)

            started = [asyncio.create_task(send(ana)) for _ in range(2)]
            async with asyncio.timeout(10):
                while sum(limits._in_progress.values()) < 2:
                    await asyncio.sleep(0.01)
            refused = await send(ana)
            assert refused.status_code == 429
            assert refused.headers["Retry-After"] == "5"
            assert refused.json()["error"]["message"] == "You can send 2 requests at once. Wait for the end of an answer."
            # The budget is reached during the answers: they go on until their end.
            await asyncio.to_thread(set_budget, await Person.objects.aget(), "1")
            other = asyncio.create_task(send(ALL))
            go_on.set()
            answers = await asyncio.gather(*started, other)
            assert [answer.status_code for answer in answers] == [200, 200, 200]
            assert all('b"}' in answer.text for answer in answers)
        assert not limits._in_progress

    asyncio.run(play())


@pytest.mark.ac("MLX-207:AC8")
def test_a_failed_request_gives_its_place_back(app, ana, upstream, monkeypatch) -> None:
    Person.objects.update(requests_at_once=1)

    def fail(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no engine")

    monkeypatch.setattr(upstream, "_reply", fail)
    assert [ask(app, ana).status_code for _ in range(2)] == [502, 502]
    assert not limits._in_progress
