"""The price of the models and the cost of each answer, for the apps (MLX-272)."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import httpx
import pytest

from orchestrator import budgets, costs
from orchestrator.models import Currency, ModelPrice
from orchestrator.tests.company import ALL, CHAT, model, person
from orchestrator.tests.test_usage_gateway import Stream, engine, said, sse  # noqa: F401  (a fixture)

pytestmark = [pytest.mark.ticket("MLX-272"), pytest.mark.django_db(transaction=True)]

USAGE = {
    "prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500, "prompt_tokens_details": {"cached_tokens": 600},
}
PRICE = {"read": "0.2", "cached": "0.02", "written": "0.8"}
COST = {"cost": 0.000492, "currency": "EUR"}  # The example of the guide.
END = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
COUNT = {"choices": [], "usage": USAGE}
CHAT_PATH = "/v1/chat/completions"
QUESTIONS = {
    CHAT_PATH: {"messages": CHAT}, "/v1/completions": {"prompt": "Hi"}, "/v1/responses": {"input": "Hi"},
}


@pytest.fixture(autouse=True)
def _prices_are_read_at_once(monkeypatch):
    monkeypatch.setattr(budgets, "READ_EVERY_SECONDS", 0)
    yield
    budgets._desk.accounts = budgets.Accounts()


def price(name: str = "qwen", **amounts: str) -> None:
    ModelPrice.objects.create(name=name, **{unit: Decimal(amount) for unit, amount in (amounts or PRICE).items()})


def listed(app: Any, key: dict[str, str] = ALL) -> dict[str, Any]:
    rows = app.get("/v1/models", headers=key).json()["data"]
    return {row["id"]: row.get("pricing") for row in rows}


def ask(app: Any, path: str = CHAT_PATH, key: dict[str, str] = ALL, **more: Any) -> Any:
    answer = app.post(path, headers=key, json={"model": "qwen", **QUESTIONS[path], **more})
    assert answer.status_code == 200
    return answer


def events(text: str) -> list[dict[str, Any]]:
    lines = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
    return [json.loads(line) for line in lines if line != "[DONE]"]


def counted(usage_lines: Any) -> float:
    """What the Usage page adds up for all these lines."""
    return float(costs.cost_of_lines(list(usage_lines)))


# The prices


@pytest.mark.ac("MLX-272:AC1")
@pytest.mark.parametrize("mode", ["TEXT", "MULTIMODAL"])
def test_a_chat_model_gives_the_price_of_a_token(app, mode) -> None:
    model("qwen", mode)
    price()
    shown = {"currency": "EUR", "prompt": "0.0000002", "completion": "0.0000008", "input_cache_read": "0.00000002"}
    assert listed(app) == {"qwen": shown}
    assert app.get("/v1/models/qwen", headers=ALL).json()["pricing"] == shown


@pytest.mark.ac("MLX-272:AC1")
def test_the_currency_is_that_of_the_prices(app) -> None:
    model("qwen")
    price()
    Currency.objects.create(pk=1, code="CHF")
    assert listed(app)["qwen"]["currency"] == "CHF"


@pytest.mark.ac("MLX-272:AC1")
def test_what_has_no_tokens_to_write_gives_no_price(app) -> None:
    model("bge", "EMBEDDING")
    model("flux", "IMAGE")
    price("bge", read="0.1")
    price("flux", image="0.04")
    assert listed(app) == {"bge": None, "flux": None}


@pytest.mark.ac("MLX-272:AC2")
def test_free_is_not_the_same_as_without_a_price(app) -> None:
    for name in ("free", "unknown", "removed", "partly"):
        model(name)
    price("free", read="0", cached="0", written="0")
    price("removed", read="1")
    ModelPrice.objects.create(name="removed")
    price("partly", read="10")
    prices = listed(app)
    assert prices["free"] == {"currency": "EUR", "prompt": "0", "completion": "0", "input_cache_read": "0"}
    assert prices["unknown"] is prices["removed"] is None
    # An empty price is free, as in the costs.
    assert prices["partly"] == {"currency": "EUR", "prompt": "0.00001", "completion": "0", "input_cache_read": "0"}


@pytest.mark.ac("MLX-272:AC3")
def test_a_specialized_model_gives_its_price_or_that_of_its_model(app) -> None:
    model("qwen", specialized=[{"name": "Support"}, {"name": "coder"}])
    price(read="1", written="2")
    price("support", read="5", written="6")
    prices = {name: (row["prompt"], row["completion"]) for name, row in listed(app).items()}
    assert prices == {
        "qwen": ("0.000001", "0.000002"), "coder": ("0.000001", "0.000002"), "Support": ("0.000005", "0.000006"),
    }


@pytest.mark.ac("MLX-272:AC7")
def test_a_key_only_sees_the_prices_of_its_models(app) -> None:
    model("qwen")
    model("secret")
    price()
    price("secret")
    key = person("Ana", "qwen")
    assert list(listed(app, key)) == ["qwen"]
    refused = app.get("/v1/models/secret", headers=key)
    assert refused.status_code == 404 and "pricing" not in refused.text


@pytest.mark.ac("MLX-272:AC1")
def test_a_new_price_is_in_the_list_at_once(app, client, django_user_model) -> None:
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    model("qwen")
    assert listed(app) == {"qwen": None}
    client.post("/usage/prices/save/", {"name": ["qwen"], "read-0": "3"})
    assert listed(app)["qwen"]["prompt"] == "0.000003"
    client.post("/usage/prices/currency/", {"currency": "USD"})
    assert listed(app)["qwen"]["currency"] == "USD"


# The cost of an answer


@pytest.mark.ac("MLX-272:AC4")
@pytest.mark.ac("MLX-272:AC5")
@pytest.mark.parametrize("path", QUESTIONS)
def test_a_whole_answer_gives_its_cost(app, upstream, usage_lines, path) -> None:
    model("qwen")
    price()
    upstream.answer["usage"] = USAGE
    answer = ask(app, path)
    usage = answer.json()["usage"]
    assert {name: usage[name] for name in COST} == COST
    assert usage["cost"] == counted(usage_lines)
    assert int(answer.headers["content-length"]) == len(answer.content)


@pytest.mark.ac("MLX-272:AC4")
def test_an_embedding_gives_its_cost(app, upstream, usage_lines) -> None:
    model("bge", "EMBEDDING")
    price("bge", read="0.1")
    upstream.answer["usage"] = {"prompt_tokens": 1000, "total_tokens": 1000}
    answer = app.post("/v1/embeddings", headers=ALL, json={"model": "bge", "input": "Hi"}).json()
    assert answer["usage"] == {"prompt_tokens": 1000, "total_tokens": 1000, "cost": 0.0001, "currency": "EUR"}


@pytest.mark.ac("MLX-272:AC4")
@pytest.mark.ac("MLX-272:AC5")
@pytest.mark.parametrize("path", QUESTIONS)
@pytest.mark.parametrize("pieces", [[END, COUNT], [{**END, "usage": USAGE}]], ids=["alone", "with the end"])
def test_a_streamed_answer_gives_its_cost_at_the_end(app, engine, usage_lines, path, pieces) -> None:  # noqa: F811
    model("qwen")
    price()
    engine(httpx.Response(200, stream=Stream(sse(said("He"), said("llo"), *pieces))))
    answer = ask(app, path, stream=True, stream_options={"include_usage": True})
    counts = [found for event in events(answer.text) if (found := (event.get("response") or event).get("usage"))]
    assert [{name: count[name] for name in COST} for count in counts] == [COST]
    assert counts[0]["cost"] == counted(usage_lines)
    assert "llo" in answer.text
    if path != "/v1/responses":
        assert answer.text.endswith("data: [DONE]\n\n")


@pytest.mark.ac("MLX-272:AC4")
def test_a_count_after_each_word_does_not_hold_the_words(app, engine, usage_lines) -> None:  # noqa: F811
    model("qwen")
    price()
    pieces = [said("He", usage=USAGE), said("llo", usage=USAGE), {**END, "usage": USAGE}]
    engine(httpx.Response(200, stream=Stream(sse(*pieces))))
    found = events(ask(app, stream=True, stream_options={"include_usage": True}).text)
    assert ["cost" in event["usage"] for event in found] == [False, False, True]


@pytest.mark.ac("MLX-272:AC5")
@pytest.mark.parametrize("stream", [False, True])
def test_a_cut_answer_costs_what_the_usage_page_counts(app, engine, usage_lines, stream) -> None:  # noqa: F811
    """Nadir stops the engine at the stop sequence: the count is an estimate, the same on both sides."""
    model("qwen", "MULTIMODAL")
    price()
    engine(httpx.Response(200, stream=Stream(sse(said("one "), said("two "), said("STOP three"), END, COUNT))))
    answer = ask(app, stop="STOP", stream=stream, **({"stream_options": {"include_usage": True}} if stream else {}))
    usage = events(answer.text)[-1]["usage"] if stream else answer.json()["usage"]
    assert usage["cost"] == counted(usage_lines) > 0
    assert "three" not in answer.text


@pytest.mark.ac("MLX-272:AC5")
@pytest.mark.parametrize("stream", [False, True])
def test_the_turns_of_the_tools_of_nadir_are_in_the_cost(app, upstream, usage_lines, monkeypatch, stream) -> None:
    from orchestrator.gateway.services import protected_chat

    model("qwen")
    price()
    upstream.answer["usage"] = USAGE

    async def two_turns(_target: Any, chat: Any, ask_once: Any) -> Any:
        await ask_once({**chat, "stream": False})
        return await ask_once(chat)

    monkeypatch.setattr(protected_chat, "ask_with_tools", two_turns)
    if stream:
        whole = upstream._reply
        monkeypatch.setattr(upstream, "_reply", lambda request: httpx.Response(200, stream=Stream(sse(said("Hi"), END, COUNT)))
                            if json.loads(request.content).get("stream") else whole(request))
    answer = ask(app, stream=stream, stream_options={"include_usage": True})
    usage = events(answer.text)[-1]["usage"] if stream else answer.json()["usage"]
    assert len(usage_lines) == 2
    assert usage["cost"] == counted(usage_lines) == 0.000984


@pytest.mark.ac("MLX-272:AC5")
def test_two_requests_do_not_add_up(app, upstream, usage_lines) -> None:
    model("qwen")
    price()
    upstream.answer["usage"] = USAGE
    assert [ask(app).json()["usage"]["cost"] for _ in range(2)] == [COST["cost"]] * 2


# What does not change


@pytest.mark.ac("MLX-272:AC6")
@pytest.mark.parametrize("stream", [False, True])
def test_nothing_else_changes_in_the_answer(app, engine, usage_lines, stream) -> None:  # noqa: F811
    model("qwen")
    options = {"stream": True, "stream_options": {"include_usage": True}} if stream else {}

    def answer() -> Any:
        whole = {"id": "a", "usage": USAGE, "choices": [{"index": 0, "message": {"content": "é"}, "finish_reason": "stop"}]}
        engine(httpx.Response(200, stream=Stream(sse(said("é", id="a"), END, COUNT))) if stream else httpx.Response(200, json=whole))
        found = ask(app, **options)
        return events(found.text) if stream else [found.json()]

    before = answer()
    price()
    after = answer()
    assert after[-1]["usage"] == {**USAGE, **COST}
    after[-1]["usage"] = USAGE
    assert after == before


@pytest.mark.ac("MLX-272:AC6")
def test_an_app_that_did_not_ask_for_the_count_does_not_receive_it(app, engine, usage_lines, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setenv("NADIR_GATEWAY_TELEMETRY_ENABLED", "true")
    model("qwen")
    price()
    engine(httpx.Response(200, stream=Stream(sse(said("Hi"), END, COUNT))))
    assert "usage" not in ask(app, stream=True).text


@pytest.mark.ac("MLX-272:AC4")
@pytest.mark.parametrize("other", [False, True], ids=["no price at all", "another model has one"])
def test_without_a_price_there_is_no_cost(app, upstream, usage_lines, other) -> None:
    model("qwen")
    if other:
        price("another")
        model("another")
    upstream.answer["usage"] = USAGE
    assert ask(app).json()["usage"] == USAGE


@pytest.mark.ac("MLX-272:AC4")
def test_a_free_model_costs_zero(app, upstream, usage_lines) -> None:
    model("qwen")
    price(read="0")
    upstream.answer["usage"] = USAGE
    assert ask(app).json()["usage"]["cost"] == 0


@pytest.mark.ac("MLX-272:AC6")
@pytest.mark.parametrize("stream", [False, True])
def test_a_cost_that_fails_does_not_stop_the_answer(app, engine, usage_lines, monkeypatch, stream) -> None:  # noqa: F811
    model("qwen")
    price()
    monkeypatch.setattr(costs, "cost_of_lines", lambda _lines: 1 / 0)
    reply = httpx.Response(200, stream=Stream(sse(said("Hi"), END, COUNT))) if stream else httpx.Response(200, json={"choices": [], "usage": USAGE})
    engine(reply)
    answer = ask(app, stream=stream, stream_options={"include_usage": True})
    assert (events(answer.text)[-1] if stream else answer.json())["usage"] == USAGE


@pytest.mark.ac("MLX-272:AC6")
def test_the_error_of_an_engine_that_stops_is_still_said(app, engine, usage_lines) -> None:  # noqa: F811
    model("qwen")
    price()
    engine(httpx.Response(200, stream=Stream(sse(said("Hi"), done=False), breaks=True)))
    assert "stopped before its end" in ask(app, stream=True).text


@pytest.mark.ac("MLX-272:AC8")
def test_the_example_of_the_guide_is_right() -> None:
    from django.conf import settings

    text = (settings.BASE_DIR / "docs/usage/prices-and-budgets.md").read_text(encoding="utf-8")
    usage = json.loads(text.split('"usage": ', 1)[1].split("```", 1)[0])
    assert usage == {**USAGE, **COST}
    assert '"input_cache_read": "0.00000002"' in text
