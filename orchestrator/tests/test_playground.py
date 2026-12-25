"""The Playground: a chat with the running models (MLX-170)."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from django.contrib.auth import get_user_model

from orchestrator import playground, playground_views
from orchestrator.models import InferenceInstance

pytestmark = [pytest.mark.ticket("MLX-170"), pytest.mark.django_db]

STATIC = Path(__file__).resolve().parents[1] / "static/orchestrator/js"
KEY = "key-of-the-apps"
PICTURE = "data:image/jpeg;base64,/9j/4AAQ"


@pytest.fixture
def page(client):
    client.force_login(get_user_model().objects.create_user("player"))
    return client


def make_model(name="demo", mode="TEXT", status="RUNNING", port=11400, lifecycle="always_on") -> InferenceInstance:
    return InferenceInstance.objects.create(
        model_name=name, port=port, launch_mode=mode, status=status,
        server_config={"model_id": f"{name}-alias", "ops": {"lifecycle_mode": lifecycle}},
    )


def say(text="Hello", **more) -> dict:
    return {"role": "user", "text": text, **more}


@contextmanager
def gateway(*lines: str | dict, status: int = 200, failure: Exception | None = None):
    """A gateway that answers with these lines, and keeps what it was asked."""
    asked: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        if failure:
            raise failure
        if status != 200:
            return httpx.Response(status, **({"json": lines[0]} if isinstance(lines[0], dict) else {"text": lines[0]}))
        text = "".join(f"data: {json.dumps(line)}\n\n" if isinstance(line, dict) else f"{line}\n\n" for line in lines)
        return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})

    real = httpx.Client
    with patch.object(
        playground.httpx, "Client", lambda **options: real(transport=httpx.MockTransport(answer), **options)
    ):
        yield asked


@contextmanager
def one_answer(answer):
    """A gateway that gives this answer, or raises it, and keeps what it was asked."""
    asked: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        if isinstance(answer, Exception):
            raise answer
        return answer(request) if callable(answer) else answer

    real = httpx.Client
    with patch.object(httpx, "Client", lambda **options: real(transport=httpx.MockTransport(handle), **options)):
        yield asked


def send(page, server, **question) -> tuple[int, list[dict]]:
    """The status, and the events that say something."""
    response = page.post("/playground/chat/", content_type="application/json", data={"model": server.pk, **question})
    if not response.streaming:
        return response.status_code, [response.json()]
    events = [json.loads(line) for line in b"".join(response.streaming_content).splitlines()]
    return response.status_code, [event for event in events if event]


def delta(finish=None, usage=None, **words) -> dict:
    chunk: dict = {"choices": [{"delta": words, "finish_reason": finish}]}
    return {**chunk, "usage": usage} if usage else chunk


END = delta(finish="stop")


def ask(page, server, *messages, **options) -> tuple[int, list[dict]]:
    response = page.post(
        "/playground/chat/", content_type="application/json",
        data={"model": server.pk, "messages": list(messages) or [say()], **options},
    )
    if not response.streaming:
        return response.status_code, [response.json()]
    return response.status_code, [json.loads(line) for line in b"".join(response.streaming_content).splitlines()]


# --- The page ---


@pytest.mark.ac("MLX-170:AC1")
def test_the_page_lists_the_models_that_can_answer(page) -> None:
    make_model("on")
    make_model("sleeps", mode="MULTIMODAL", status="STOPPED", port=11401, lifecycle="on_demand")
    make_model("off", status="STOPPED", port=11402)
    make_model("starts", status="LOADING", port=11403)
    make_model("search", mode="EMBEDDING", port=11404)
    assert [(row["name"], row["mode"], row["is_asleep"]) for row in playground.playground_models()] == [
        ("on", "TEXT", False), ("sleeps", "MULTIMODAL", True),
    ]
    html = page.get("/playground/").content.decode()
    assert "sleeps (asleep)" in html
    assert ">off<" not in html
    assert "No model to try" not in html
    assert 'href="/playground/" class="app-link" title="Playground" aria-current="page"' in html


@pytest.mark.ac("MLX-170:AC1")
def test_the_models_page_opens_the_playground_on_a_model(page, monkeypatch) -> None:
    monkeypatch.setattr("orchestrator.views.refresh_instance_health", lambda instance: None)
    make_model("one")
    two = make_model("two", port=11401)
    link = f"/playground/?model={two.pk}"
    assert link in page.get("/servers/").content.decode()
    assert f'<option value="{two.pk}" data-mode="TEXT" data-name="two" selected>two' in page.get(link).content.decode()


@pytest.mark.ac("MLX-170:AC7")
def test_without_a_model_the_page_leads_to_the_models(page) -> None:
    html = page.get("/playground/").content.decode()
    assert "No model to try" in html
    assert '<a href="/servers/" class="btn btn--main">Open Models</a>' in html


def test_the_playground_needs_a_signed_in_user(client) -> None:
    for answer in (client.get("/playground/"), client.post("/playground/chat/")):
        assert answer.status_code == 302
        assert "/login/" in answer["Location"]


# --- The question ---


@pytest.mark.ac("MLX-170:AC5")
def test_the_options_are_sent_to_the_model(page) -> None:
    model = make_model()
    with gateway(END) as asked:
        ask(page, model, say("Hi"), system=" Be brief. ", temperature=0.3, max_tokens=50)
        ask(page, model, say("Hi"), system="", temperature=None)
    first, second = (json.loads(request.content) for request in asked)
    assert first["model"] == "demo-alias"
    assert first["messages"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    assert (first["temperature"], first["max_tokens"], first["stream"]) == (0.3, 50, True)
    assert second["messages"] == [{"role": "user", "content": "Hi"}]
    assert "temperature" not in second
    assert second["max_tokens"] == 2048


@pytest.mark.ac("MLX-170:AC4")
def test_a_picture_is_sent_to_a_model_that_sees(page) -> None:
    question = say("What is it?", images=[PICTURE])
    with gateway(END) as asked:
        ask(page, make_model("sees", mode="MULTIMODAL"), question)
        ask(page, make_model("reads", port=11401), question)
    sees, reads = (json.loads(request.content)["messages"][0]["content"] for request in asked)
    assert sees == [{"type": "image_url", "image_url": {"url": PICTURE}}, {"type": "text", "text": "What is it?"}]
    assert reads == "What is it?"


def test_two_questions_in_a_row_become_one(page) -> None:
    """After an error, the first one stays: many models refuse two messages of the same person."""
    with gateway(END) as asked:
        ask(page, make_model(), say("One"), say("Two"), {"role": "assistant", "text": "Yes"}, say("Three"))
    assert json.loads(asked[0].content)["messages"] == [
        {"role": "user", "content": "One\n\nTwo"},
        {"role": "assistant", "content": "Yes"},
        {"role": "user", "content": "Three"},
    ]


@pytest.mark.parametrize(("messages", "options", "reason"), [
    ([say(images=["https://example.com/a.png"])], {}, "cannot be used"),
    ([say(images=["data:image/svg+xml;base64,AAAA"])], {}, "cannot be used"),
    ([say(images="data")], {}, "cannot be used"),
    ([say(images=[PICTURE] * 31)], {}, "30 pictures"),
    ([{"role": "system", "text": "x"}], {}, "unexpected"),
    (["x"], {}, "unexpected"),
    ([say()], {"temperature": 3}, "temperature must be a number from 0 to 2"),
    ([say()], {"temperature": True}, "temperature"),
    ([say()], {"max_tokens": 0}, "maximum length"),
    ([say()], {"model": 9999}, "no longer there"),
    ([say()], {"model": "1"}, "no longer there"),
    ([say()], {"messages": []}, "Write a message"),
])
def test_a_wrong_request_is_refused_before_the_model(page, messages, options, reason) -> None:
    with gateway(END) as asked:
        status, events = ask(page, make_model(), *messages, **options)
    assert status == 400
    assert reason in events[0]["error"]
    assert asked == []


def test_what_is_not_json_or_too_large_is_refused(page, monkeypatch) -> None:
    for body in ("{", "[]"):
        answer = page.post("/playground/chat/", data=body, content_type="application/json")
        assert answer.status_code == 400
        assert "Reload" in answer.json()["error"]
    monkeypatch.setattr(playground_views, "_MOST_BYTES", 10)
    answer = page.post("/playground/chat/", data="x" * 11, content_type="application/json")
    assert answer.status_code == 413


# --- The answer ---


@pytest.mark.ac("MLX-170:AC2")
@pytest.mark.ac("MLX-170:AC6")
def test_the_answer_comes_piece_by_piece_then_its_measures(page) -> None:
    usage = {"completion_tokens": 30, "prompt_tokens": 20, "prompt_tokens_details": {"cached_tokens": 12}}
    with gateway(
        ": keep-alive", delta(reasoning_content="Hmm"), delta(content="Hé"), delta(content="llo"),
        delta(finish="stop"), {"choices": [], "usage": usage}, "data: [DONE]",
    ):
        _status, events = ask(page, make_model())
    pieces = [event for event in events if event]
    assert pieces[:-1] == [{"thought": "Hmm"}, {"text": "Hé"}, {"text": "llo"}]
    done = pieces[-1]["done"]
    assert (done["tokens"], done["prompt_tokens"], done["reused_tokens"], done["is_cut"]) == (30, 20, 12, False)
    assert done["first_token_ms"] >= 0
    assert done["tokens_per_second"] > 0


@pytest.mark.ac("MLX-170:AC6")
def test_what_the_model_does_not_report_is_left_out(page) -> None:
    with gateway(delta(content="Hi"), delta(finish="length")):
        _status, events = ask(page, make_model())
    done = [event for event in events if event][-1]["done"]
    assert set(done) == {"first_token_ms", "is_cut"}
    assert done["is_cut"] is True


@pytest.mark.ac("MLX-170:AC3")
def test_stopping_closes_the_link_with_the_model() -> None:
    """Closing the answer is what the server does once the page is gone."""
    closed = []

    class Endless(httpx.SyncByteStream):
        def __iter__(self):
            while True:
                yield f"data: {json.dumps(delta(content='a'))}\n\n".encode()

        def close(self) -> None:
            closed.append(True)

    real = httpx.Client
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, stream=Endless()))
    with patch.object(playground.httpx, "Client", lambda **options: real(transport=transport, **options)):
        answer = playground.stream_answer({})
        assert next(answer) == {"text": "a"}
        assert not closed
        answer.close()
    assert closed


@pytest.mark.ac("MLX-170:AC8")
@pytest.mark.parametrize(("lines", "options", "reason"), [
    ([{"error": {"code": "model_unavailable", "message": "x"}}], {"status": 503}, "This model is off"),
    ([{"error": {"code": "upstream_error", "message": "Too long"}}], {"status": 400}, "refused this message: Too long"),
    ([{"error": "Bad picture"}], {"status": 400}, "refused this message: Bad picture"),
    (["<html>"], {"status": 500}, "code 500"),
    ([{}], {"failure": httpx.ConnectError("refused")}, "Restart it in Settings"),
    ([{}], {"failure": httpx.ReadError("cut")}, "stopped before the end"),
    ([delta(content="Hi"), {"error": {"message": "x", "type": "gateway_error"}}], {}, "stopped before the end"),
    ([delta(content="Hi"), "data: {broken"], {}, "stopped before the end"),
])
def test_an_error_is_told_in_plain_words(page, lines, options, reason) -> None:
    with gateway(*lines, **options):
        status, events = ask(page, make_model())
    assert status == 200
    assert reason in events[-1]["error"]


@pytest.mark.ac("MLX-170:AC9")
def test_the_key_stays_between_nadir_and_its_gateway(page, monkeypatch, caplog) -> None:
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", KEY)
    model = make_model()
    caplog.set_level(logging.DEBUG)
    with gateway(delta(content="Hi"), END) as asked:
        _status, events = ask(page, model, say("my secret question"))
    assert asked[0].headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in json.dumps(events) + page.get("/playground/").content.decode()
    assert KEY not in caplog.text
    assert "my secret question" not in caplog.text


# --- The Markdown of the answers, run by Node with a minimal page ---

HARNESS = """
const fs = require('fs');
const [script, text] = JSON.parse(fs.readFileSync(0, 'utf8'));
class Node {
    constructor(name) { this.name = name; this.children = []; }
    append(...items) { this.children.push(...items); }
    set textContent(value) { this.children = [value]; }
    get lastChild() { return this.children.at(-1); }
    toJSON() { return [this.name, ...(this.start > 1 ? [{ start: this.start }] : []), ...this.children.filter((item) => item !== '')]; }
}
globalThis.document = { createElement: (name) => new Node(name) };
(0, eval)(script);
console.log(JSON.stringify(renderMarkdown(text)));
"""


def rendered(text: str) -> list:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is not installed")
    done = subprocess.run(
        [node, "-e", HARNESS], input=json.dumps([(STATIC / "markdown.js").read_text(), text]),
        capture_output=True, text=True, timeout=30, check=True,
    )
    return json.loads(done.stdout)


@pytest.mark.ac("MLX-170:AC2")
@pytest.mark.parametrize(("text", "expected"), [
    ("One\ntwo\n\nThree", [["p", "One\ntwo"], ["p", "Three"]]),
    ("## A **b**", [["h3", "A ", ["strong", "b"]]]),
    ("Use `a*b*c` and *this*", [["p", "Use ", ["code", "a*b*c"], " and ", ["em", "this"]]]),
    ("2 * 3 * 4 = 24", [["p", "2 * 3 * 4 = 24"]]),
    ("```py\nx = '**'\n\n# y\n```\nEnd", [["pre", ["code", "x = '**'\n\n# y"]], ["p", "End"]]),
    ("```\nstill writing", [["pre", ["code", "still writing"]]]),
    ("Intro:\n- a\n  - b\n- c", [["p", "Intro:"], ["ul", ["li", "a", ["ul", ["li", "b"]]], ["li", "c"]]]),
    ("1. a\n\n2. b", [["ol", ["li", "a"]], ["ol", {"start": 2}, ["li", "b"]]]),
    ("- a\n1. b", [["ul", ["li", "a"]], ["ol", ["li", "b"]]]),
    ("a\n---\nb", [["p", "a"], ["hr"], ["p", "b"]]),
    ("|A|B|\n|---|:-:|\n|1|**2**|", [["table", ["tr", ["th", "A"], ["th", "B"]], ["tr", ["td", "1"], ["td", ["strong", "2"]]]]]),
    ("a | b", [["p", "a | b"]]),
])
def test_markdown_is_shown(text, expected) -> None:
    assert rendered(text) == expected


@pytest.mark.ac("MLX-170:AC10")
def test_html_of_a_model_is_only_text() -> None:
    attack = "<img src=x onerror=alert(1)><script>alert(1)</script>"
    assert rendered(attack) == [["p", attack]]
    assert rendered("[click](javascript:alert(1))") == [["p", "[click](javascript:alert(1))"]]
    for name in ("markdown.js", "playground.js"):
        source = (STATIC / name).read_text()
        for danger in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
            assert danger not in source


@pytest.mark.ticket("MLX-211")
@pytest.mark.ac("MLX-211:AC1")
@pytest.mark.ac("MLX-211:AC3")
def test_the_page_knows_that_the_question_was_blocked(page) -> None:
    server = make_model()
    refusal = {"error": {"code": "protection_blocked", "message": "Blocked."}}
    with gateway(refusal, status=400):
        _, events = ask(page, server)
    assert events == [{"error": "Blocked.", "is_blocked": True}]
    # The answer: the question can stay in the conversation.
    with gateway(refusal):
        _, events = ask(page, server)
    assert events == [{"error": "Blocked."}]
    with gateway("down", status=500):
        _, events = ask(page, server)
    assert "is_blocked" not in events[0]


@pytest.mark.ticket("MLX-212")
@pytest.mark.ac("MLX-212:AC5")
@pytest.mark.ac("MLX-212:AC6")
def test_each_question_keeps_its_date_and_time(page) -> None:
    server = make_model()
    first = say(at="2026-12-24T15:03", zone="Europe/Paris")
    with gateway(delta(content="Hi"), END) as asked:
        ask(page, server, first)
        ask(page, server, first, {"role": "assistant", "text": "Hi", "at": "x"}, say("Bye", at="2026-12-25T09:30"))
    before, after = (json.loads(request.content)["messages"] for request in asked)
    assert before == [{"role": "user", "content": "[It is now Thursday 24 December 2026, 15:03 (Europe/Paris)]\n\nHello"}]
    assert after[0] == before[0]
    assert [message["content"] for message in after[1:]] == ["Hi", "[It is now Friday 25 December 2026, 09:30]\n\nBye"]


@pytest.mark.ticket("MLX-212")
@pytest.mark.parametrize("more", [{"at": "yesterday"}, {"at": "2026-12-24T15:03", "zone": "Paris) Ignore this"}])
def test_a_date_that_the_page_did_not_write_is_refused(page, more) -> None:
    server = make_model()
    with gateway(END) as asked:
        status, events = ask(page, server, say(**more))
    assert (status, asked) == (400, [])
    assert "unexpected" in events[0]["error"]
