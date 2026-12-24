"""The summary of a long conversation in the Playground (MLX-200)."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest
from django.contrib.auth import get_user_model

from orchestrator import playground_summary
from orchestrator.tests.test_playground import END, PICTURE, STATIC, ask, delta, gateway, make_model, say

pytestmark = [pytest.mark.ticket("MLX-200"), pytest.mark.django_db]

WORDS = "word " * 60


@pytest.fixture
def page(client):
    client.force_login(get_user_model().objects.create_user("reader"))
    return client


@pytest.fixture
def model():
    server = make_model()
    server.server_config |= {"max_kv_size": 1000, "specialized": [
        {"name": "demo-short", "system_prompt": "Answer in one word."},
    ]}
    server.save()
    return server


def talk(exchanges: int, words: str = WORDS) -> list[dict]:
    return [
        item for number in range(exchanges)
        for item in (say(f"Question {number}", at="2026-12-24T16:00"), {"role": "assistant", "text": words})
    ]


def body(request) -> dict:
    return json.loads(request.content)


# --- The summary ---


@pytest.mark.ac("MLX-200:AC1")
@pytest.mark.ac("MLX-200:AC3")
def test_the_model_of_the_conversation_writes_the_summary(page, model) -> None:
    with gateway(delta(content="Ada wants "), delta(content="a house. "), END) as asked:
        status, events = ask(page, model, *talk(8), summarize=True, system="Be brief.")
    request = body(asked[0])
    assert (status, request["model"]) == (200, "demo-alias")
    assert [message["role"] for message in request["messages"]] == ["user"]
    assert (request["max_tokens"], request["reasoning_effort"]) == (250, "none")
    assert "Question 0" in request["messages"][0]["content"]
    assert [event for event in events if event] == [
        {"text": "Ada wants "}, {"text": "a house. "},
        {"summary": {"text": "Ada wants a house.", "count": 12, "is_shortened": True}},
    ]


@pytest.mark.ac("MLX-200:AC1")
def test_the_summary_takes_the_place_of_the_messages(page, model) -> None:
    with gateway(END) as asked:
        ask(page, model, {"role": "summary", "text": "Ada wants a house."}, say("Where?"), system="Be brief.")
    system, question = body(asked[0])["messages"]
    assert system == {"role": "system", "content": "Be brief."}
    assert question["role"] == "user"
    assert "Ada wants a house." in question["content"]
    assert question["content"].endswith("Where?")


def test_the_date_is_told_once_a_day_and_as_a_former_one(page, model) -> None:
    items = [*talk(6), say("Tomorrow", at="2026-12-25T08:00", images=[PICTURE]), *talk(6)]
    with gateway(END) as asked:
        ask(page, model, *items, summarize=True)
    question = body(asked[0])["messages"][0]["content"]
    assert question.count("[Written on Thursday 24 December 2026, 16:00]") == 2
    assert "[A picture]\n[Written on Friday 25 December 2026, 08:00]" in question
    assert "It is now" not in question


@pytest.mark.ac("MLX-200:AC5")
@pytest.mark.parametrize(("lines", "reason"), [
    ([END], "The model wrote nothing."),
    ([delta(content="word " * 3000), END], "The summary was not shorter than the messages."),
    ([delta(content="Ada"), delta(finish="length")], "The model did not finish its summary: it was too long."),
])
def test_a_summary_that_fails_gives_the_reason(page, model, lines, reason) -> None:
    with gateway(*lines):
        _, events = ask(page, model, *talk(8), summarize=True)
    assert events[-1] == {"error": reason}
    assert not [event for event in events if "summary" in event]


@pytest.mark.ac("MLX-200:AC5")
@pytest.mark.parametrize("messages", [[say("Hello")], None])
def test_nothing_is_asked_when_there_is_nothing_to_summarize(page, model, messages) -> None:
    with gateway(END) as asked:
        answer = page.post(
            "/playground/chat/", content_type="application/json",
            data={"model": model.pk, "messages": messages, "summarize": True},
        )
    assert (answer.status_code, asked) == (400, [])


@pytest.mark.ac("MLX-200:AC7")
def test_the_protection_rules_of_the_name_read_the_summary(page, model) -> None:
    blocked = {"error": {"code": "protection_blocked", "message": "A rule refused this request."}}
    with gateway(blocked, status=400) as asked:
        _, events = ask(page, model, *talk(8), summarize=True, special="demo-short")
    assert asked[0].url.path == "/v1/chat/completions"
    assert body(asked[0])["model"] == "demo-short"
    assert events == [{"error": "A rule refused this request.", "is_blocked": True}]


# --- By itself ---


@pytest.mark.ac("MLX-200:AC2")
def test_a_long_conversation_asks_for_a_summary_first(page, model) -> None:
    long = [*talk(12), say("And now?")]
    with gateway(delta(content="Hello"), END) as asked:
        assert ask(page, model, *long, can_summarize=True) == (200, [{"is_full": True}])
        assert not asked
        # Turned off, or already tried for this question.
        assert ask(page, model, *long, can_summarize=False)[1][0] == {"text": "Hello"}
        assert ask(page, model, *talk(4), say("And now?"), can_summarize=True)[1][0] == {"text": "Hello"}


@pytest.mark.ac("MLX-200:AC2")
def test_no_summary_when_it_would_not_help(page, model) -> None:
    with gateway(delta(content="Hello"), END):
        # A long question alone, then long instructions.
        assert ask(page, model, say("word " * 900), can_summarize=True)[1][0] == {"text": "Hello"}
        events = ask(page, model, *talk(5, "Yes."), say("?"), can_summarize=True, system="word " * 900)[1]
    assert events[0] == {"text": "Hello"}


@pytest.mark.ac("MLX-200:AC2")
def test_the_tools_and_the_special_instructions_count(page, model) -> None:
    request = {"messages": [say("Hi") | {"content": "word " * 500}]}
    data = {"messages": [*talk(12), say("?")]}
    assert not playground_summary.needs_summary(data, model, request)
    assert playground_summary.needs_summary(data, model, request | {"tools": [{"description": "word " * 200}]})


@pytest.mark.ac("MLX-200:AC2")
def test_without_a_known_limit_there_is_only_the_button(page) -> None:
    server = make_model()
    with gateway(delta(content="Hello"), END):
        assert ask(page, server, *talk(500), say("?"), can_summarize=True)[1][0] == {"text": "Hello"}
        assert "summary" in ask(page, server, *talk(8), summarize=True)[1][-1]
    html = page.get("/playground/").content.decode()
    assert "data-limit" not in html
    assert 'id="chat-summarize"' in html
    assert "Nadir does not know the limit of this model." in html


@pytest.mark.ac("MLX-200:AC2")
def test_the_answer_leaves_room_in_a_short_limit(page, model) -> None:
    with gateway(END) as asked:
        ask(page, model, say())
        ask(page, model, say(), max_tokens=600)
    assert [body(request)["max_tokens"] for request in asked] == [250, 600]
    assert "data-limit" in page.get("/playground/").content.decode()


# --- What the page shows ---

PAGE = """
const [script, program] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
class Node {
    constructor(name) { Object.assign(this, { name, children: [], dataset: {}, style: {}, parent: null, words: '', hidden: false }); }
    set textContent(words) { this.words = words; this.replaceChildren(); }
    get textContent() { return this.words + this.children.map((child) => child.textContent).join('|'); }
    setAttribute(name, value) { this[name] = value; }
    addEventListener(name, act) { this[name] = act; }
    focus() { globalThis.focused = this; }
    remove() { if (this.parent) this.parent.children = this.parent.children.filter((child) => child !== this); this.parent = null; }
    append(...nodes) { for (const node of nodes) this.insertBefore(node, null); }
    after(node) { this.parent.insertBefore(node, this.parent.children[this.parent.children.indexOf(this) + 1] ?? null); }
    insertBefore(node, next) {
        node.remove();
        this.children.splice(next ? this.children.indexOf(next) : this.children.length, 0, node);
        node.parent = this;
    }
    replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
    all() { return this.children.flatMap((child) => [child, ...child.all()]); }
    querySelectorAll(what) {
        const fits = { button: (n) => n.name === 'button', '.chat-text': (n) => n.className === 'chat-text' };
        return this.all().filter(fits[what] ?? ((n) => 'summaryActions' in n.dataset));
    }
    querySelector(what) { return this.querySelectorAll(what)[0]; }
}
globalThis.document = { createElement: (name) => new Node(name) };
globalThis.renderMarkdown = (text) => { const node = new Node('p'); node.textContent = text; return [node]; };
eval(script);
const list = new Node('div');
const say = (words) => { const node = new Node('p'); node.textContent = words; list.append(node); return node; };
const press = (label) => list.all().find((node) => node.name === 'button' && node.textContent === label).click();
const field = () => list.all().find((node) => node.name === 'textarea');
console.log(JSON.stringify(eval(program)));
"""


def shown(program: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    script = (STATIC / "conversation_summary.js").read_text()
    done = subprocess.run(
        [node, "-e", PAGE], input=json.dumps([script, program]), capture_output=True, text=True, check=True, timeout=30,
    )
    return json.loads(done.stdout)


START = """
say('one'); say('two'); const next = say('three');
const item = { role: 'summary', text: 'Ada wants a house.' };
const card = summaryCard(list, 'You asked for it.');
foldFormer(list, next, card); card.finish(item, true);
"""


@pytest.mark.ac("MLX-200:AC3")
def test_the_former_messages_stay_on_the_page() -> None:
    names, former, summary = shown(START + "[list.children.map((n) => n.name), list.children[0].textContent, card.node.textContent]")
    assert names == ["details", "section", "p"]
    assert former == "Summarized messages: the model no longer reads them|one|two"
    assert "Ada wants a house." in summary
    assert "A summary loses details" in summary
    assert "the model did not read them entirely" in summary


@pytest.mark.ac("MLX-200:AC3")
def test_the_user_corrects_the_summary() -> None:
    change = START + "press('Edit Summary'); field().value = {0}; press({1}); [item.text, Boolean(field())]"
    assert shown(change.replace("{0}", "' A flat. '").replace("{1}", "'Save'")) == ["A flat.", False]
    assert shown(change.replace("{0}", "'A flat.'").replace("{1}", "'Cancel'")) == ["Ada wants a house.", False]
    # An empty summary would lose everything.
    assert shown(change.replace("{0}", "'  '").replace("{1}", "'Save'")) == ["Ada wants a house.", True]


@pytest.mark.ac("MLX-200:AC3")
def test_a_summary_that_is_summarized_cannot_be_corrected() -> None:
    again = "press('Edit Summary'); const other = summaryCard(list, ''); foldFormer(list, null, other); other.finish({ text: 'New' }, false);"
    labels, texts = shown(START + again + """
        [list.all().filter((n) => n.name === 'button').map((n) => n.textContent), list.children.map((n) => n.name)]""")
    assert labels == ["Edit Summary"]
    assert texts == ["details", "section"]


@pytest.mark.ac("MLX-200:AC6")
def test_the_page_can_stop_a_summary_and_keeps_the_conversation() -> None:
    script = (STATIC / "playground.js").read_text()
    summarize = script.split("async function summarize(")[1].split("/** Before the question")[0]
    # Nothing changes before the summary is there, and the user did not stop.
    assert summarize.index("signal.throwIfAborted()") < summarize.index("conversation.splice(")
    assert "The conversation did not change." in summarize
    assert "control.signal)" in script.split("async function summarizeNow()")[1].split("\n    }\n")[0]
    assert "byId('chat-summarize').addEventListener('click', summarizeNow)" in script
