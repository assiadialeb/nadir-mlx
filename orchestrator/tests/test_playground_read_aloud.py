"""An answer of the Playground is read aloud (MLX-197)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model

from orchestrator.tests.test_playground import make_model, one_answer, send
from orchestrator.tests.test_playground_voice import FILE, SPOKEN

pytestmark = pytest.mark.ticket("MLX-197")

SCRIPTS = Path(__file__).resolve().parents[1] / "static/orchestrator/js"
START = """
const [scripts, input] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
class Node {
    constructor(name) { this.nodeName = name; this.childNodes = []; }
    append(...items) {
        this.childNodes.push(...items.map((item) => (item instanceof Node ? item : Object.assign(new Node('#text'), { text: item }))));
    }
    set textContent(value) { this.childNodes = []; this.append(value); }
    get textContent() { return this.text ?? this.childNodes.map((child) => child.textContent).join(''); }
    get lastChild() { return this.childNodes.at(-1); }
}
globalThis.document = { createElement: (name) => new Node(name.toUpperCase()) };
for (const script of scripts) (0, eval)(script);
"""
PARTS = "console.log(JSON.stringify(speechParts(renderMarkdown(input))));"
# A player that notes what happens. A sound lasts a moment; `input` says what goes wrong or when to stop.
PLAY = """
const log = [];
const control = new AbortController();
globalThis.Audio = class {
    constructor(src) { log.push(src.startsWith('data:audio/wav') ? 'unlock' : 'wrong'); }
    async play() {
        if (!this.src) return;
        if (input.refused) throw new Error('Not allowed.');
        const { src } = this;
        log.push(`play ${src}`);
        if (input.stopAt === src) setTimeout(() => control.abort(), 5);
        else setTimeout(() => (input.broken === src ? this.onerror() : this.onended()), 20);
    }
    pause() { log.push('pause'); }
};
const makeSound = async (part) => {
    log.push(`make ${part}`);
    if (input.failed === part) throw new Error('No sound.');
    return part;
};
readAloud(['a', 'b', 'c'], makeSound, control.signal, () => log.push('start'))
    .then(() => log.push('end'), (error) => log.push(error.message))
    .then(() => console.log(JSON.stringify(log)));
"""


def run(program: str, value: object) -> list[str]:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is not installed")
    scripts = [(SCRIPTS / name).read_text() for name in ("markdown.js", "read_aloud.js")]
    done = subprocess.run(
        [node, "-e", START + program], input=json.dumps([scripts, value]),
        capture_output=True, text=True, timeout=30, check=True,
    )
    return json.loads(done.stdout)


def read(text: str) -> str:
    return " ".join(run(PARTS, text))


@pytest.mark.ac("MLX-197:AC3")
@pytest.mark.parametrize(("text", "heard"), [
    ("## Title\n\nA **strong** and *light* word.", "Title. A strong and light word."),
    ("Before:\n\n```python\nprint('no')\n```\n\nAfter.", "Before: After."),
    ("See [the page](https://example.com/a_b) or https://example.com/x?y=1.", "See the page or ."),
    ("- One\n- Two\n  - Inside", "One. Two. Inside."),
    ("| Name | Age |\n|---|---|\n| Ana | 3 |", "Name, Age. Ana, 3."),
    ("Bravo 🎉 !\n\n---\n\nFin 👩‍💻", "Bravo ! Fin."),
    ("Line<br>next, use `my_name`.", "Line next, use my name."),
    ("Pi vaut 3.14 environ. C'est tout.", "Pi vaut 3.14 environ. C'est tout."),
])
def test_only_the_text_is_read(text, heard) -> None:
    assert read(text) == heard


@pytest.mark.ac("MLX-197:AC3")
@pytest.mark.parametrize("text", ["```\ncode\n```", "🎉", "---", "https://example.com/"])
def test_nothing_to_read(text) -> None:
    assert run(PARTS, text) == []


@pytest.mark.ac("MLX-197:AC4")
def test_a_long_answer_is_cut_between_sentences() -> None:
    sentence = "This sentence has exactly the same words as the others."
    parts = run(PARTS, " ".join([sentence] * 60))
    assert len(parts) > 3
    assert len(parts[0]) <= 200
    assert all(len(part) <= 600 and part.endswith(".") for part in parts)
    assert " ".join(parts) == " ".join([sentence] * 60)


@pytest.mark.ac("MLX-197:AC4")
@pytest.mark.parametrize("text", ["word " * 500, "x" * 2500])
def test_a_text_without_sentences_is_cut_too(text) -> None:
    parts = run(PARTS, text)
    assert all(len(part) <= 601 for part in parts)
    assert "".join(parts).replace(" ", "").rstrip(".") == text.replace(" ", "")


@pytest.mark.ac("MLX-197:AC4")
def test_the_next_part_is_made_while_one_plays() -> None:
    assert run(PLAY, {}) == [
        "unlock", "make a", "make b", "start", "play a", "make c", "play b", "play c", "end",
    ]


@pytest.mark.ac("MLX-197:AC2")
def test_a_stop_is_immediate() -> None:
    assert run(PLAY, {"stopAt": "b"})[-3:] == ["play b", "pause", "end"]


@pytest.mark.ac("MLX-197:AC5")
@pytest.mark.parametrize(("problem", "reason", "last"), [
    ({"failed": "b"}, "No sound.", "play a"),
    ({"broken": "a"}, "This sound cannot be played.", "play a"),
    ({"refused": True}, "Not allowed.", "start"),
])
def test_an_error_waits_for_its_turn(problem, reason, last) -> None:
    log = run(PLAY, problem)
    assert log[-1] == reason
    assert last in log
    assert "end" not in log


@pytest.mark.django_db
@pytest.mark.ac("MLX-197:AC1")
@pytest.mark.ac("MLX-197:AC6")
def test_the_page_has_what_the_button_needs(client) -> None:
    client.force_login(get_user_model().objects.create_user("listener"))
    make_model("awake", mode="TTS")
    make_model("sleeps", mode="TTS", status="STOPPED", port=11402, lifecycle="on_demand")
    html = client.get("/playground/").content.decode()
    options = {line.split('data-name="')[1].split('"')[0]: line for line in html.splitlines() if 'data-mode="TTS"' in line}
    assert "data-asleep" not in options["awake"]
    assert "data-asleep" in options["sleeps"]
    assert '<template id="chat-read"><button type="button" class="chat-read" aria-label="Read Aloud">' in html
    assert html.index("js/read_aloud.js") < html.index("js/playground.js")
    script = (SCRIPTS / "playground.js").read_text()
    assert "button.setAttribute('aria-label', button.title)" in script


@pytest.mark.django_db
@pytest.mark.ac("MLX-197:AC2")
def test_the_voice_is_the_one_of_the_server(client) -> None:
    client.force_login(get_user_model().objects.create_user("listener"))
    with one_answer(SPOKEN) as asked:
        _status, events = send(client, make_model("kokoro", mode="TTS"), text="Bonjour.", voice="", speed=None)
    assert set(json.loads(asked[0].content)) == {"model", "input", "response_format"}
    assert events[0]["sound"] == FILE
    assert "voice: '', speed: null" in (SCRIPTS / "playground.js").read_text()
