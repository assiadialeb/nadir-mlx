"""The Playground keeps the chosen model while it wakes up, and never changes it by itself (MLX-199)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model

from orchestrator.model_rows import build_rows
from orchestrator.models import InferenceInstance
from orchestrator.playground import playground_models
from orchestrator.tests.test_playground import END, ask, gateway, make_model

pytestmark = [pytest.mark.ticket("MLX-199"), pytest.mark.django_db]

LIVE = Path(__file__).resolve().parents[1] / "static/orchestrator/js/live.js"
# A menu as browsers make it: new options select the marked one, or else the first. `input` is
# what the page shows, then what each check brings, or {"choose": value} for a choice of the user.
MENU = """
const [script, [first, ...steps]] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
class Menu {
    constructor(options) { this.dataset = { live: 'models' }; this.replaceChildren(...options); }
    replaceChildren(...options) {
        this.options = options;
        this.selectedIndex = Math.max(options.findIndex((option) => option.selected), options.length ? 0 : -1);
    }
    get childNodes() { return this.options; }
    get innerHTML() { return JSON.stringify(this.options); }
    get value() { return this.options[this.selectedIndex]?.value ?? ''; }
    set value(value) { this.selectedIndex = this.options.findIndex((option) => option.value === value); }
    contains() { return false; }
}
const menu = new Menu(first);
let answer = '';
let check = null;
globalThis.document = {
    hidden: false, hasFocus: () => false, addEventListener: () => {},
    querySelector: () => null, querySelectorAll: () => [menu],
};
globalThis.location = { href: '/playground/' };
globalThis.fetch = async () => ({ ok: true, text: async () => answer });
globalThis.DOMParser = class {
    parseFromString(text) { return { querySelectorAll: () => [new Menu(JSON.parse(text))] }; }
};
globalThis.setInterval = (action) => { check = action; };
globalThis.addEventListener = () => {};
(0, eval)(script);
(async () => {
    const values = [];
    for (const step of steps) {
        if (step.choose !== undefined) menu.value = step.choose;
        else { answer = JSON.stringify(step); await check(); }
        values.push(menu.value);
    }
    console.log(JSON.stringify(values));
})();
"""


@pytest.fixture
def page(client):
    client.force_login(get_user_model().objects.create_user("waker"))
    return client


def sleeper(status: str = "STOPPED") -> InferenceInstance:
    server = make_model("sleeper", status=status, port=11401, lifecycle="on_demand")
    server.server_config["specialized"] = [{"name": "sleeper-code"}]
    server.save()
    return server


def menu(*values: str, selected: str = "") -> list[dict]:
    return [{"value": value, "selected": value == selected, "text": value} for value in values]


def follow(*steps) -> list[str]:
    """The choice of the menu after each step."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is not installed")
    done = subprocess.run(
        [node, "-e", MENU], input=json.dumps([LIVE.read_text(), steps]),
        capture_output=True, text=True, timeout=30, check=True,
    )
    return json.loads(done.stdout)


def options(html: str) -> dict[str, str]:
    """The options of the menu of models: what they send, and what they say."""
    models = html.split('id="chat-model"')[1].split("</select>")[0]
    return dict(re.findall(r'<option value="([^"]*)"[^>]*>([^<]*)', models))


@pytest.mark.ac("MLX-199:AC1")
def test_a_model_that_wakes_up_stays_in_the_menu_with_its_names(page) -> None:
    server = sleeper()
    keys = [str(server.pk), f"{server.pk}:sleeper-code"]
    for status, says in (("STOPPED", " (asleep)"), ("LOADING", " (starting…)"), ("RUNNING", "")):
        InferenceInstance.objects.filter(pk=server.pk).update(status=status)
        assert options(page.get("/playground/").content.decode()) == {
            keys[0]: f"sleeper{says}", keys[1]: f"sleeper-code{says}",
        }


@pytest.mark.ac("MLX-199:AC2")
def test_the_choice_stays_while_the_model_wakes_up() -> None:
    for choice in ("2", "2:code"):
        asleep, starting, running = (
            [{**option, "text": state} for option in menu("1", "2", "2:code")] for state in ("asleep", "starting", "")
        )
        assert follow(asleep, {"choose": choice}, starting, running) == [choice] * 3


@pytest.mark.ac("MLX-199:AC2")
def test_the_next_message_goes_to_the_model_that_wakes_up(page) -> None:
    make_model("first")
    server = sleeper("LOADING")
    with gateway(END) as asked:
        ask(page, server)
        ask(page, server, special="sleeper-code")
    assert [json.loads(request.content)["model"] for request in asked] == ["sleeper-alias", "sleeper-code"]


@pytest.mark.ac("MLX-199:AC3")
def test_a_model_that_did_not_start_leaves_the_menu(page) -> None:
    make_model("first")
    server = sleeper("FAILED")
    assert [model["name"] for model in playground_models()] == ["first"]
    html = page.get(f"/playground/?model={server.pk}").content.decode()
    assert '<option value="" selected disabled hidden>Choose a model</option>' in html
    assert 'id="chat-model-gone"' in html


@pytest.mark.ac("MLX-199:AC3")
def test_a_page_without_a_lost_choice_opens_on_a_model(page) -> None:
    server = make_model("first")
    for path in ("/playground/", f"/playground/?model={server.pk}"):
        assert "Choose a model" not in page.get(path).content.decode()


@pytest.mark.ac("MLX-199:AC3")
def test_a_choice_that_is_gone_is_not_replaced() -> None:
    both, one = menu("1", "2"), menu("1")
    # It comes back with its model, but not after another choice.
    assert follow(both, {"choose": "2"}, one, menu("1", "3"), both) == ["2", "", "", "2"]
    assert follow(both, {"choose": "2"}, one, {"choose": "1"}, both) == ["2", "", "1", "1"]
    # The first model that is turned on is chosen, as nothing was.
    assert follow(menu(""), one) == ["1"]


@pytest.mark.ac("MLX-199:AC3")
def test_a_menu_with_an_empty_choice_goes_back_to_it() -> None:
    """The one of Benchmarks: "Choose a model"."""
    assert follow(menu("", "1", "2"), {"choose": "2"}, menu("", "1", selected="1")) == ["2", ""]


@pytest.mark.ac("MLX-199:AC4")
@pytest.mark.parametrize(("status", "can_try"), [("STOPPED", True), ("LOADING", True), ("RUNNING", True), ("FAILED", False)])
def test_the_models_page_offers_the_playground(status, can_try) -> None:
    sleeper(status)
    model = {"name": "sleeper", "disk_size_bytes": 1, "disk_size_label": "1 B", "has_launch_mode": True}
    rows = build_rows([model], InferenceInstance.objects.all())
    assert [row["can_try"] for row in [*rows["available"], *rows["off"]]] == [can_try]
