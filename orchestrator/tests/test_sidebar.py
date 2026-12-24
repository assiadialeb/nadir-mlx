"""The sidebar that collapses to its icons, and the link to the documentation (MLX-165, MLX-169)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.test import Client

from orchestrator.templatetags.models_folder import DOCUMENTATION_URL

pytestmark = pytest.mark.ticket("MLX-165")

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "orchestrator/static/orchestrator/js/sidebar.js"
PAGES = ["/servers/", "/models/", "/activity/", "/benchmark/", "/settings/"]


@pytest.fixture
def signed_in(db) -> Client:
    client = Client()
    client.force_login(get_user_model().objects.create_user("owner", is_staff=True))
    return client


# Pages


@pytest.mark.ac("MLX-165:AC1")
@pytest.mark.parametrize("path", PAGES)
def test_every_page_has_the_button_and_names_its_icons(signed_in, path) -> None:
    html = signed_in.get(path).content.decode()
    side = html[html.index('<aside class="app-side"'):html.index("</aside>")]
    toggle = re.search(r"<button[^>]*data-side-toggle[^>]*>", side)
    assert toggle and 'aria-expanded="true"' in toggle[0] and 'aria-label="Sidebar"' in toggle[0]
    links = re.findall(r'<a [^>]*class="app-link" title="(\w+)".*?<span class="app-label">(\w+)</span>', side, re.DOTALL)
    assert [title for title, _ in links] == ["Models", "Discover", "Playground", "Activity", "Benchmarks", "Protection", "Settings", "Documentation"]
    assert all(title == label for title, label in links)
    assert side.count('aria-current="page"') == 1


@pytest.mark.ac("MLX-165:AC3")
def test_the_choice_is_applied_before_the_page_is_drawn(signed_in) -> None:
    html = signed_in.get("/servers/").content.decode()
    script = re.search(r"<script[^>]*js/sidebar\.js[^>]*>", html)
    assert script and script.start() < html.index("</head>")
    assert not re.search(r"\b(defer|async|type)\b", script[0])


@pytest.mark.ac("MLX-165:AC5")
def test_the_address_the_theme_and_sign_out_are_behind_one_button(signed_in) -> None:
    html = signed_in.get("/servers/").content.decode()
    assert 'aria-controls="sidebar-more"' in html
    more = html[html.index('id="sidebar-more"'):html.index("</aside>")]
    assert all(text in more for text in ("Copy Address", "data-theme-select", "Sign out"))


# Documentation


@pytest.mark.ticket("MLX-169")
@pytest.mark.ac("MLX-169:AC1")
@pytest.mark.parametrize("path", PAGES)
def test_every_page_links_to_the_documentation(signed_in, path) -> None:
    link = re.search(rf'<a href="{re.escape(DOCUMENTATION_URL)}"[^>]*>', signed_in.get(path).content.decode())
    assert link and 'target="_blank"' in link[0] and 'rel="noopener"' in link[0]


@pytest.mark.ticket("MLX-169")
@pytest.mark.ac("MLX-169:AC3")
def test_the_app_and_the_documentation_site_use_the_same_address() -> None:
    assert f'"{DOCUMENTATION_URL}"' in (ROOT / "desktop/Sources/Nadir/Menus.swift").read_text()
    assert f"site_url: {DOCUMENTATION_URL}\n" in (ROOT / "mkdocs.yml").read_text()


# Behaviour of sidebar.js, run by Node with three elements

HARNESS = """
const [script, { store, isNarrow, isBlocked, steps }] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const run = {};
const on = (name, action) => { run[name] = action; };
const item = (selector) => {
    const classes = new Set();
    const attributes = {};
    return {
        classes,
        isFocused: false,
        focus() { this.isFocused = true; },
        classList: { toggle: (name, isOn) => (isOn ? classes.add(name) : classes.delete(name)) },
        setAttribute: (name, value) => { attributes[name] = String(value); },
        getAttribute: (name) => attributes[name] ?? null,
        closest: (wanted) => (wanted === selector ? items[selector] : null),
    };
};
const items = {};
for (const selector of ['html', 'page', '.app-foot', '[data-side-more]', '[data-side-toggle]']) items[selector] = item(selector);
const media = { matches: isNarrow, addEventListener: (_, action) => on('width', action) };
globalThis.matchMedia = () => media;
globalThis.addEventListener = on;
const guard = (action) => (...values) => { if (isBlocked) throw new Error('blocked'); return action(...values); };
Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: {
    getItem: guard((key) => store[key] ?? null), setItem: guard((key, value) => { store[key] = value; }),
} });
globalThis.document = {
    documentElement: items.html,
    addEventListener: on,
    querySelector: (selector) => {
        const [name, isOpen] = selector.split('[aria-expanded');
        return !isOpen || items[name].getAttribute('aria-expanded') === 'true' ? items[name] : null;
    },
};
const states = [];
const note = () => states.push({
    small: items.html.classes.has('side-small'),
    expanded: items['[data-side-toggle]'].getAttribute('aria-expanded') === 'true',
    more: items['.app-foot'].classes.has('app-foot--shown'),
});
(0, eval)(script);
note();
for (const [name, value] of steps) {
    if (name === 'click') run.click({ target: items[value] });
    if (name === 'key') run.keydown({ key: value });
    if (name === 'narrow') { media.matches = value; run.width(); }
    if (name === 'other-tab') { store['nadir-sidebar'] = value; run.storage({ key: 'nadir-sidebar' }); }
    note();
}
console.log(JSON.stringify({ states, store, focused: items['[data-side-more]'].isFocused }));
"""
TOGGLE, MORE = ["click", "[data-side-toggle]"], ["click", "[data-side-more]"]


def run_sidebar(*steps, store=None, narrow=False, blocked=False) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is not installed")
    page = {"store": store or {}, "isNarrow": narrow, "isBlocked": blocked, "steps": steps}
    done = subprocess.run(
        [node, "-e", HARNESS], input=json.dumps([SCRIPT.read_text(), page]),
        capture_output=True, text=True, timeout=30, check=True)
    return json.loads(done.stdout)


def _small(result: dict) -> list[bool]:
    assert all(state["expanded"] is not state["small"] for state in result["states"])
    return [state["small"] for state in result["states"]]


@pytest.mark.ac("MLX-165:AC6")
def test_the_button_collapses_then_opens() -> None:
    assert _small(run_sidebar(TOGGLE, TOGGLE)) == [False, True, False]


@pytest.mark.ac("MLX-165:AC3")
def test_the_choice_is_kept_and_shared_between_tabs() -> None:
    store = run_sidebar(TOGGLE)["store"]
    assert _small(run_sidebar(store=store)) == [True]
    assert _small(run_sidebar(["other-tab", "collapsed"], ["other-tab", "open"])) == [False, True, False]
    assert _small(run_sidebar(TOGGLE, TOGGLE, blocked=True)) == [False, True, False]


@pytest.mark.ac("MLX-165:AC4")
def test_a_small_window_collapses_without_changing_the_choice() -> None:
    result = run_sidebar(["narrow", True], ["narrow", False])
    assert _small(result) == [False, True, False]
    assert result["store"] == {}
    assert _small(run_sidebar(["narrow", False], store={"nadir-sidebar": "collapsed"}, narrow=True)) == [True, True]


@pytest.mark.ac("MLX-165:AC5")
def test_the_small_menu_opens_and_closes() -> None:
    result = run_sidebar(MORE, ["click", ".app-foot"], ["click", "page"], MORE, MORE, MORE, ["key", "Escape"], narrow=True)
    assert [state["more"] for state in result["states"]] == [False, True, True, False, True, False, True, False]
    assert result["focused"] is True
