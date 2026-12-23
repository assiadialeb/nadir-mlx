"""Light, dark and system themes, with styles and font served by Nadir (MLX-150)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.test import Client

from orchestrator import app_access

pytestmark = pytest.mark.ticket("MLX-150")

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "orchestrator/static/orchestrator"
TEMPLATES = sorted((ROOT / "orchestrator/templates").rglob("*.html"))
CSS = (STATIC / "css/nadir.min.css").read_text()
REBUILD = "run scripts/build_css.sh and commit the result"

# Not styles: hooks for scripts, and classes of the page's own style sheet.
NOT_TAILWIND = {
    "group", "field-hint", "field-hint--warning", "custom-scrollbar",
    "category-checkbox", "copy-gateway-alias-btn", "gateway-alias-value",
}


@pytest.fixture
def signed_in(db) -> Client:
    client = Client()
    client.force_login(get_user_model().objects.create_user("theme-user", is_staff=True))
    return client


# Selector


def _selector(html: str) -> str:
    found = re.findall(r"<select data-theme-select.*?</select>", html, re.DOTALL)
    assert len(found) == 1
    return found[0]


@pytest.mark.ac("MLX-150:AC1")
@pytest.mark.parametrize("path", ["/servers/", "/models/", "/playground/", "/activity/", "/benchmark/", "/benchmark/history/", "/settings/"])
def test_every_page_offers_the_three_themes(signed_in, path) -> None:
    selector = _selector(signed_in.get(path).content.decode())
    assert re.findall(r'value="(\w+)"', selector) == ["light", "dark", "system"]
    assert re.findall(r'value="(\w+)" selected', selector) == ["system"]
    assert 'aria-label="Theme"' in selector


@pytest.mark.ac("MLX-150:AC1")
@pytest.mark.django_db
def test_the_sign_in_page_offers_the_themes() -> None:
    _selector(Client().get("/login/").content.decode())


@pytest.mark.ac("MLX-150:AC7")
@pytest.mark.django_db
def test_the_desktop_app_offers_the_themes(settings, monkeypatch) -> None:
    secret = "theme-app"
    settings.NADIR_APP_SECRET_SHA256 = hashlib.sha256(secret.encode()).hexdigest()
    monkeypatch.setattr(app_access, "_links", {})
    client = Client()
    link = client.post("/app/link/", HTTP_AUTHORIZATION=f"Bearer {secret}").json()["path"]
    html = client.get(link, follow=True).content.decode()
    _selector(html)
    assert "Sign out" not in html


# Behaviour of theme.js, run by Node with a minimal page

HARNESS = """
const fs = require('fs');
const [script, scenario] = JSON.parse(fs.readFileSync(0, 'utf8'));
const store = scenario.store;
const listeners = {};
const on = (name, run) => { (listeners[name] ??= []).push(run); };
const classes = new Set();
const select = { value: 'system', matches: () => true };
const posted = [];
const media = { matches: scenario.systemIsDark, addEventListener: (_, run) => on('media', run) };
globalThis.matchMedia = () => media;
globalThis.addEventListener = on;
globalThis.getComputedStyle = () => ({ getPropertyValue: (name) => (classes.has('dark') ? '1 2 3' : '4 5 6') });
globalThis.webkit = { messageHandlers: { theme: { postMessage: (choice) => posted.push(choice) } } };
Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: {
    getItem: (key) => { if (scenario.blocked) throw new Error('blocked'); return store[key] ?? null; },
    setItem: (key, value) => { if (scenario.blocked) throw new Error('blocked'); store[key] = value; },
} });
globalThis.document = {
    documentElement: { classList: { toggle: (name, isOn) => (isOn ? classes.add(name) : classes.delete(name)) } },
    querySelectorAll: () => [select],
    addEventListener: on,
};
let updates = 0;
globalThis.Chart = { defaults: {}, instances: { 0: { update: () => { updates += 1; } } } };
const state = () => ({ dark: classes.has('dark'), choice: select.value, chart: Chart.defaults.color });
const states = [];
(0, eval)(script);
states.push(state());
for (const [event, value] of scenario.events) {
    if (event === 'choose') { select.value = value; listeners.change.forEach((run) => run({ target: select })); }
    if (event === 'macos') { media.matches = value === 'dark'; listeners.media.forEach((run) => run()); }
    if (event === 'other-tab') { store['nadir-theme'] = value; listeners.storage.forEach((run) => run()); }
    states.push(state());
}
console.log(JSON.stringify({ states, store, posted, updates }));
"""


def run_theme(*events, store=None, system_is_dark=False, blocked=False) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is not installed")
    scenario = {"store": store or {}, "systemIsDark": system_is_dark, "blocked": blocked, "events": events}
    done = subprocess.run(
        [node, "-e", HARNESS],
        input=json.dumps([(STATIC / "js/theme.js").read_text(), scenario]),
        capture_output=True, text=True, timeout=30, check=True,
    )
    return json.loads(done.stdout)


def _dark(result: dict) -> list[bool]:
    return [state["dark"] for state in result["states"]]


@pytest.mark.ac("MLX-150:AC1")
def test_system_is_the_default() -> None:
    assert run_theme()["states"][0]["choice"] == "system"
    assert run_theme(store={"nadir-theme": "blue"})["states"][0]["choice"] == "system"


@pytest.mark.ac("MLX-150:AC2")
def test_system_follows_macos_while_the_page_is_open() -> None:
    assert _dark(run_theme(["macos", "dark"], ["macos", "light"])) == [False, True, False]
    assert _dark(run_theme(system_is_dark=True)) == [True]


@pytest.mark.ac("MLX-150:AC2")
def test_a_chosen_theme_ignores_macos() -> None:
    assert _dark(run_theme(["choose", "light"], ["macos", "dark"])) == [False, False, False]


@pytest.mark.ac("MLX-150:AC3")
def test_the_choice_is_kept() -> None:
    first = run_theme(["choose", "dark"])
    assert first["store"] == {"nadir-theme": "dark"}
    again = run_theme(store=first["store"])
    assert again["states"][0]["dark"] is True
    assert again["states"][0]["choice"] == "dark"


@pytest.mark.ac("MLX-150:AC3")
def test_other_tabs_follow_and_blocked_storage_still_works() -> None:
    assert _dark(run_theme(["other-tab", "dark"])) == [False, True]
    assert _dark(run_theme(["choose", "dark"], blocked=True)) == [False, True]


@pytest.mark.ac("MLX-150:AC5")
def test_open_charts_are_painted_again() -> None:
    result = run_theme(["choose", "dark"])
    assert [state["chart"] for state in result["states"]] == ["rgba(4, 5, 6, 1)", "rgba(1, 2, 3, 1)"]
    assert result["updates"] == 2


@pytest.mark.ac("MLX-150:AC7")
def test_the_app_window_is_told_the_choice() -> None:
    assert run_theme(["choose", "dark"], ["choose", "system"])["posted"] == ["system", "dark", "system"]


@pytest.mark.ac("MLX-150:AC4")
@pytest.mark.django_db
def test_the_theme_is_set_before_the_page_is_drawn() -> None:
    html = Client().get("/login/").content.decode()
    script = re.search(r"<script[^>]*js/theme\.js[^>]*>", html)
    assert script and script.start() < html.index("</head>")
    assert not re.search(r"\b(defer|async|type)\b", script[0])


# Colours


def _palette(selector: str) -> dict[str, tuple[int, ...]]:
    block = re.search(re.escape(selector) + r"\{(color-scheme:[^}]*)\}", CSS)
    assert block, selector
    return {
        name: tuple(int(value) for value in channels.split())
        for name, channels in re.findall(r"--([\w-]+):(\d+ \d+ \d+)", block[1])
    }


def _contrast(one: tuple[int, ...], other: tuple[int, ...]) -> float:
    def luminance(color: tuple[int, ...]) -> float:
        parts = [value / 255 for value in color]
        red, green, blue = (p / 12.92 if p <= 0.03928 else ((p + 0.055) / 1.055) ** 2.4 for p in parts)
        return 0.2126 * red + 0.7152 * green + 0.0722 * blue

    high, low = sorted((luminance(one), luminance(other)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.ac("MLX-150:AC5")
def test_dark_texts_are_readable() -> None:
    dark = _palette(":root.dark")
    neutral = ["white", "slate-50", "slate-100"]
    texts = [name for name in dark if re.fullmatch(r"\w+-(600|700|800|900)", name)]
    pairs = [(text, back) for text in texts for back in neutral]
    pairs += [(text, f"{text.split('-')[0]}-50") for text in texts]
    pairs += [(text, back) for text in ("slate-400", "slate-500", "muted") for back in neutral]
    pairs += [("chart-text", "white")]
    unreadable = {pair: round(_contrast(dark[pair[0]], dark[pair[1]]), 2) for pair in pairs
                  if _contrast(dark[pair[0]], dark[pair[1]]) < 4.5}
    assert not unreadable


@pytest.mark.ac("MLX-150:AC5")
def test_dark_chart_colours_stand_out() -> None:
    dark = _palette(":root.dark")
    series = [name for name in dark if name.startswith("chart-") and name not in ("chart-grid", "chart-axis")]
    assert len(series) > 5
    assert all(_contrast(dark[name], dark["white"]) >= 3 for name in series)


@pytest.mark.ticket("MLX-159")
@pytest.mark.ac("MLX-159:AC1")
def test_light_colours_are_those_of_the_approved_design() -> None:
    light = _palette(":root")
    assert light.keys() == _palette(":root.dark").keys()
    assert light["white"] == (255, 255, 255)
    assert light["slate-50"] == (245, 245, 247)
    assert light["slate-900"] == (29, 29, 31)
    assert light["indigo-600"] == (0, 98, 196)
    assert light["amber-700"] == (138, 82, 0)
    assert light["rose-700"] == (190, 18, 60)


@pytest.mark.ticket("MLX-159")
@pytest.mark.ac("MLX-159:AC1")
@pytest.mark.parametrize("theme", [":root", ":root.dark"])
def test_texts_are_readable_on_the_window_and_the_sidebar(theme) -> None:
    colours = _palette(theme)
    texts = ["slate-500", "slate-600", "slate-700", "slate-800", "slate-900", "indigo-600", "indigo-700",
             "rose-600", "amber-700"]
    unreadable = {(text, back): round(_contrast(colours[text], colours[back]), 2)
                  for text in texts for back in ("white", "slate-50", "side")
                  if _contrast(colours[text], colours[back]) < 4.5}
    assert not unreadable


# Styles and font served by Nadir


def _strings(source: str) -> list[str]:
    return [one or two for one, two in re.findall(r"'([^'\n]*)'|\"([^\"\n]*)\"", source)]


def _classes(html: str) -> set[str]:
    """Class names of a template: class attributes, classList calls and names built by scripts."""
    html = re.sub(r"\{#.*?#\}", " ", html)
    lists = []
    for value in re.findall(r'\bclass="((?:\{%.*?%\}|\{\{.*?\}\}|\$\{.*?\}|[^"])*)"', html, re.DOTALL):
        for script in re.findall(r"\$\{(.*?)\}", value):
            lists += [text for text in _strings(re.sub(r"[=!]==?\s*'[^']*'", "", script))]
        lists.append(re.sub(r"\{%.*?%\}|\{\{.*?\}\}|\$\{.*?\}", " ", value, flags=re.DOTALL))
    for call in re.findall(r"classList\.(?:add|remove|toggle)\(([^;]*?)\)", html):
        lists += [text for text in _strings(re.sub(r"[=!]==?\s*'[^']*'", "", call))]
    return {name for text in lists for name in text.split()}


def _python_classes() -> set[str]:
    names = set()
    for path in (ROOT / "orchestrator").glob("*.py"):
        for text in _strings(path.read_text()):
            if re.search(r"\b(bg|text|border)-[a-z]+-\d{2,3}\b", text):
                names |= set(text.split())
    return names


def _is_built(name: str) -> bool:
    escaped = re.sub(r"([^\w-])", r"\\\1", name)
    return re.search(re.escape("." + escaped) + r"(?![\w-])", CSS) is not None


def test_every_class_is_in_the_built_style_sheet() -> None:
    names = _python_classes()
    for template in TEMPLATES:
        names |= _classes(template.read_text())
    assert "bg-emerald-50" in names
    assert len(names) > 200
    missing = sorted(name for name in names - NOT_TAILWIND if not _is_built(name))
    assert not missing, REBUILD


def test_a_missing_class_is_noticed() -> None:
    found = _classes("""<p class="a {% if x == "y" %}b{% endif %} ${ok === 'no' ? 'c d' : 'e'}">
        <script>tag.classList.toggle('f', state === 'DONE')</script>""")
    assert found == {"a", "b", "c", "d", "e", "f"}
    assert _is_built("hover:text-rose-700")
    assert not _is_built("bg-lime-300")


def test_the_style_sheet_was_built_from_the_current_theme() -> None:
    source = b"".join((ROOT / "theme" / name).read_bytes() for name in ("tailwind.config.js", "nadir.css"))
    assert f"/* theme {hashlib.sha256(source).hexdigest()} */" in CSS, REBUILD


def test_pages_load_nothing_from_another_site() -> None:
    loads = re.compile(r"<(?:script|link|img|source|iframe)\b[^>]*(?:src|href)=[\"'](?:https?:)?//", re.IGNORECASE)
    assert not [path.name for path in TEMPLATES if loads.search(path.read_text())]
    assert not re.search(r"url\([\"']?(?:https?:)?//|@import", CSS)


def test_the_font_and_its_licence_are_included() -> None:
    fonts = re.findall(r"url\([\"']?([^)\"']+\.woff2)", CSS)
    assert len(fonts) == 2
    for font in fonts:
        assert (STATIC / "css" / font).resolve().read_bytes()[:4] == b"wOF2"
    assert "SIL Open Font License" in (STATIC / "fonts/Outfit-OFL.txt").read_text()
