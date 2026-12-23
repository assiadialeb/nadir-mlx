"""Pages that stay simple to read, for people and for screen readers (MLX-182)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from orchestrator.tests.test_playground import rendered

pytestmark = pytest.mark.ticket("MLX-182")

TEMPLATES = Path(__file__).resolve().parents[1] / "templates"
PAGES = {str(path.relative_to(TEMPLATES)): path.read_text(encoding="utf-8") for path in TEMPLATES.rglob("*.html")}


@pytest.mark.ac("MLX-182:AC1")
@pytest.mark.parametrize(("text", "expected"), [
    ("- a\n    - b\n  - c\n- d", [["ul", ["li", "a", ["ul", ["li", "b"]], ["ul", ["li", "c"]]], ["li", "d"]]]),
    ("- a\n  1. b\n  - c", [["ul", ["li", "a", ["ol", ["li", "b"]], ["ul", ["li", "c"]]]]]),
    ("  - a\n- b", [["ul", ["li", "a"]], ["ul", ["li", "b"]]]),
    ("3. a\n4. b\nend", [["ol", {"start": 3}, ["li", "a"], ["li", "b"]], ["p", "end"]]),
])
def test_lists_in_lists_are_shown(text, expected) -> None:
    assert rendered(text) == expected


@pytest.mark.ac("MLX-182:AC2")
@pytest.mark.parametrize("name", sorted(PAGES))
def test_a_page_has_no_empty_title_or_button(name) -> None:
    empty = re.finditer(r"<(h[1-6]|button)\b([^>]*)>\s*</\1>", PAGES[name])
    # A switch has nothing to write inside: its name is in aria-label.
    assert not [found[0] for found in empty if "aria-label=" not in found[2]]


@pytest.mark.ac("MLX-182:AC2")
@pytest.mark.parametrize("name", sorted(PAGES))
def test_fields_say_what_the_browser_can_fill(name) -> None:
    fields = re.findall(r"<input\b[^>]*>", PAGES[name])
    assert not [field for field in fields if 'type="password"' in field and 'autocomplete="off"' in field]
    assert not [field for field in fields if 'type="checkbox"' in field and "autocomplete=" in field]


@pytest.mark.ac("MLX-182:AC2")
def test_the_list_of_tools_has_a_name() -> None:
    group = PAGES["orchestrator/playground.html"].split('id="chat-tools">')[1]
    assert group.lstrip().startswith('<legend class="sr-only">Tools</legend>')
