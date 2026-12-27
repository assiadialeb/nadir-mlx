"""The specialized models on the Models page: found by the search, and connected to an app on every Mac (MLX-267)."""

from __future__ import annotations

import re
from unittest.mock import patch

import pytest
from django.urls import reverse

from orchestrator.model_rows import build_rows
from orchestrator.models import InferenceInstance
from orchestrator.tests.test_macs_details import SPECIAL, announce
from orchestrator.tests.test_macs_orders import boss, done, helper, managed, page_text

__all__ = ["boss", "done", "helper", "managed"]
pytestmark = [pytest.mark.ticket("MLX-267"), pytest.mark.django_db(transaction=True)]

CHATS = {"check": {"results": {}, "at": None, "is_waiting": False}}


def found(query: str) -> list[str]:
    models = [
        {"name": name, "repo_id": f"maker/{name}", "disk_size_bytes": 1, "has_launch_mode": True, "is_text": True}
        for name in ("Chat-4B", "Never-Ran")
    ]
    rows = build_rows(models, InferenceInstance.objects.all(), query=query)
    return [row["name"] for row in [*rows["available"], *rows["off"]]]


@pytest.mark.ac("MLX-267:AC1")
@pytest.mark.parametrize(("query", "expected"), [
    ("LEGAL", ["Chat-4B"]), ("helpdesk", ["Chat-4B"]), ("everyday", ["Chat-4B"]),
    ("chat-4b", ["Chat-4B"]), ("4b chat", ["Chat-4B"]), ("chat ran", []), ("maker/never", ["Never-Ran"]), ("nothing", []),
])
def test_ac1_the_search_reads_every_name(query, expected) -> None:
    InferenceInstance.objects.create(
        model_name="Chat-4B", port=11440, launch_mode="TEXT", status="STOPPED",
        server_config={"model_id": "everyday", "gateway_aliases": ["helpdesk"], "specialized": [SPECIAL]},
    )
    assert found(query) == expected


@pytest.mark.ac("MLX-267:AC2")
def test_ac2_each_name_of_another_mac_has_its_button(managed, boss) -> None:
    row = announce(managed, facts=CHATS, specialized=[SPECIAL], gateway_aliases=["helpdesk"])
    html = page_text(boss)
    assert set(re.findall(r'data-connect="([^"]+)"', html)) == {"chat", "legal"}
    assert 'aria-label="Connect an app to legal"' in html
    assert ">helpdesk</code>" in html
    answer = boss.post(
        reverse("connect_app"), {"server": row.pk, "name": "legal", "app": "opencode", "place": "mac"})
    assert answer.status_code == 200
    assert "legal" in answer.content.decode()


@pytest.mark.ac("MLX-267:AC2")
def test_ac2_no_button_when_the_name_cannot_be_used(managed, boss) -> None:
    announce(managed, facts=CHATS, specialized=[SPECIAL])
    InferenceInstance.anywhere.update(problem="They are not the same.")
    html = page_text(boss)
    assert ">legal</code>" in html
    assert "data-connect=" not in html


@pytest.mark.ac("MLX-267:AC1")
def test_ac1_the_same_words_find_a_model_of_another_mac(managed, boss) -> None:
    announce(managed, specialized=[SPECIAL])
    key = f'data-row="mac-{managed.there.pk}"'
    assert key in page_text(boss, q="laptop legal")
    assert key not in page_text(boss, q="laptop nothing")


@pytest.mark.ac("MLX-267:AC3")
@pytest.mark.parametrize("query", ["Qwen Flash", "flash qwen", "Qwen-Flash", "a word that only Hugging Face understands"])
def test_ac3_discover_shows_what_hugging_face_found(boss, query) -> None:
    item = {"id": "maker/Qwen3.8-Flash-Next-4bit", "tags": ["mlx"], "library_name": "mlx", "pipeline_tag": "text-generation"}
    with patch("orchestrator.ui_selectors._request_hf_models", return_value=[item]) as asked:
        html = boss.get(reverse("models"), {"tab": "hub", "q": query}).content.decode()
    assert asked.call_args.args[0] == query
    assert "maker/Qwen3.8-Flash-Next-4bit" in html
