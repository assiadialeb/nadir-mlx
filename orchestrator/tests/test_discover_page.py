"""The Discover page and the Settings page of the new design (MLX-159)."""

from __future__ import annotations

import re

import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from orchestrator import app_settings, mac_model_fit, secret_store
from orchestrator.models import ModelDownload
from orchestrator.ui_selectors import infer_hf_model_capabilities

pytestmark = [pytest.mark.ticket("MLX-159"), pytest.mark.django_db]

GIB = 1024**3


def _model(repo_id: str, billions: float, **values) -> dict:
    return {
        "id": repo_id, "tags": ["mlx"], "downloads": 71285, "likes": 47,
        "safetensors": {"total": int(billions * 1e9)}, **values,
    }


@pytest.fixture
def found(mocker) -> list[dict]:
    """What Hugging Face answers, on a Mac with 48 GB of memory."""
    profile = mac_model_fit.MacHardwareProfile(
        total_ram_bytes=48 * GIB, chip_label="Apple M4 Pro", bandwidth_class="medium", is_apple_silicon=True,
    )
    for module in ("ui_selectors", "mac_model_fit"):
        mocker.patch(f"orchestrator.{module}.load_mac_hardware_profile", return_value=profile)
    models = [
        _model("maker/Zeta-8B-4bit", 8, pipeline_tag="text-generation"),
        _model("maker/Alpha-200B-4bit", 200),
        _model("maker/Plain-7B", 7, tags=[]),
    ]
    mocker.patch("orchestrator.ui_selectors.huggingface_get").return_value.json.return_value = models
    return models


@pytest.fixture
def page(client):
    client.force_login(get_user_model().objects.create_user("discover-user", is_staff=True))

    def get(name: str = "models", **query: str) -> str:
        response = client.get(reverse(name), {"tab": "hub", **query} if name == "models" else query)
        assert response.status_code == 200
        return response.content.decode()
    return get


def _names(html: str) -> list[str]:
    return re.findall(r'class="hub-name"[^>]*>([^<]+)<', html)


def _facts(html: str, name: str) -> dict[str, str]:
    sheet = next(part for part in html.split("<dialog")[1:] if f">{name}</h2>" in part)
    return dict(re.findall(r"<dt>([^<]+)</dt><dd[^>]*>([^<]+)</dd>", sheet))


# Discover


def test_the_best_models_for_this_mac_come_first(found, page) -> None:
    html = page()
    assert _names(html) == ["Zeta-8B-4bit", "Alpha-200B-4bit", "Plain-7B"]
    assert "Good choices for your Mac" in html and "Apple M4 Pro, 48 GB of memory" in html
    assert 'value="mac_recommended" selected' in html


def test_another_order_can_be_chosen_and_is_kept_by_a_download(found, page) -> None:
    html = page(sort="name_asc")
    assert _names(html) == ["Alpha-200B-4bit", "Zeta-8B-4bit", "Plain-7B"]
    assert "3 models" in html and "Good choices" not in html
    assert html.count('<input type="hidden" name="sort" value="name_asc">') == 3


def test_a_card_says_if_the_model_suits_the_mac(found, page) -> None:
    html = page()
    assert "Fits this Mac · 3.7 GB" in html
    assert "Too large for this Mac · 93.1 GB" in html
    assert "Not made for MLX · " in html
    assert "It may not run in Nadir-MLX." in html


def test_the_details_keep_what_the_former_cards_showed(found, page) -> None:
    facts = _facts(page(), "Zeta-8B-4bit")
    assert facts.pop("Memory needed").startswith("About ")
    assert facts == {
        "This Mac": "Fits this Mac", "Download": "About 3.7 GB", "Can be used as": "Text",
        "Good for": "Text Generation", "Parameters": "8B", "Compression": "4-bit",
        "Support": "Support not known", "Several experts (MoE)": "No", "Downloads": "71,285", "Likes": "47",
    }


def test_a_model_of_unknown_size_is_not_said_to_fit(found, page) -> None:
    found[:] = [{"id": "maker/Mystery", "tags": ["mlx"]}]
    facts = _facts(page(), "Mystery")
    assert (facts["This Mac"], facts["Memory needed"], facts["Download"]) == ("Unknown",) * 3


@pytest.mark.parametrize(("status", "expected", "can_get"), [
    ("DOWNLOADING", "Downloading…", False), ("COMPLETED", "On this Mac", False), ("FAILED", "Download stopped", True),
])
def test_a_card_follows_its_download(found, page, status, expected, can_get) -> None:
    ModelDownload.objects.create(repo_id="maker/Zeta-8B-4bit", local_path="/x", status=status, error_message="No space left")
    html = page()
    assert expected in html
    assert ('value="maker/Zeta-8B-4bit"' in html) is can_get
    assert ("No space left" in html) is can_get


def test_choices_without_result_can_be_undone(found, page) -> None:
    assert "No model matches these choices." in page(cap="STT")
    found.clear()
    assert "No model found." in page()


def test_every_choice_is_in_the_search_form(found, page) -> None:
    form = re.search(r'<form method="GET".*?</form>', page(cap="TEXT", fits_mac="1"), re.DOTALL)[0]
    assert 'name="cap" value="TEXT" class="sr-only" checked' in form
    assert 'name="fits_mac" value="1" checked' in form
    assert {"tab", "q", "cap", "fits_mac", "mlx_community", "sort"} == set(re.findall(r'\bname="(\w+)"', form))


def test_a_vision_model_named_like_a_text_family_is_a_vision_model() -> None:
    name = "Qwen3-VL-8B-Instruct-4bit"
    assert infer_hf_model_capabilities(name, pipeline_tag="image-text-to-text")["supports_multimodal"]
    assert not infer_hf_model_capabilities("Qwen3-8B-4bit", pipeline_tag="text-generation")["supports_multimodal"]


# Settings


def test_every_setting_is_on_the_page_and_belongs_to_the_form(page) -> None:
    html = page("settings")
    for field in app_settings.FIELDS:
        tag = re.search(rf'<(?:input|select)[^>]*\bname="{field.key}"', html)
        assert tag and 'form="settings-form"' in tag[0], field.key
    assert re.search(r'id="settings-form"[^>]* hidden>', html)


def test_no_form_is_inside_another(page, monkeypatch) -> None:
    monkeypatch.setattr(secret_store, "keychain_available", lambda: True)
    monkeypatch.setattr(secret_store, "is_configured", lambda name: True)
    depth = 0
    for tag in re.findall(r"</?form\b", page("settings")):
        depth += 1 if tag == "<form" else -1
        assert depth in (0, 1)


def test_a_refused_value_stays_visible_with_the_save_button(page, client) -> None:
    html = client.post(reverse("settings"), {"NADIR_GATEWAY_PORT": "80"}).content.decode()
    assert re.search(r'id="settings-form"[^>]*(?<! hidden)>', html)
    assert re.search(r'<details class="card" id="advanced" open>', html)


@pytest.mark.parametrize(("slug", "end"), [("gateway", ""), ("mcp", "#advanced")])
def test_after_a_key_changes_the_page_shows_it(page, client, monkeypatch, slug, end) -> None:
    monkeypatch.setattr(secret_store, "keychain_available", lambda: True)
    monkeypatch.setattr(secret_store, "replace_secret", lambda name: "sample")
    monkeypatch.setattr(secret_store, "remove_secret", lambda name: None)
    for action in ("generate", "remove"):
        response = client.post(reverse(f"settings_key_{action}", args=[slug]))
        assert response.url == reverse("settings") + end
