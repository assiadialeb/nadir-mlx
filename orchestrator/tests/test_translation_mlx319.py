"""Models made to translate: one text, two languages, and nothing else (MLX-319)."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from django.urls import reverse

from orchestrator import engine_translation, model_check_runner
from orchestrator.benchmark_service import start_benchmark
from orchestrator.gateway.selectors import _gateway_target_from_instance, _nadir_model_metadata
from orchestrator.macs import engines
from orchestrator.mcp import specialized as mcp_specialized
from orchestrator.model_check import capabilities, check_summary
from orchestrator.model_utils import get_model_capabilities
from orchestrator.models import InferenceInstance
from orchestrator.playground import playground_models
from orchestrator.playground_translation import translation_requests
from orchestrator.server_config_schema import (
    get_fields_for_mode,
    own_fields_for_ui,
    parse_server_config_from_post,
    validate_and_normalize_server_config,
)
from orchestrator.specialized_models import SpecializedModel, checked_specialized
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import MULTIMODAL, gateway
from orchestrator.translation import Translation, known_code, languages_in, looks_like_translation, menu_of, translation_of
from orchestrator.ui_selectors import apply_installed_models_filters, parse_hf_model_from_api

pytestmark = [pytest.mark.ticket("MLX-319"), pytest.mark.django_db]

# As in the files of TranslateGemma.
TEMPLATE = """{%- set languages = {
    "de": "German", "en": "English", "fr": "French", "fr-CA": "French", "fr-BE": "French",
    "pt": "Portuguese", "pt-BR": "Portuguese", "fil-PH": "Filipino"
} %}{{ content[0]["source_lang_code"] }}{{ content[0]["target_lang_code"] }}"""
LANGUAGES = languages_in(TEMPLATE)
NAME = "translategemma-4b"
RED = "data:image/png;base64,iVBORw0KGgo="
PICTURE = {"type": "image_url", "image_url": {"url": RED}}


@pytest.fixture
def server(settings, tmp_path) -> InferenceInstance:
    settings.MODELS_DIR = str(tmp_path)
    folder = tmp_path / NAME
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "gemma3", "vision_config": {}}))
    (folder / "model.safetensors").write_bytes(bytes(2048))
    (folder / "chat_template.jinja").write_text(TEMPLATE)
    config = validate_and_normalize_server_config("MULTIMODAL", {
        "source_language": "en", "target_language": "de", "specialized": [{"name": "to-fr", "target_language": "fr"}],
    }, NAME)
    return InferenceInstance.objects.create(
        model_name=NAME, port=11440, status="RUNNING", launch_mode="MULTIMODAL", server_config=config)


@pytest.fixture
def engine(monkeypatch):
    engine = fake_engine.install(monkeypatch)
    engine.target = replace(MULTIMODAL, translation=Translation(LANGUAGES, "en", "de"))
    return engine


@pytest.fixture
def page(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("u", is_staff=True))
    return client


def ask(content, path="/v1/chat/completions", **fields):
    messages = [{"role": "user", "content": "Before"}, {"role": "assistant", "content": "B"}, {"role": "user", "content": content}]
    with gateway() as app:
        return app.post(f"http://testserver{path}", json={"model": "demo", "messages": messages, **fields})


def sent_codes(engine) -> tuple[str, str]:
    [message] = engine.sent["messages"]
    return message["source_lang_code"], message["target_lang_code"]


# --- The gateway ---


@pytest.mark.ac("MLX-319:AC1")
def test_ac1_an_app_gives_the_languages_in_its_message_or_beside_it(engine) -> None:
    part = {"type": "text", "text": "Hello", "source_lang_code": "fr", "target_lang_code": "pt_BR"}
    assert ask([part]).status_code == 200
    assert sent_codes(engine) == ("fr", "pt-BR")
    assert engine.sent["messages"][0]["content"] == "Hello"
    ask("Hello", source_lang_code="de", target_lang_code="en")
    assert sent_codes(engine) == ("de", "en")


@pytest.mark.ac("MLX-319:AC2")
def test_ac2_a_plain_message_uses_the_options_and_travels_alone(engine) -> None:
    answer = ask("Hello", tools=[{"type": "function", "function": {"name": "f"}}], max_tokens=50, stream=True)
    assert answer.status_code == 200
    assert sent_codes(engine) == ("en", "de")
    assert set(engine.sent) == {"model", "messages", "max_tokens", "temperature", "stream", "stream_options"}
    assert (engine.sent["temperature"], engine.sent["max_tokens"]) == (0, 50)


@pytest.mark.ac("MLX-319:AC2")
def test_ac2_the_other_chat_apis_translate_too(engine) -> None:
    with gateway() as app:
        for path, body in (
            ("/v1/messages", {"max_tokens": 9, "system": "Be kind", "messages": [{"role": "user", "content": "Hello"}]}),
            ("/v1/responses", {"input": "Hello", "instructions": "Be kind"}),
            ("/api/chat", {"messages": [{"role": "user", "content": "Hello"}], "stream": False}),
        ):
            assert app.post(f"http://testserver{path}", json={"model": "demo", **body}).status_code == 200
            assert engine.sent["messages"] == [
                {"role": "user", "content": "Hello", "source_lang_code": "en", "target_lang_code": "de"}]


@pytest.mark.ac("MLX-319:AC3")
def test_ac3_a_specialized_model_has_its_own_languages(engine, server) -> None:
    engine.target = replace(engine.target, special=SpecializedModel(name="to-fr", target_language="fr", max_tokens=70))
    ask("Hello")
    assert sent_codes(engine) == ("en", "fr")
    assert engine.sent["max_tokens"] == 70
    ask("Hello", target_lang_code="pt")
    assert sent_codes(engine) == ("en", "pt")
    with pytest.raises(ValueError, match="not the code of a language"):
        checked_specialized([{"name": "x", "source_language": "in English"}], [])


@pytest.mark.ac("MLX-319:AC4")
@pytest.mark.parametrize(("content", "fields", "words"), [
    ("Hello", {"target_lang_code": "xx"}, "does not know the language 'xx'"),
    ([{"type": "text", "text": "a"}, PICTURE], {}, "one text, or one image, at a time"),
    ([PICTURE, PICTURE], {}, "one text, or one image, at a time"),
    ("  ", {}, "one text, or one image, at a time"),
])
def test_ac4_what_the_model_refuses_has_a_clear_answer(engine, content, fields, words) -> None:
    answer = ask(content, **fields)
    assert answer.status_code == 400
    assert words in answer.json()["error"]["message"]
    assert engine.requests == []


@pytest.mark.ac("MLX-319:AC4")
def test_ac4_without_a_language_the_answer_says_where_to_choose_it(engine) -> None:
    engine.target = replace(engine.target, translation=Translation(LANGUAGES))
    message = ask("Hello").json()["error"]["message"]
    assert "source_lang_code: choose the language of the text in the options of 'demo'" in message


@pytest.mark.ac("MLX-319:AC4")
def test_ac4_the_protection_rules_apply(engine) -> None:
    engine.target = replace(engine.target, protection=("personal",))
    assert ask("Write to jane.doe@example.com").status_code == 200
    assert "jane.doe@example.com" not in json.dumps(engine.sent)


def test_a_region_that_the_model_does_not_know_is_the_language_alone() -> None:
    assert known_code("de-AT", LANGUAGES) == "de"
    assert known_code("FR_be", LANGUAGES) == "fr-BE"
    assert known_code(None, LANGUAGES) == ""


# --- The engine ---


@pytest.mark.ac("MLX-319:AC1")
def test_ac1_the_engine_writes_the_form_of_the_model(monkeypatch, server, settings, tmp_path) -> None:
    written = []
    openai = SimpleNamespace(
        _chat_message_to_prompt=lambda message: {"role": message["role"], "content": message["content"]}, apply_chat_template=None)
    utils = SimpleNamespace(get_chat_template=lambda _processor, messages, _generate: written.append(messages) or "prompt")
    monkeypatch.setitem(sys.modules, "mlx_vlm.server.openai", openai)
    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", utils)
    engine_translation.install_in_mlx_vlm(tmp_path / NAME)

    def write(message: dict, images: int = 0) -> dict:
        kept = openai._chat_message_to_prompt({"role": "user", **message})
        assert openai.apply_chat_template("processor", {}, [kept], num_images=images) == "prompt"
        [[sent]] = written[-1:]
        return sent["content"][0]

    codes = {"source_lang_code": "de", "target_lang_code": "fr"}
    assert write({"content": "Hallo<start_of_image>", **codes}) == {"type": "text", "text": "Hallo", **codes}
    assert write({"content": [{"type": "text", "text": ""}], **codes}, images=1) == {"type": "image", **codes}
    # The own questions of Nadir have no language.
    assert write({"content": "ok"}) == {"type": "text", "text": "ok", "source_lang_code": "en", "target_lang_code": "fr"}


def test_the_engine_of_another_model_does_not_change(tmp_path) -> None:
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    # Nothing is imported: mlx is not here in the tests.
    engine_translation.install_in_mlx_vlm(tmp_path)


# --- The kind, and its options ---


@pytest.mark.ac("MLX-319:AC6")
def test_ac6_the_model_is_known_by_its_files_and_has_its_icon(server, page, monkeypatch) -> None:
    monkeypatch.setattr("orchestrator.model_utils._mlx_lm_supports_config", lambda _config: True)
    monkeypatch.setattr("orchestrator.model_utils.supports_multimodal_mode", lambda _path: True)
    assert get_model_capabilities(NAME)["supports_text"] is False
    html = page.get(reverse("servers")).content.decode()
    assert "tile--translation" in html
    assert "Translate texts and images" in html
    assert "Translation" in page.get(reverse("servers"), {"cap": "TRANSLATION"}).content.decode()
    assert _nadir_model_metadata(server, {}, "RUNNING")["nadir"]["translates"] is True


@pytest.mark.ac("MLX-319:AC6")
def test_ac6_discover_knows_it_by_its_name(page, mocker) -> None:
    found = parse_hf_model_from_api({"id": "a/translategemma-4b-it-4bit", "tags": ["mlx"], "pipeline_tag": "image-text-to-text"}, {})
    other = parse_hf_model_from_api({"id": "a/gemma-4-4b-it-4bit", "tags": ["mlx"], "pipeline_tag": "image-text-to-text"}, {})
    assert apply_installed_models_filters([found, other], capability="TRANSLATION") == [found]
    assert found not in apply_installed_models_filters([found, other], capability="MULTIMODAL")
    assert not looks_like_translation("translategemma-4b-it-4bit_immersive-translate")
    search = mocker.patch("orchestrator.views.fetch_hf_models", return_value=[])
    page.get(reverse("models"), {"tab": "hub", "cap": "TRANSLATION"})
    assert search.call_args.args == ("translategemma",)


@pytest.mark.ac("MLX-319:AC2")
@pytest.mark.ac("MLX-319:AC7")
def test_ac2_ac7_the_options_are_two_languages_without_those_of_a_chat(server) -> None:
    fields = {field.name: field for field in get_fields_for_mode("MULTIMODAL", NAME)}
    assert not {"temp", "top_p", "enable_thinking", "thinking_budget", "summarize", "trust_remote_code"} & fields.keys()
    assert ("pt-BR", "Portuguese (Brazil)") in fields["target_language"].choices
    assert NAME in own_fields_for_ui([NAME])["MULTIMODAL"]
    assert "source_language" not in {field.name for field in get_fields_for_mode("MULTIMODAL", "another")}
    saved = parse_server_config_from_post({"config_source_language": "fr", "config_target_language": ""}, "MULTIMODAL", NAME)
    assert saved["source_language"] == "fr"
    assert "target_language" not in saved
    with pytest.raises(ValueError, match="invalid value"):
        parse_server_config_from_post({"config_source_language": "xx"}, "MULTIMODAL", NAME)


def test_the_menus_show_a_language_once() -> None:
    assert menu_of(LANGUAGES) == {
        "en": "English", "fil-PH": "Filipino", "fr": "French", "fr-CA": "French (Canada)",
        "de": "German", "pt": "Portuguese", "pt-BR": "Portuguese (Brazil)",
    }


@pytest.mark.ac("MLX-319:AC3")
@pytest.mark.ac("MLX-319:AC7")
def test_ac3_ac7_the_gateway_forgets_what_the_model_refuses(server, page) -> None:
    target = _gateway_target_from_instance(server)
    assert target.identity is None
    assert (target.translation.source_language, target.translation.target_language) == ("en", "de")
    chat = SpecializedModel(name="x", system_prompt="Be kind", reasoning="on", knows_date=True, target_language="fr")
    assert chat.only_translates() == SpecializedModel(name="x", target_language="fr")
    assert page.get(reverse("specialized", args=[server.pk])).json()["languages"]["pt-BR"] == "Portuguese (Brazil)"


@pytest.mark.ac("MLX-319:AC3")
def test_ac3_an_assistant_reads_and_sets_the_languages(server, monkeypatch) -> None:
    monkeypatch.setattr(mcp_specialized, "_check_allowed", lambda: None)
    answer = mcp_specialized.set_specialized(server, "to-pt", {"target_language": "pt"})
    assert [(item["name"], item["target_language"]) for item in answer["specialized_models"]] == [("to-fr", "fr"), ("to-pt", "pt")]


# --- The Playground, the check and the tests ---


@pytest.mark.ac("MLX-319:AC5")
def test_ac5_the_playground_has_two_menus(server, page) -> None:
    assert {(model["name"], model["mode"]) for model in playground_models()} == {(NAME, "TRANSLATION"), ("to-fr", "TRANSLATION")}
    html = page.get(reverse("playground")).content.decode()
    assert 'id="chat-source"' in html
    assert '<option value="pt-BR">Portuguese (Brazil)</option>' in html


@pytest.mark.ac("MLX-319:AC5")
def test_ac5_a_text_or_each_image_is_a_request(server) -> None:
    translation = translation_of(server)
    [request] = translation_requests({"text": "Hello", "source": "", "target": "fr"}, server, translation)
    assert request["messages"] == [{"role": "user", "content": "Hello"}]
    assert (request["source_lang_code"], request["target_lang_code"]) == ("en", "fr")
    requests = translation_requests({"images": [RED, RED], "special": "to-fr"}, server, translation)
    assert [request["messages"][0]["content"] for request in requests] == [[PICTURE], [PICTURE]]
    assert {(request["model"], request["target_lang_code"]) for request in requests} == {("to-fr", "fr")}


@pytest.mark.ac("MLX-319:AC5")
@pytest.mark.parametrize(("data", "words"), [
    ({"text": "a", "images": [RED]}, "not both"), ({"text": " "}, "Write a text first"), ({"text": "a", "target": "xx"}, "Choose the language"),
])
def test_ac5_a_mistake_is_explained_in_the_page(server, page, data, words) -> None:
    answer = page.post(reverse("playground_chat"), json.dumps({"model": server.pk, **data}), content_type="application/json")
    assert answer.status_code == 400
    assert words in answer.json()["error"]


@pytest.mark.ac("MLX-319:AC7")
def test_ac7_the_first_check_only_asks_for_a_translation(server) -> None:
    [(name, question)] = model_check_runner._questions(server)
    assert question.verdict(model_check_runner.Answer(text="Bonjour !")) is True
    assert name == "text"
    assert [row["label"] for row in check_summary(server, {})["rows"]] == ["Translates"]
    assert capabilities(server, {}) == {"tools": False, "json": False, "reasoning": False, "images": None}


@pytest.mark.ac("MLX-319:AC7")
def test_ac7_only_the_speed_is_tested_and_it_needs_the_languages(server, mocker) -> None:
    mocker.patch("orchestrator.benchmark_service._start_benchmark_thread")
    with pytest.raises(ValueError, match="only translates"):
        start_benchmark("INSTANCE", server.pk, None, None, "", {}, benchmark_kind="QUALITY")
    assert start_benchmark("INSTANCE", server.pk, None, None, "", {}).status == "PENDING"
    server.server_config.pop("target_language")
    server.save()
    with pytest.raises(ValueError, match="Choose the two languages"):
        start_benchmark("INSTANCE", server.pk, None, None, "", {})
    assert start_benchmark("INSTANCE", server.pk, None, None, "", {}, specialized="to-fr").status == "PENDING"


@pytest.mark.ac("MLX-319:AC6")
def test_ac6_another_mac_says_the_languages_of_its_model(server) -> None:
    [announced] = engines.my_engines()
    assert announced["facts"]["languages"]["pt-BR"] == "Portuguese (Brazil)"
