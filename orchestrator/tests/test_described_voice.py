"""A voice that the user describes, with Qwen3-TTS VoiceDesign (MLX-220)."""

from __future__ import annotations

import re
from html import unescape

import pytest
from django.contrib.auth import get_user_model

from orchestrator import tts_server
from orchestrator.audio_models import LONGEST_DESCRIPTION, VOICE_DESCRIPTION_ENV, refusal
from orchestrator.downloader import start_model_download
from orchestrator.model_support import NOT_SUPPORTED, hub_support, not_supported_reason
from orchestrator.playground_voice import DESCRIPTIONS, speech_request
from orchestrator.server_config_schema import get_fields_for_mode
from orchestrator.server_manager import _get_launch_env, _prepare_model_for_launch, _tts_cli_args
from orchestrator.tests.company import ALL, model
from orchestrator.tests.monitoring_tool import connect, install_tool
from orchestrator.tests.test_playground_voice import make_model
from orchestrator.tests.test_voice_families import QWEN_VOICE, Voice, engine, folder, serve  # noqa: F401
from orchestrator.ui_selectors import list_installed_models

pytestmark = pytest.mark.ticket("MLX-220")
LOW = "Une femme, voix grave et calme."
SPEECH = "/v1/audio/speech"
TALKER = {**QWEN_VOICE["talker_config"], "spk_id": {}}
DESIGN = {**QWEN_VOICE, "tts_model_type": "voice_design", "talker_config": TALKER}


@pytest.fixture
def speak(folder, serve, monkeypatch):  # noqa: F811
    """The server of a described voice. ``kept``: the description of the options."""
    def start(kept: str = ""):
        monkeypatch.setenv(VOICE_DESCRIPTION_ENV, kept)
        voice = Voice()
        app = serve(tts_server, folder("design", DESIGN), voice)
        return voice, lambda **body: app.post(SPEECH, json={"input": "Bonjour.", **body})

    return start


@pytest.mark.ac("MLX-220:AC1")
def test_a_described_voice_starts_and_a_copied_one_does_not(folder) -> None:  # noqa: F811
    design, base = folder("design", DESIGN), folder("base", {**DESIGN, "tts_model_type": "base"})
    assert refusal(design) == ""
    _prepare_model_for_launch(str(design), "TTS")
    assert "copies the one of a recording" in refusal(base)


@pytest.mark.ac("MLX-220:AC2")
def test_the_options_have_a_description_in_place_of_the_list(folder) -> None:  # noqa: F811
    folder("design", DESIGN)
    folder("custom", QWEN_VOICE)
    names = {name: {field.name for field in get_fields_for_mode("TTS", name)} for name in ("design", "custom", "kokoro")}
    assert "voice_description" in names["design"] and not names["design"] & {"voice_id", "speaking_rate"}
    for other in ("custom", "kokoro"):
        assert "voice_id" in names[other] and "voice_description" not in names[other]


@pytest.mark.ac("MLX-220:AC2")
@pytest.mark.ac("MLX-220:AC10")
def test_the_description_of_the_options_is_not_in_the_command() -> None:
    config = {"voice_description": LOW}
    assert _get_launch_env("TTS", config)[VOICE_DESCRIPTION_ENV] == LOW
    assert LOW not in str(_tts_cli_args(config, {}))
    assert _get_launch_env("TTS", {})[VOICE_DESCRIPTION_ENV] == ""


@pytest.mark.ac("MLX-220:AC2")
@pytest.mark.ac("MLX-220:AC4")
def test_the_app_describes_the_voice_or_the_options_do(speak) -> None:
    voice, say = speak(LOW)
    assert say().status_code == 200
    assert say(instructions="A young man.", voice="alloy", language="en").status_code == 200
    asked = [{name: options.get(name) for name in ("instruct", "voice", "lang_code")} for _text, options in voice.asked]
    assert asked == [
        {"instruct": LOW, "voice": None, "lang_code": "french"},
        {"instruct": "A young man.", "voice": None, "lang_code": "english"},
    ]


@pytest.mark.ac("MLX-220:AC5")
@pytest.mark.parametrize(("sent", "reason"), [
    ({}, "Send it in 'instructions'"), ({"instructions": "  "}, "Send it in 'instructions'"),
    ({"instructions": "a" * (LONGEST_DESCRIPTION + 1)}, "too long"),
])
def test_without_a_good_description_the_model_is_not_asked(speak, sent, reason) -> None:
    voice, say = speak()
    answer = say(**sent)
    assert answer.status_code == 400
    assert reason in answer.text
    assert voice.asked == []


@pytest.mark.ac("MLX-220:AC6")
def test_a_long_text_is_cut_as_little_as_possible(speak) -> None:
    voice, say = speak(LOW)
    text = " ".join(f"Voici la phrase {number}, qui se termine ici." for number in range(60))
    say(input=text)
    parts = [part for part, _options in voice.asked]
    assert " ".join(parts) == text
    assert len(parts) == 2
    assert all(len(part) <= 1200 and options["max_tokens"] <= 2048 for part, options in voice.asked)


@pytest.mark.django_db
@pytest.mark.ac("MLX-220:AC3")
def test_the_playground_describes_the_voice(folder, client) -> None:  # noqa: F811
    folder("design", DESIGN)
    design = make_model("design", mode="TTS", port=1)
    client.force_login(get_user_model().objects.create_user("singer"))
    html = unescape(client.get("/playground/").content.decode())
    assert 'data-voices="design" data-described' in html
    assert 'id="chat-description"' in html
    assert all(text in html for text in DESCRIPTIONS)
    assert all(re.search("alto|baritone", text) and re.search(r"\d\d", text) for text in DESCRIPTIONS), "age and pitch"
    asked = {"text": "Bonjour", "voice": "ff_siwis", "speed": 2, "description": f" {LOW} "}
    request = speech_request(asked, design)
    assert request["instructions"] == LOW
    assert not request.keys() & {"voice", "speed", "lang_code"}
    assert "instructions" not in speech_request({**asked, "description": ""}, design)
    with pytest.raises(ValueError, match="too long"):
        speech_request({**asked, "description": "a" * (LONGEST_DESCRIPTION + 1)}, design)


@pytest.mark.django_db
@pytest.mark.ac("MLX-220:AC8")
@pytest.mark.parametrize("name", ["Qwen3-TTS-12Hz-1.7B-Base-8bit", "chatterbox-turbo-fp16"])
def test_a_voice_that_copies_is_refused_before_the_download(name, monkeypatch) -> None:
    monkeypatch.setattr("orchestrator.model_support.huggingface_get", lambda *_args, **_options: pytest.fail("asked"))
    assert hub_support(name, "TTS", {}) == NOT_SUPPORTED
    assert "copies the one of a recording" in not_supported_reason(name, {})
    with pytest.raises(ValueError, match="was not downloaded. This voice model has no voice of its own"):
        start_model_download(f"mlx-community/{name}")


@pytest.mark.ac("MLX-220:AC8")
@pytest.mark.parametrize("name", ["Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit", "Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit", "Kokoro-82M-4bit"])
def test_the_other_voices_can_be_downloaded(name) -> None:
    assert hub_support(name, "TTS", {}) != NOT_SUPPORTED


@pytest.mark.django_db
@pytest.mark.ac("MLX-220:AC8")
def test_the_models_page_says_why_a_voice_cannot_start(folder, client) -> None:  # noqa: F811
    folder("copy", {**DESIGN, "tts_model_type": "base"})
    folder("design", DESIGN)
    assert {row["name"]: row["has_launch_mode"] for row in list_installed_models()} == {"copy": False, "design": True}
    client.force_login(get_user_model().objects.create_user("boss", is_staff=True))
    assert "copies the one of a recording" in client.get("/servers/").content.decode()


@pytest.mark.django_db(transaction=True)
@pytest.mark.ac("MLX-220:AC10")
def test_the_description_is_not_sent_to_a_monitoring_tool(app, upstream, monkeypatch, settings, tmp_path, caplog) -> None:
    tool = install_tool(monkeypatch, settings, tmp_path)
    connect()
    model("voice", mode="TTS")
    app.post(SPEECH, headers=ALL, json={"model": "voice", "input": "Bonjour.", "instructions": LOW})
    assert len(tool.spans) == 1
    assert LOW.encode() not in tool.raw
    assert LOW not in caplog.text
