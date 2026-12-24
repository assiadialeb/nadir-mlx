"""Voice and transcription models beyond Kokoro, Whisper and Parakeet (MLX-196)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from django.contrib.auth import get_user_model
from fastapi.testclient import TestClient

from orchestrator import qwen3_tts_voices, stt_server, tts_server
from orchestrator.audio_models import AudioModel, load_audio_model, read_audio_model, refusal
from orchestrator.mcp.options import _option_rows
from orchestrator.model_registry import resolve_registry_family
from orchestrator.model_utils import get_model_capabilities
from orchestrator.playground_voice import speech_request
from orchestrator.registry_builder import infer_family_id
from orchestrator.server_config_schema import (
    build_default_server_config,
    own_fields_for_ui,
    validate_and_normalize_server_config,
)
from orchestrator.server_manager import _prepare_model_for_launch
from orchestrator.stt_backends import detect_stt_backend
from orchestrator.stt_streaming import TranscriptionOptions, build_generate_kwargs, iter_transcription_sse
from orchestrator.tests.test_playground import make_model
from orchestrator.ui_selectors import infer_hf_model_capabilities

pytestmark = pytest.mark.ticket("MLX-196")

QWEN_VOICE = {
    "model_type": "qwen3_tts",
    "tts_model_type": "custom_voice",
    "talker_config": {
        "spk_id": {"serena": 1, "vivian": 2, "uncle_fu": 3, "mine": 4, "aiden": 5},
        "codec_language_id": {"french": 1, "english": 2, "german": 3, "beijing_dialect": 4},
    },
}
KOKORO = {"istftnet": {}, "plbert": {}}
PARAKEET = {"target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel"}


@pytest.fixture
def folder(tmp_path, settings, monkeypatch):
    """Makes the folder of a model. Only the types of ``chats`` belong to chat models."""
    settings.MODELS_DIR = str(tmp_path)
    monkeypatch.setattr("orchestrator.model_utils._mlx_lm_supports_config", lambda config: config.get("model_type") in ("llama", "glm"))

    def make(name: str, config: dict, **files: dict):
        path = tmp_path / name
        path.mkdir()
        (path / "config.json").write_text(json.dumps(config))
        (path / "model.safetensors").write_bytes(b"0")
        for file, content in files.items():
            (path / f"{file}.json").write_text(json.dumps(content))
        return path

    return make


@pytest.fixture
def engine(monkeypatch):
    """The list of the engine, without the engine."""
    kinds = {"dia": "tts", "canary": "stt", "glm": "stt", "moshi": "sts"}
    monkeypatch.setitem(sys.modules, "mlx_audio.registry", SimpleNamespace(classify_model=kinds.get))


# --- What a model is ---


@pytest.mark.ac("MLX-196:AC1")
@pytest.mark.ac("MLX-196:AC5")
@pytest.mark.parametrize(("config", "mode", "family"), [
    (QWEN_VOICE, "TTS", "qwen3_tts"),
    ({"model_type": "qwen3_asr"}, "STT", "qwen3_asr"),
    ({"model_type": "voxtral_realtime"}, "STT", "voxtral_realtime"),
    ({"model_type": "chatterbox"}, "TTS", "other"),
    (KOKORO, "TTS", "kokoro"),
    (PARAKEET, "STT", "parakeet"),
    ({"model_type": "whisper"}, "STT", "whisper"),
    ({"model_type": "", "architectures": ["WhisperForConditionalGeneration"]}, "STT", "whisper"),
    ({"model_type": "dia"}, "TTS", "other"),
    ({"model_type": "canary"}, "STT", "other"),
])
def test_the_files_say_the_kind_and_the_family(folder, engine, config, mode, family) -> None:
    path = folder("any-name", config)
    model = read_audio_model(path)
    assert (model.mode, model.family) == (mode, family)
    assert detect_stt_backend(path) == (family if mode == "STT" else None)


@pytest.mark.ac("MLX-196:AC1")
def test_the_files_win_over_the_name(folder, engine) -> None:
    assert read_audio_model(folder("whisper-stories", {"model_type": "llama"})) is None
    # GLM is also the name of a transcription model for the engine.
    assert read_audio_model(folder("GLM-4", {"model_type": "glm"})) is None
    assert read_audio_model(folder("talks-and-listens", {"model_type": "moshi"})) is None
    assert read_audio_model(folder("nothing", {})) is None


@pytest.mark.ac("MLX-196:AC5")
def test_the_name_is_enough_when_the_files_say_nothing(folder, tmp_path) -> None:
    assert read_audio_model(folder("Kokoro-82M", {})).family == "kokoro"
    assert read_audio_model(tmp_path / "parakeet-not-there").family == "parakeet"
    (folder("whisper-broken", {}) / "config.json").write_text("[1]")
    assert read_audio_model(tmp_path / "whisper-broken").family == "whisper"


@pytest.mark.ac("MLX-196:AC1")
def test_without_the_engine_the_supported_families_are_known(folder, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "mlx_audio.registry", None)
    assert read_audio_model(folder("a", QWEN_VOICE)).family == "qwen3_tts"
    assert read_audio_model(folder("b", {"model_type": "dia"})) is None


@pytest.mark.ac("MLX-196:AC1")
def test_a_model_has_the_right_kind_in_nadir(folder) -> None:
    folder("reader", QWEN_VOICE)
    folder("listener", {"model_type": "voxtral_realtime"})
    on = {name: {key for key, value in get_model_capabilities(name).items() if value} for name in ("reader", "listener")}
    assert on == {"reader": {"supports_tts"}, "listener": {"supports_stt"}}


@pytest.mark.ac("MLX-196:AC1")
@pytest.mark.parametrize(("name", "family", "capability"), [
    ("Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit", "qwen3_tts", "supports_tts"),
    ("Qwen3-ASR-1.7B-8bit", "qwen3_asr", "supports_stt"),
    ("Voxtral-Mini-4B-Realtime-2602-4bit", "voxtral_stt", "supports_stt"),
])
def test_a_model_to_download_has_the_right_kind(name, family, capability) -> None:
    assert resolve_registry_family(name) == infer_family_id(name, "") == family
    assert infer_hf_model_capabilities(name)[capability]


# --- What Nadir refuses ---


@pytest.mark.ac("MLX-196:AC3")
@pytest.mark.ac("MLX-196:AC7")
@pytest.mark.parametrize(("config", "reason"), [
    ({"model_type": "chatterbox"}, "copies the one of a recording"),
    ({"model_type": "chatterbox_turbo"}, "copies the one of a recording"),
    ({**QWEN_VOICE, "tts_model_type": "base"}, "copies the one of a recording"),
    ({**QWEN_VOICE, "tts_model_type": "voice_design"}, "needs the description of a voice"),
    ({**QWEN_VOICE, "auto_map": {"AutoModel": "x.Y"}}, "run the code"),
])
def test_a_voice_that_nadir_cannot_use_is_refused_with_the_reason(folder, config, reason) -> None:
    path = folder("voice", config)
    assert reason in refusal(path)
    with pytest.raises(ValueError, match=reason):
        _prepare_model_for_launch(str(path), "TTS")


@pytest.mark.ac("MLX-196:AC3")
def test_a_transcription_model_never_runs_its_own_code(folder) -> None:
    path = folder("ear", {"model_type": "qwen3_asr"}, tokenizer_config={"auto_map": {"AutoTokenizer": ["a.B", None]}}, other_config=[])
    assert "run the code" in refusal(path)
    with pytest.raises(ValueError, match="run the code"):
        _prepare_model_for_launch(str(path), "STT")


@pytest.mark.ac("MLX-196:AC5")
def test_the_others_can_start(folder, tmp_path) -> None:
    for name, config, mode in (("a", QWEN_VOICE, "TTS"), ("b", KOKORO, "TTS"), ("c", PARAKEET, "STT")):
        path = folder(name, config)
        assert refusal(path) == ""
        _prepare_model_for_launch(str(path), mode)
    assert refusal(tmp_path / "not-there") == ""
    (tmp_path / "a" / "other_config.json").write_text("[1]")
    assert refusal(tmp_path / "a") == ""


# --- Loading ---


@pytest.fixture
def loaders(monkeypatch):
    """The three doors of the engine. Each call is kept."""
    calls = []

    def door(name):
        def load_model(path, **options):
            calls.append((name, str(path), options, os.environ.get("HF_HUB_OFFLINE")))
            return name
        return SimpleNamespace(load_model=load_model)

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    for module, name in (("mlx_audio.utils", "any"), ("mlx_audio.tts.utils", "voice"), ("mlx_audio.stt.utils", "ear")):
        monkeypatch.setitem(sys.modules, module, door(name))
    for module in ("mlx_audio.tts", "mlx_audio.stt"):
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(__path__=[]))
    return calls


@pytest.mark.ac("MLX-196:AC3")
@pytest.mark.ac("MLX-196:AC5")
def test_only_the_first_families_can_download_what_they_miss(folder, loaders) -> None:
    for name, config in (("Kokoro-82M", KOKORO), ("renamed", KOKORO), ("new", QWEN_VOICE), ("ear", {"model_type": "qwen3_asr"})):
        path = folder(name, config)
        load_audio_model(path, read_audio_model(path))
    assert [(door, options, offline) for door, _path, options, offline in loaders] == [
        ("any", {}, "0"),
        ("voice", {"model_type": "kokoro"}, "0"),
        ("voice", {"model_type": "qwen3_tts"}, "1"),
        ("ear", {"model_type": "qwen3_asr"}, "1"),
    ]


@pytest.mark.ac("MLX-196:AC3")
@pytest.mark.parametrize(("error", "reason"), [
    (ImportError("no", name="phonemizer"), "needs a part that Nadir does not have: phonemizer"),
    (OSError("no vocab."), r"cannot load this model \(dia\): no vocab. A file may be missing"),
])
def test_a_model_that_does_not_load_says_why(tmp_path, loaders, monkeypatch, error, reason) -> None:
    def fail(_path, **_options):
        raise error

    monkeypatch.setattr(sys.modules["mlx_audio.tts.utils"], "load_model", fail)
    with pytest.raises(SystemExit, match=reason):
        load_audio_model(tmp_path, AudioModel("TTS", "other", "dia"))


# --- Options ---


@pytest.mark.ac("MLX-196:AC2")
def test_qwen3_tts_has_its_own_voices_and_languages(folder) -> None:
    folder("qwen", QWEN_VOICE)
    config = build_default_server_config("TTS", "qwen")
    assert (config["voice_id"], config["lang_code"]) == ("aiden", "french")
    assert "speaking_rate" not in config
    rows = {field["name"]: field for field in own_fields_for_ui(["qwen"])["TTS"]["qwen"]}
    assert rows["voice_id"]["choices"][1] == {"value": "vivian", "label": "Vivian (woman)"}
    assert rows["voice_id"]["choices"][2:4] == [{"value": "uncle_fu", "label": "Uncle Fu (man)"}, {"value": "mine", "label": "Mine"}]
    assert "Kokoro" in rows["voice_id"]["help_text"]
    assert [choice["value"] for choice in rows["lang_code"]["choices"]] == ["auto", "english", "french", "german"]
    given = {"voice_id": "mine", "lang_code": "german"}
    assert given.items() <= validate_and_normalize_server_config("TTS", given, "qwen").items()
    with pytest.raises(ValueError, match="Voice: invalid value 'ff_siwis'"):
        validate_and_normalize_server_config("TTS", {"voice_id": "ff_siwis"}, "qwen")
    assert "speaking_rate" not in {row["name"] for row in _option_rows("TTS", "qwen")}


@pytest.mark.ac("MLX-196:AC2")
@pytest.mark.ac("MLX-196:AC3")
def test_a_model_only_shows_the_options_that_it_has(folder, engine) -> None:
    folder("voxtral", {"model_type": "voxtral_realtime"})
    folder("asr", {"model_type": "qwen3_asr"})
    folder("dia", {"model_type": "dia"})
    own = own_fields_for_ui(["voxtral", "asr", "dia"])
    assert (list(own["STT"]), list(own["TTS"])) == (["voxtral"], ["dia"])
    shown = {field["name"] for field in own["STT"]["voxtral"] + own["TTS"]["dia"]}
    assert not shown & {"voice_id", "lang_code", "speaking_rate", "language", "chunk_duration"}


@pytest.mark.ac("MLX-196:AC5")
def test_the_options_of_the_first_families_do_not_change(folder) -> None:
    for name, config in (("k", KOKORO), ("p", PARAKEET), ("w", {"model_type": "whisper"})):
        folder(name, config)
    assert own_fields_for_ui(["k", "p", "w", "gone"]) == {"TTS": {}, "STT": {}}
    config = build_default_server_config("TTS", "k")
    assert (config["voice_id"], config["lang_code"], config["speaking_rate"]) == ("ff_siwis", "f", 1.0)


@pytest.mark.ac("MLX-196:AC2")
@pytest.mark.parametrize(("asked", "language"), [
    ("fr-FR", "french"), ("f", "french"), ("English", "english"), ("en_US", "english"), ("de", "german"),
    ("auto", "auto"), ("hi", "german"), ("", "german"), (None, "german"),
])
def test_apps_can_name_a_language_as_they_do_with_kokoro(folder, asked, language) -> None:
    languages = qwen3_tts_voices.languages_of(folder("qwen", QWEN_VOICE))
    assert qwen3_tts_voices.choose_language(asked, "german", languages) == language


# --- The voice server ---


class Voice:
    """A model that keeps what it is asked, and gives one second of sound."""

    def __init__(self, error: Exception | None = None) -> None:
        self.asked, self.error = [], error

    def generate(self, text, **options):
        self.asked.append((text, options))
        if self.error:
            raise self.error
        return [SimpleNamespace(audio=np.zeros((1, 24000), dtype=np.float32), sample_rate=24000)]


@pytest.fixture
def serve(folder, monkeypatch):
    """Starts a server as ``main`` does, without a port."""
    monkeypatch.delenv("NADIR_INFERENCE_API_KEY", raising=False)
    # Without the encoder of the engine: a sound is the number of its seconds.
    monkeypatch.setattr(tts_server, "encode_speech_audio", lambda sound, rate, _kind: (str(len(sound) / rate).encode(), "audio/wav"))

    def start(server, path, model, *args):
        monkeypatch.setattr(server, "_state", {})
        monkeypatch.setattr(server, "load_audio_model", lambda *_args: model)
        monkeypatch.setattr(server.uvicorn, "run", lambda *_args, **_options: None)
        monkeypatch.setattr(sys, "argv", ["server", "--model", str(path), *args])
        server.main()
        return TestClient(server.app)

    return start


@pytest.mark.ac("MLX-196:AC2")
def test_qwen3_tts_speaks_with_its_voices(folder, serve) -> None:
    voice = Voice()
    app = serve(tts_server, folder("qwen", QWEN_VOICE), voice, "--default-voice", "serena", "--default-lang-code", "english")

    def say(**body):
        return app.post("/v1/audio/speech", json={"input": "Bonjour.", **body})

    assert say().text == "1.0"
    say(voice="Mine", language="fr")
    say(voice="onyx")
    say(voice="nova")
    assert [{key: options[key] for key in ("voice", "lang_code")} for _text, options in voice.asked] == [
        {"voice": "serena", "lang_code": "english"},
        {"voice": "mine", "lang_code": "french"},
        {"voice": "aiden", "lang_code": "english"},
        {"voice": "serena", "lang_code": "english"},
    ]
    refused = say(voice="ff_siwis")
    assert refused.status_code == 400
    assert "serena, vivian, uncle_fu, mine, aiden" in refused.text


@pytest.mark.ac("MLX-196:AC2")
def test_qwen3_tts_lists_its_voices(folder, serve) -> None:
    # The voice of the options may be the one of another model.
    listed = serve(tts_server, folder("qwen", QWEN_VOICE), Voice(), "--default-voice", "af_heart").get("/v1/audio/voices").json()
    assert (listed["default_voice"], listed["default_lang_code"]) == ("aiden", "french")
    assert [voice["id"] for voice in listed["data"]] == ["serena", "vivian", "uncle_fu", "mine", "aiden"]


@pytest.mark.ac("MLX-196:AC2")
def test_a_long_text_is_read_whole(folder, serve) -> None:
    voice = Voice()
    text = "\n".join(f"Voici la phrase {number}, qui se termine ici." for number in range(60))
    answer = serve(tts_server, folder("qwen", QWEN_VOICE), voice).post("/v1/audio/speech", json={"input": text})
    parts = [part for part, _options in voice.asked]
    assert " ".join(parts) == text.replace("\n", " ")
    assert len(parts) == float(answer.text) > 1
    # The model cannot go on for minutes after the end of the text.
    assert all(options["max_tokens"] < 3 * len(part) for part, options in voice.asked)
    assert all(len(part) <= 500 and part.endswith("ici.") for part in parts)


@pytest.mark.ac("MLX-196:AC3")
def test_a_family_never_tried_only_gets_the_text(folder, engine, serve) -> None:
    voice = Voice()
    app = serve(tts_server, folder("dia", {"model_type": "dia"}), voice)
    assert app.post("/v1/audio/speech", json={"input": "Hi.", "voice": "alloy", "speed": 2}).status_code == 200
    assert voice.asked == [("Hi.", {})]
    assert app.get("/v1/audio/voices").json()["data"] == []


@pytest.mark.ac("MLX-196:AC3")
@pytest.mark.parametrize(("config", "words"), [({"model_type": "dia"}, "never tried"), (QWEN_VOICE, "synthesis failed.")])
def test_a_voice_that_fails_says_so(folder, engine, serve, config, words) -> None:
    app = serve(tts_server, folder("voice", config), Voice(RuntimeError("a secret text")))
    answer = app.post("/v1/audio/speech", json={"input": "Hi."})
    assert answer.status_code == 500
    assert words in answer.text
    assert "secret" not in answer.text


def test_no_sound_is_an_error(folder, serve) -> None:
    voice = Voice()
    voice.generate = lambda _text, **_options: []
    answer = serve(tts_server, folder("qwen", QWEN_VOICE), voice).post("/v1/audio/speech", json={"input": "Hi."})
    assert (answer.status_code, "No audio" in answer.text) == (400, True)


def test_a_short_kind_of_number_becomes_a_sound(monkeypatch) -> None:
    core = SimpleNamespace(float32="float32")
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    audio = SimpleNamespace(dtype="mlx.core.bfloat16", astype=lambda _kind: [[0.5, 0.25]])
    assert tts_server._samples(audio).tolist() == [0.5, 0.25]


@pytest.mark.ac("MLX-196:AC3")
@pytest.mark.parametrize("server", [tts_server, stt_server])
def test_the_servers_refuse_a_model_that_they_cannot_run(folder, serve, server) -> None:
    code = {"auto_map": {"AutoModel": "x.Y"}}
    kind = QWEN_VOICE if server is tts_server else {"model_type": "qwen3_asr"}
    with pytest.raises(SystemExit, match="run the code"):
        serve(server, folder("with-code", {**kind, **code}), None)
    with pytest.raises(SystemExit, match="Unsupported"):
        serve(server, folder("chat", {"model_type": "llama"}), None)


# --- The transcription server ---


def options(backend: str, **given) -> TranscriptionOptions:
    return TranscriptionOptions(**{"task": "transcribe", "language": None, "chunk_duration": 30.0, "backend": backend, **given})


@pytest.mark.ac("MLX-196:AC2")
@pytest.mark.ac("MLX-196:AC3")
def test_each_family_gets_the_options_that_it_knows() -> None:
    given = {"language": "fr", "prompt": "Nadir", "temperature": 0.0, "word_timestamps": True}
    assert build_generate_kwargs(options("qwen3_asr", **given), stream=False) == {
        "chunk_duration": 30.0, "stream": False, "language": "fr", "system_prompt": "Nadir", "temperature": 0.0,
    }
    assert build_generate_kwargs(options("qwen3_asr"), stream=True) == {"chunk_duration": 30.0, "stream": True}
    voxtral = build_generate_kwargs(options("voxtral_realtime", **given), stream=True)
    assert voxtral.pop("max_tokens") > 100_000
    assert voxtral == {"stream": True, "temperature": 0.0}
    assert set(build_generate_kwargs(options("voxtral_realtime"), stream=False)) == {"max_tokens", "stream"}
    assert build_generate_kwargs(options("other", **given), stream=False) == {}


@pytest.mark.ac("MLX-196:AC2")
@pytest.mark.parametrize("backend", ["qwen3_asr", "voxtral_realtime"])
def test_the_text_comes_as_it_is_written(backend) -> None:
    model = SimpleNamespace(generate=lambda _sound, **_options: iter([" Bon", "jour", "."]))
    events = b"".join(iter_transcription_sse(model, None, options(backend), payload_from_result=None)).decode()
    assert events.count("stt.transcript.delta") == 3
    assert '"text": "Bonjour."' in events


class Ear:
    def __init__(self, result) -> None:
        self.result = result

    def generate(self, _sound, **_options):
        return self.result


@pytest.fixture
def listen(serve, monkeypatch):
    monkeypatch.setattr(stt_server, "_decode_uploaded_audio", lambda _bytes: np.zeros(32000, dtype=np.float32))
    monkeypatch.setattr(stt_server, "_waveform_for_backend", lambda sound, _backend: sound)

    def start(path, result):
        app = serve(stt_server, path, Ear(result))
        return lambda kind, route="transcriptions": app.post(
            f"/v1/audio/{route}", files={"file": ("a.wav", b"sound")}, data={"response_format": kind}
        )

    return start


@pytest.mark.ac("MLX-196:AC2")
def test_qwen3_asr_gives_the_language_and_the_times(folder, listen) -> None:
    parts = [{"text": "Bonjour.", "start": 0.0, "end": 2.0, "language": "French"}]
    ask = listen(folder("asr", {"model_type": "qwen3_asr"}), SimpleNamespace(text="Bonjour.", segments=parts, language=[None, "French"]))
    answer = ask("verbose_json").json()
    assert (answer["text"], answer["language"], answer["duration"]) == ("Bonjour.", "french", 2.0)
    assert "00:00,000 --> 00:02,000\nBonjour." in ask("srt").text
    assert "Whisper" in ask("json", "translations").json()["detail"]


@pytest.mark.ac("MLX-196:AC2")
def test_voxtral_has_no_subtitles(folder, listen) -> None:
    ask = listen(folder("vox", {"model_type": "voxtral_realtime"}), SimpleNamespace(text="Bonjour.", segments=None))
    assert ask("json").json() == {"text": "Bonjour."}
    assert ask("srt").status_code == ask("vtt").status_code == 400
    assert "use Whisper for subtitles" in ask("srt").text


# --- The Playground ---


@pytest.mark.django_db
@pytest.mark.ac("MLX-196:AC2")
def test_the_playground_has_the_voices_of_each_model(folder, engine, client) -> None:
    folder("qwen", QWEN_VOICE)
    folder("dia", {"model_type": "dia"})
    qwen, dia, kokoro = (make_model(name, mode="TTS", port=port) for name, port in (("qwen", 1), ("dia", 2), ("kokoro", 3)))
    client.force_login(get_user_model().objects.create_user("singer"))
    html = client.get("/playground/").content.decode()
    assert '<optgroup label="Every language" data-voices="qwen"><option value="serena">Serena (woman)</option>' in html
    assert html.count('data-voices="qwen"') == 2
    assert html.count('data-voices="dia"') == 1
    asked = {"text": "Bonjour", "voice": "vivian", "speed": 1.5}
    assert speech_request(asked, qwen).items() >= {"voice": "vivian", "input": "Bonjour"}.items()
    assert not speech_request(asked, qwen).keys() & {"speed", "lang_code"}
    for instance in (dia, kokoro):
        with pytest.raises(ValueError, match="unexpected message"):
            speech_request(asked, instance)
    assert speech_request({**asked, "voice": "ff_siwis"}, kokoro)["speed"] == 1.5


# --- The documentation ---


@pytest.mark.ac("MLX-196:AC4")
@pytest.mark.ac("MLX-196:AC7")
def test_the_page_gives_the_licences_and_does_not_announce_chatterbox() -> None:
    page = (Path(__file__).parents[2] / "docs/usage/voice-models.md").read_text()
    supported, rest = page.split("## Qwen3-TTS", 1)
    for original in ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "Qwen/Qwen3-ASR-1.7B", "mistralai/Voxtral-Mini-4B-Realtime-2602"):
        assert f"(https://huggingface.co/{original}) | Apache 2.0 |" in supported
    assert "Chatterbox" not in supported
    assert "**Chatterbox**" in rest.split("## Models that Nadir refuses")[1]
