"""Orpheus, Chatterbox, and what Discover says of the voices (MLX-314)."""

from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import pytest

from orchestrator import more_voices, tts_server
from orchestrator.audio_models import load_audio_model, needs_recording, read_audio_model
from orchestrator.discover_page import _note
from orchestrator.model_support import SAFE, UNKNOWN, refuse_unknown_architecture, remember_configs
from orchestrator.model_utils import get_model_capabilities
from orchestrator.server_config_schema import build_default_server_config, own_fields_for_ui
from orchestrator.tests.test_voice_families import Voice, folder, serve  # noqa: F401
from orchestrator.ui_selectors import parse_hf_model_from_api

pytestmark = pytest.mark.ticket("MLX-314")

ORPHEUS = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "vocab_size": 156940}
MANY_LANGUAGES = {"model_type": "chatterbox", "multilingual": True}
TURBO = {"model_type": "chatterbox_turbo"}


def with_voice(path):
    (path / "conds.safetensors").write_bytes(b"0")
    return path


def card(name: str, config: dict, *files: str, size: int | None = None) -> dict:
    return parse_hf_model_from_api({
        "id": f"mlx-community/{name}", "tags": ["mlx"], "pipeline_tag": "text-to-speech", "config": config,
        "siblings": [{"rfilename": file} for file in files],
        "safetensors": {"total": 643540911} | ({"totalFileSize": size} if size else {}),
    }, {})


# --- What a model is ---


@pytest.mark.ac("MLX-314:AC2")
def test_orpheus_is_a_voice_and_llama_is_not(folder) -> None:  # noqa: F811
    folder("renamed", ORPHEUS)
    llama = folder("orpheus-the-writer", {**ORPHEUS, "vocab_size": 128256})
    assert {key for key, value in get_model_capabilities("renamed").items() if value} == {"supports_tts"}
    assert read_audio_model(llama) is None


@pytest.mark.ac("MLX-314:AC5")
def test_a_chatterbox_needs_its_voice(folder) -> None:  # noqa: F811
    path = folder("box", TURBO)
    assert needs_recording(path)
    assert not needs_recording(with_voice(path))


# --- Discover ---


@pytest.mark.django_db
@pytest.mark.ac("MLX-314:AC1")
@pytest.mark.ac("MLX-314:AC2")
@pytest.mark.ac("MLX-314:AC5")
@pytest.mark.parametrize(("name", "config", "files", "level"), [
    ("Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit", {"model_type": "qwen3_tts"}, (), SAFE),
    ("Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16", {"model_type": "qwen3_tts"}, (), SAFE),
    ("Qwen3-TTS-12Hz-1.7B-Base-8bit", {"model_type": "qwen3_tts"}, (), SAFE),
    ("orpheus-3b-0.1-ft-bf16", {"model_type": "llama"}, (), SAFE),
    ("chatterbox-fp16", {"model_type": "chatterbox"}, ("conds.safetensors",), SAFE),
    ("chatterbox-multilingual-v3", {"model_type": "chatterbox"}, ("model.safetensors",), SAFE),
    ("Other-voice", {"model_type": "omnivoice"}, (), UNKNOWN),
])
def test_discover_says_the_level_of_a_voice(name, config, files, level) -> None:
    model = card(name, config, *files)
    assert (model["supports_tts"], model["support"]) == (True, level)


@pytest.mark.django_db
@pytest.mark.ac("MLX-314:AC4")
def test_discover_gives_the_size_of_the_files() -> None:
    assert card("chatterbox-fp16", TURBO, size=2574468060)["disk_size_bytes"] == 2574468060
    assert card("chatterbox-fp16", TURBO)["disk_size_bytes"] == 1287081822


@pytest.mark.ac("MLX-314:AC5")
def test_discover_says_which_chatterbox_needs_a_recording() -> None:
    remember_configs([
        {"id": "a/chatterbox-with", "config": TURBO, "siblings": [{"rfilename": "conds.safetensors"}]},
        {"id": "a/chatterbox-without", "config": TURBO, "siblings": [{"rfilename": "model.safetensors"}]},
    ])
    for name in ("with", "without"):
        refuse_unknown_architecture(f"a/chatterbox-{name}", "TEXT")
    notes = [_note(card("chatterbox", TURBO, file) | {"download_status": "NOT_STARTED"})[0] for file in ("conds.safetensors", "a")]
    assert [note == "Needs a recording of a voice" for note in notes] == [False, True]


# --- Loading ---


@pytest.fixture
def engine(monkeypatch):
    """The engine and the downloads, without them. Each call is kept."""
    calls = []

    def download(repo, *, local_dir, **_options):
        calls.append(repo)
        local_dir.mkdir()
        (local_dir / "model.safetensors").write_bytes(b"0")

    hub = SimpleNamespace(snapshot_download=download, hf_hub_download=lambda **_options: pytest.fail("asked"))

    def load_model(_path, **options):
        part = hub.snapshot_download("any/part")
        assert hub.hf_hub_download(repo_id="any/part", filename="a") == f"{part}/a"
        calls.append((options, part))
        return "voice"

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "mlx_audio.tts", SimpleNamespace(__path__=[]))
    monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", SimpleNamespace(load_model=load_model))
    return SimpleNamespace(calls=calls, hub=hub, download=download)


@pytest.mark.ac("MLX-314:AC3")
def test_orpheus_gets_its_decoder_once(folder, engine) -> None:  # noqa: F811
    path = folder("orpheus", ORPHEUS)
    for _ in range(2):
        assert load_audio_model(path, read_audio_model(path)) == "voice"
    loaded = ({"model_type": "llama", "tokenizer_name": str(path)}, str(path / "snac"))
    assert engine.calls == ["mlx-community/snac_24khz", loaded, loaded]
    assert engine.hub.snapshot_download is engine.download


@pytest.mark.ac("MLX-314:AC3")
def test_orpheus_says_that_its_decoder_is_missing(folder, engine) -> None:  # noqa: F811
    def fail(*_given, **_options):
        raise OSError("no network")

    engine.hub.snapshot_download = fail
    path = folder("orpheus", ORPHEUS)
    with pytest.raises(SystemExit, match="could not download mlx-community/snac_24khz.*no network"):
        load_audio_model(path, read_audio_model(path))


@pytest.mark.ac("MLX-314:AC5")
def test_chatterbox_loads_without_a_download(folder, engine) -> None:  # noqa: F811
    path = with_voice(folder("box", TURBO))
    load_audio_model(path, read_audio_model(path))
    assert [options for options, _folder in engine.calls] == [{"model_type": "chatterbox_turbo"}]


# --- Options and speech ---


@pytest.mark.ac("MLX-314:AC3")
@pytest.mark.ac("MLX-314:AC5")
def test_each_family_shows_its_own_options(folder) -> None:  # noqa: F811
    for name, config in (("orpheus", ORPHEUS), ("many", MANY_LANGUAGES), ("turbo", TURBO)):
        folder(name, config)
    own = own_fields_for_ui(["orpheus", "many", "turbo"])["TTS"]
    names = {model: {field["name"] for field in fields} & {"voice_id", "lang_code", "speaking_rate"} for model, fields in own.items()}
    assert names == {"orpheus": {"voice_id"}, "many": {"lang_code"}, "turbo": set()}
    assert build_default_server_config("TTS", "orpheus")["voice_id"] == "tara"
    assert build_default_server_config("TTS", "many")["lang_code"] == "fr"


@pytest.mark.ac("MLX-314:AC3")
def test_orpheus_speaks_with_its_voices(folder, serve) -> None:  # noqa: F811
    voice = Voice()
    app = serve(tts_server, folder("orpheus", ORPHEUS), voice, "--default-voice", "zoe")
    for asked in (None, "Leah", "onyx", "nova"):
        assert app.post("/v1/audio/speech", json={"input": "Well <sigh> yes.", "voice": asked}).status_code == 200
    assert [options["voice"] for _text, options in voice.asked] == ["zoe", "leah", "leo", "zoe"]
    assert voice.asked[0][0] == "Well <sigh> yes."
    assert app.post("/v1/audio/speech", json={"input": "Yes.", "voice": "ff_siwis"}).status_code == 400
    voices = app.get("/v1/audio/voices").json()
    assert (voices["default_voice"], voices["data"][0]["id"]) == ("zoe", "tara")


@pytest.mark.ac("MLX-314:AC3")
def test_the_model_loads_and_speaks_in_one_thread(folder, serve, monkeypatch) -> None:  # noqa: F811
    threads = []

    class Watched(Voice):
        def generate(self, text, **options):
            threads.append(threading.get_ident())
            return super().generate(text, **options)

    def load(*_given, **_options):
        threads.append(threading.get_ident())
        return Watched()

    path = folder("orpheus", ORPHEUS)
    app = serve(tts_server, path, None)
    monkeypatch.setattr(tts_server, "load_audio_model", load)
    tts_server.main()
    app.post("/v1/audio/speech", json={"input": "Yes."})
    assert len(threads) == 2
    assert len(set(threads)) == 1


@pytest.mark.ac("MLX-314:AC5")
def test_chatterbox_reads_part_by_part_in_the_language(folder, serve) -> None:  # noqa: F811
    voice = Voice()
    app = serve(tts_server, with_voice(folder("many", MANY_LANGUAGES)), voice, "--default-lang-code", "de")
    app.post("/v1/audio/speech", json={"input": "Une phrase assez longue pour un essai. " * 20, "language": "fr-FR"})
    assert len(voice.asked) > 1
    assert all(len(text) <= 300 and options == {"lang_code": "fr"} for text, options in voice.asked)
    app.post("/v1/audio/speech", json={"input": "Guten Tag."})
    assert voice.asked[-1] == ("Guten Tag.", {"lang_code": "de"})
    turbo = Voice()
    serve(tts_server, with_voice(folder("turbo", TURBO)), turbo).post("/v1/audio/speech", json={"input": "Hi [laugh]."})
    assert turbo.asked == [("Hi [laugh].", {})]


@pytest.mark.ac("MLX-314:AC5")
@pytest.mark.parametrize(("asked", "language"), [("f", "fr"), ("German", "de"), ("pt_BR", "pt"), ("klingon", "sv"), (None, "sv")])
def test_the_language_of_chatterbox(asked, language) -> None:
    assert more_voices.choose_language(asked, "sv") == language
    assert more_voices.choose_language("klingon", None) == "fr"
