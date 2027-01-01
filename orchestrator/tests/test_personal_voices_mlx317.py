"""The voices that the administrator adds to a model (MLX-317)."""

from __future__ import annotations

import json
import struct
import sys
import wave

import pytest

from orchestrator import mlx_tts_launcher, tts_server
from orchestrator.audio_models import load_audio_model, read_audio_model, refusal
from orchestrator.macs import copies
from orchestrator.mcp import options
from orchestrator.personal_voices import read_voices
from orchestrator.playground_voice import speech_request
from orchestrator.server_config_schema import validate_and_normalize_server_config
from orchestrator.server_manager import _build_launch_command, prepare_instance_launch
from orchestrator.tests.test_more_voices_mlx314 import MANY_LANGUAGES, ORPHEUS, TURBO, engine, with_voice  # noqa: F401
from orchestrator.tests.test_playground import make_model
from orchestrator.tests.test_voice_families import KOKORO, QWEN_VOICE, Voice, folder, serve  # noqa: F401
from orchestrator.voice_options import added_voices

pytestmark = pytest.mark.ticket("MLX-317")

BASE = {**QWEN_VOICE, "tts_model_type": "base", "talker_config": {"codec_language_id": {"french": 1, "english": 2}}}
ADDED = {"advanced": {"voices_path": "voices"}}


def recording(path, seconds: float = 8):
    with wave.open(str(path), "wb") as sound:
        sound.setnchannels(1)
        sound.setsampwidth(2)
        sound.setframerate(8000)
        sound.writeframes(b"\0\0" * int(8000 * seconds))


def kokoro_voice(path, size: int = 256):
    header = json.dumps({"voice": {"dtype": "F32", "shape": [510, 1, size], "data_offsets": [0, 0]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)


@pytest.fixture
def voices(tmp_path):
    path = tmp_path / "voices"
    path.mkdir()
    return path


# --- The folder ---


@pytest.mark.ac("MLX-317:AC2")
@pytest.mark.ac("MLX-317:AC4")
def test_recordings_are_voices_and_the_others_are_left_out_with_the_reason(folder, voices, tmp_path) -> None:  # noqa: F811
    recording(voices / "Claire B.wav")
    (voices / "Claire B.txt").write_text("Bonjour.")
    recording(voices / "short.wav", 2)
    recording(voices / "long.wav", 40)
    recording(voices / "default.wav")
    (voices / "broken.wav").write_bytes(b"RIFF")
    (voices / "phone.m4a").write_bytes(b"0")
    recording(tmp_path / "private.wav")
    (voices / "elsewhere.wav").symlink_to(tmp_path / "private.wav")
    found, problems = read_voices(voices, folder("box", MANY_LANGUAGES))
    assert found == {"Claire B": voices.resolve() / "Claire B.wav"}
    reasons = dict(problem.split(": ", 1) for problem in problems)
    assert reasons.keys() == {"short.wav", "long.wav", "default.wav", "broken.wav", "phone.m4a", "elsewhere.wav"}
    for file, reason in (("short.wav", "lasts 2 seconds"), ("long.wav", "lasts 40"), ("broken.wav", "16 bits"),
                         ("phone.m4a", "a WAV file"), ("elsewhere.wav", "another folder"), ("default.wav", "already taken")):
        assert reason in reasons[file]


@pytest.mark.ac("MLX-317:AC2")
@pytest.mark.ac("MLX-317:AC4")
def test_kokoro_takes_voice_files(folder, voices, tmp_path) -> None:  # noqa: F811
    path = folder("kokoro", KOKORO)
    kokoro_voice(voices / "mine.safetensors")
    kokoro_voice(voices / "other.safetensors", 128)
    (voices / "empty.safetensors").write_bytes(b"")
    recording(voices / "claire.wav")
    found, problems = read_voices(voices, path)
    assert list(found) == ["mine"]
    assert [problem.split(":")[0] for problem in problems] == ["claire.wav", "empty.safetensors", "other.safetensors"]
    comma = tmp_path / "a,b"
    comma.mkdir()
    kokoro_voice(comma / "mine.safetensors")
    assert "comma" in read_voices(comma, path)[1][0]


@pytest.mark.ac("MLX-317:AC4")
def test_a_model_or_a_folder_without_voices_says_why(folder, voices, tmp_path) -> None:  # noqa: F811
    assert "does not take other voices" in read_voices(voices, folder("orpheus", ORPHEUS))[1][0]
    assert "does not exist" in read_voices(tmp_path / "gone", folder("box", MANY_LANGUAGES))[1][0]


# --- The options ---


@pytest.mark.ac("MLX-317:AC1")
@pytest.mark.ac("MLX-317:AC2")
@pytest.mark.ac("MLX-317:AC4")
def test_the_options_take_a_folder_of_the_models_folder(folder, voices) -> None:  # noqa: F811
    for name, config in (("kokoro", KOKORO), ("base", BASE), ("box", MANY_LANGUAGES)):
        folder(name, config)
    with pytest.raises(ValueError, match="no voice was found"):
        validate_and_normalize_server_config("TTS", ADDED, "base")
    for outside in ("../..", "/etc"):
        with pytest.raises(ValueError):
            validate_and_normalize_server_config("TTS", {"advanced": {"voices_path": outside}}, "base")
    recording(voices / "Claire.wav")
    kokoro_voice(voices / "mine.safetensors")
    for name, voice in (("kokoro", "mine"), ("base", "Claire"), ("box", "Claire")):
        config = validate_and_normalize_server_config("TTS", {**ADDED, "voice_id": voice}, name)
        assert (config["voice_id"], config["advanced"]["voices_path"]) == (voice, "voices")
    with pytest.raises(ValueError, match="Voice: invalid value"):
        validate_and_normalize_server_config("TTS", {"voice_id": "mine"}, "kokoro")
    assert added_voices("box", {"advanced": {"voices_path": "gone"}}) == ()


@pytest.mark.django_db
@pytest.mark.ac("MLX-317:AC1")
@pytest.mark.ac("MLX-317:AC4")
def test_a_model_without_a_voice_needs_a_folder_to_start(folder, voices) -> None:  # noqa: F811
    folder("base", BASE)
    with pytest.raises(ValueError, match="voices_path"):
        prepare_instance_launch("base", launch_mode="TTS")
    recording(voices / "Claire.wav")
    assert prepare_instance_launch("base", launch_mode="TTS", server_config=ADDED).launch_mode == "TTS"


@pytest.mark.ac("MLX-317:AC4")
def test_turbo_does_not_start_without_its_own_voice(folder) -> None:  # noqa: F811
    path = folder("turbo", TURBO)
    assert "conds.safetensors is missing" in refusal(path)
    assert refusal(with_voice(path)) == ""


@pytest.mark.ac("MLX-317:AC1")
def test_the_server_gets_the_folder(folder, voices, monkeypatch) -> None:  # noqa: F811
    path = folder("base", BASE)
    recording(voices / "Claire.wav")
    config = validate_and_normalize_server_config("TTS", ADDED, "base")
    command = _build_launch_command(str(path), 11499, "TTS", config, "base")
    assert command[command.index("--voices-path") + 1] == str(voices.resolve())
    monkeypatch.setattr(tts_server, "main", lambda: None)
    monkeypatch.setattr(sys, "argv", ["launcher", "--model", str(path), "--port", "1", "--voices-path", str(voices)])
    monkeypatch.setattr(mlx_tts_launcher, "refuse_model_code", lambda _argv: None)
    mlx_tts_launcher.main()
    assert sys.argv[-2:] == ["--voices-path", str(voices)]


@pytest.mark.ac("MLX-317:AC5")
def test_only_the_page_of_this_mac_chooses_the_folder() -> None:
    assert "voices_path" in options._READ_ONLY
    assert "voices_path" in copies.OWN


# --- Speech ---


@pytest.mark.ac("MLX-317:AC2")
@pytest.mark.ac("MLX-317:AC3")
def test_qwen3_tts_copies_the_recording(folder, voices, serve) -> None:  # noqa: F811
    recording(voices / "Claire.wav")
    recording(voices / "Paul.wav")
    (voices / "Claire.txt").write_text("Bonjour.\n")
    voice = Voice()
    app = serve(tts_server, folder("base", BASE), voice, "--voices-path", str(voices), "--default-lang-code", "french")

    def say(name):
        return app.post("/v1/audio/speech", json={"input": "Oui.", "voice": name}).status_code

    assert [say(name) for name in ("paul", None, "nova", "Marie", str(voices / "Paul.wav"))] == [200, 200, 200, 400, 400]
    claire = {"ref_audio": str(voices.resolve() / "Claire.wav"), "ref_text": "Bonjour.", "lang_code": "french"}
    paul = {"ref_audio": str(voices.resolve() / "Paul.wav"), "lang_code": "french"}
    for _text, options in voice.asked:
        del options["max_tokens"]
    assert [options for _text, options in voice.asked] == [paul, claire, claire]
    assert [row["id"] for row in app.get("/v1/audio/voices").json()["data"]] == ["Claire", "Paul"]


class Chatterbox(Voice):
    """Its voice is a word. It gives the one of a recording as Turbo does, or keeps it as the other does."""

    def __init__(self, gives: bool) -> None:
        super().__init__()
        self._conds, self.gives, self.heard, self.used = "its own", gives, [], []

    def prepare_conditionals(self, path, _rate):
        if "broken" in path:
            raise RuntimeError("no sound")
        self.heard.append(path)
        if self.gives:
            return path
        self._conds = path
        return None

    def generate(self, text, **options):
        self.used.append(self._conds)
        return super().generate(text, **options)


@pytest.mark.ac("MLX-317:AC2")
@pytest.mark.ac("MLX-317:AC3")
@pytest.mark.parametrize("gives", [True, False])
def test_chatterbox_listens_once_and_keeps_its_own_voice(folder, voices, serve, gives) -> None:  # noqa: F811
    recording(voices / "Claire.wav")
    recording(voices / "broken.wav")
    model = Chatterbox(gives)
    app = serve(tts_server, with_voice(folder("box", MANY_LANGUAGES)), model, "--voices-path", str(voices))
    for name, status in (("Claire", 200), (None, 200), ("claire", 200), ("Paul", 400), ("broken", 500)):
        assert app.post("/v1/audio/speech", json={"input": "Oui.", "voice": name}).status_code == status
    claire = str(voices.resolve() / "Claire.wav")
    assert (model.used, model.heard) == ([claire, "its own", claire], [claire])
    assert all("voice" not in options for _text, options in model.asked)
    assert [row["id"] for row in app.get("/v1/audio/voices").json()["data"]] == ["default", "Claire", "broken"]


@pytest.mark.ac("MLX-317:AC2")
@pytest.mark.ac("MLX-317:AC3")
def test_kokoro_reads_with_the_voice_file(folder, voices, serve) -> None:  # noqa: F811
    kokoro_voice(voices / "Ma voix.safetensors")
    model = Voice()
    app = serve(tts_server, folder("kokoro", KOKORO), model, "--voices-path", str(voices), "--default-voice", "Ma voix")
    for name in ("ma voix", None, "ff_siwis"):
        assert app.post("/v1/audio/speech", json={"input": "Oui.", "voice": name}).status_code == 200
    mine = str(voices.resolve() / "Ma voix.safetensors")
    assert [options["voice"] for _text, options in model.asked] == [mine, mine, "ff_siwis"]
    assert app.get("/v1/audio/voices").json()["data"][-1]["id"] == "Ma voix"
    assert app.post("/v1/audio/speech", json={"input": "Oui.", "voice": mine}).status_code == 400


@pytest.mark.ac("MLX-317:AC4")
def test_the_log_says_what_was_left_out(folder, voices, serve, capsys) -> None:  # noqa: F811
    recording(voices / "short.wav", 1)
    with pytest.raises(SystemExit, match="Put a WAV file"):
        serve(tts_server, folder("base", BASE), Voice(), "--voices-path", str(voices))
    assert "Voice left out: short.wav: it lasts 1 seconds" in capsys.readouterr().out


@pytest.mark.ac("MLX-317:AC6")
def test_chatterbox_gets_the_part_that_listens_once(folder, engine) -> None:  # noqa: F811
    path = folder("box", MANY_LANGUAGES)
    for _ in range(2):
        load_audio_model(path, read_audio_model(path), copies_voices=True)
    loaded = ({"model_type": "chatterbox"}, str(path / "s3tokenizer"))
    assert engine.calls == ["mlx-community/S3TokenizerV2", loaded, loaded]


# --- The Playground ---


@pytest.mark.django_db
@pytest.mark.ac("MLX-317:AC2")
def test_the_playground_shows_the_added_voices(folder, voices, client, django_user_model) -> None:  # noqa: F811
    recording(voices / "Claire.wav")
    kokoro_voice(voices / "mine.safetensors")
    rows = {}
    for port, (name, config) in enumerate({"kokoro": KOKORO, "base": BASE}.items(), 11451):
        folder(name, config)
        rows[name] = make_model(name, mode="TTS", port=port)
        rows[name].server_config |= ADDED
        rows[name].save()
    client.force_login(django_user_model.objects.create_user("singer", is_staff=True))
    page = client.get("/playground/").content.decode()
    assert '<optgroup label="Your voices" data-added="kokoro"><option value="mine">' in page
    assert '<option value="Claire">Claire</option>' in page
    request = speech_request({"text": "Oui.", "voice": "mine", "speed": 1.2}, rows["kokoro"])
    assert "mine" in json.dumps(request.body if hasattr(request, "body") else str(request))
    with pytest.raises(ValueError):
        speech_request({"text": "Oui.", "voice": "Paul"}, rows["kokoro"])
    assert "Claire" in client.get("/servers/").content.decode()
