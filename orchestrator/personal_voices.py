"""The voices that the administrator adds to a model: a folder of voice files, or of recordings (MLX-317)."""

from __future__ import annotations

import json
import re
import struct
import wave
from pathlib import Path

from orchestrator.audio_models import KOKORO, read_audio_model, takes_recordings

VOICES_PATH = "voices_path"
# Shown for the voice that a Chatterbox model already has.
OWN_VOICE = "default"
# Chatterbox Turbo needs more than 5 seconds. A long recording takes memory, and does not copy better.
_SHORTEST, _LONGEST = 6, 30
_NAME = re.compile(r"\w[\w .-]{0,63}")
_LONGEST_HEADER = 1024 * 1024
# Each sound of Kokoro takes a part of a voice, of this size.
_KOKORO_VOICE_SIZE = 256


def _recording_problem(path: Path) -> str:
    if path.suffix.lower() != ".wav":
        return "this model copies a recording: a WAV file"
    try:
        with wave.open(str(path)) as sound:
            seconds = sound.getnframes() / sound.getframerate()
    except (wave.Error, EOFError, OSError, ZeroDivisionError):
        return "it is not a WAV file in whole numbers (16 bits)"
    if _SHORTEST <= seconds <= _LONGEST:
        return ""
    return f"it lasts {seconds:.0f} seconds: {_SHORTEST} to {_LONGEST} are needed"


def _voice_file_problem(path: Path) -> str:
    if path.suffix.lower() != ".safetensors":
        return "Kokoro does not copy a recording: it needs a voice file (.safetensors)"
    if "," in str(path):
        return "Kokoro cannot read a path that has a comma"
    try:
        with path.open("rb") as file:
            size = struct.unpack("<Q", file.read(8))[0]
            shape = json.loads(file.read(min(size, _LONGEST_HEADER)))["voice"]["shape"]
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return "it is not a voice of Kokoro"
    return "" if shape and shape[-1] == _KOKORO_VOICE_SIZE else "it is not a voice of Kokoro"


def _files_of(root: Path) -> list[Path]:
    """The files that should be voices. The text of a recording goes with it."""
    return [
        path for path in sorted(root.iterdir())
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() != ".txt"
    ]


def _place_problem(path: Path, root: Path, voices: dict[str, Path]) -> str:
    if not path.resolve().is_relative_to(root):
        return "it is a link to another folder"
    if not _NAME.fullmatch(path.stem) or path.stem.lower() in {OWN_VOICE, *map(str.lower, voices)}:
        return "its name is already taken, or has signs that a voice cannot have"
    return ""


def read_voices(folder: Path | str, model_path: Path) -> tuple[dict[str, Path], list[str]]:
    """The voices of this folder by name, and why each other file is not one."""
    model = read_audio_model(model_path)
    family = model.family if model else ""
    if family != KOKORO and not takes_recordings(model_path):
        return {}, ["This model does not take other voices. Kokoro, Chatterbox and Qwen3-TTS Base do."]
    problem_of = _voice_file_problem if family == KOKORO else _recording_problem
    root = Path(folder).resolve()
    if not root.is_dir():
        return {}, ["This folder does not exist."]
    voices: dict[str, Path] = {}
    problems = []
    for path in _files_of(root):
        problem = _place_problem(path, root, voices) or problem_of(path)
        if problem:
            problems.append(f"{path.name}: {problem}.")
        else:
            voices[path.stem] = path
    return voices, problems


def checked_voices(folder: Path | str, model_path: Path) -> dict[str, Path]:
    """The voices of this folder.

    Raises:
        ValueError: when it has none, with a message for the user.
    """
    voices, problems = read_voices(folder, model_path)
    if not voices:
        raise ValueError(f"{VOICES_PATH}: no voice was found. {' '.join(problems[:5])}".strip())
    return voices


def words_of(recording: Path) -> str:
    """What the recording says, from the text file of the same name. Empty without one."""
    try:
        return recording.with_suffix(".txt").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""
