"""Why a model did not start: the line of its log that says it, and what to do (MLX-195)."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from django.conf import settings

from orchestrator.model_code import REFUSAL
from orchestrator.protection_finders import find_secrets

# Written by Nadir itself in the log of a model, when the engine says nothing.
NOTE = "Nadir: "
_READ_BYTES = 64 * 1024
_LAST_LINES = 200
_LONGEST_LINE = 300


@dataclass(frozen=True)
class Reason:
    kind: str
    title: str
    advice: str
    pattern: re.Pattern[str]


# The first one that is found wins.
_REASONS = (
    Reason(
        "memory", "Not enough memory.",
        "Turn off other models, or close some apps, then try again. If it does not help, choose a smaller model.",
        re.compile(
            r"insufficient memory|not enough memory|out ?of ?memory|MemoryError|\[metal::malloc\]|attempting to allocate \d+ bytes|\(signal 9\)", re.I,
        ),
    ),
    Reason(
        "architecture", "Nadir does not know this kind of model yet.",
        "A new version of Nadir may know it. Or get another version of this model in Discover.",
        re.compile(r"model type .+ not supported|does not support model type|no module named 'mlx_(?:lm|vlm)\.models\.|unsupported image model folder", re.I),
    ),
    Reason(
        "code", "This model needs to run its own code.",
        "Choose another version of it in Discover. If you trust its author, a chat model has “Allow the code of the model” in Options….",
        re.compile(rf"{re.escape(REFUSAL)}|requires a custom module|trust_remote_code=True", re.I),
    ),
    Reason(
        "files", "Some files of this model are missing or damaged.",
        "Delete the model and its files, then get it again in Discover.",
        re.compile(
            r"FileNotFoundError|no such file or directory|no safetensors found|SafetensorError|model path not found|"
            r"is incomplete\.|was not found in |missing \d+ parameters|can't load (?:the )?tokenizer|JSONDecodeError|"
            r"\[load_safetensors\]", re.I,
        ),
    ),
    Reason(
        "package", "A part of Nadir that this model needs is missing.",
        "Install the last version of Nadir again. If you run it from its source, install its requirements again.",
        re.compile(r"ModuleNotFoundError|ImportError|no module named|is not installed|requires misaki", re.I),
    ),
)
_UNKNOWN = Reason("other", "Its log says:", "", re.compile(""))
_PYTHON_ERROR = re.compile(r"^(?:[\w.]+\.)?\w*(?:Error|Exception|Exit)\b")
# The steps of an error, the requests, the warnings and the progress bars say nothing of the reason.
_NOISE = re.compile(
    r"^\s|^-+$|^(?:BrokenPipe|ConnectionReset)Error|^Exception occurred during processing|^Traceback|^[\^~\s]+$|^During handling|^The above exception|\bWarning\b|resource_tracker|"
    r"\"(?:GET|POST|HEAD) |\d+%\||^(?:INFO|DEBUG)\b|- (?:INFO|DEBUG) -"
)
# A path in quotes can have spaces.
_PATHS = (
    re.compile(r"(?<=')(?:~|/)[^'\n]*/([^'/\n]*)(?=')"),
    re.compile(r'(?<=")(?:~|/)[^"\n]*/([^"/\n]*)(?=")'),
    re.compile(r"(?<![\w:/.~-])~?/(?:[^\s'\"/]+/)+([^\s'\"/]*)"),
)


@dataclass(frozen=True)
class Failure:
    kind: str
    title: str
    advice: str
    line: str = ""


def explain(log: Path) -> Failure:
    """The reason of the last failed start, from the log of the model."""
    lines = [line.rstrip() for line in _end_of(log).splitlines() if line.strip()][-_LAST_LINES:]
    reason, line = _reason_in(lines)
    return Failure(reason.kind, reason.title, reason.advice, without_private_parts(line or _last_useful(lines)))


def with_advice(message: str) -> str:
    """The message of a refused start, with what to do when Nadir knows it."""
    reason, _line = _reason_in([message])
    return f"{message} {reason.advice}".rstrip()


def _reason_in(lines: list[str]) -> tuple[Reason, str]:
    for reason in _REASONS:
        found = next((line for line in reversed(lines) if reason.pattern.search(line)), "")
        if found:
            return reason, found
    return _UNKNOWN, ""


def _end_of(log: Path) -> str:
    try:
        with open(log, "rb") as file:
            file.seek(max(0, os.fstat(file.fileno()).st_size - _READ_BYTES))
            return file.read().decode("utf-8", errors="replace").replace("\r", "\n")
    except OSError:
        return ""


def _last_useful(lines: list[str]) -> str:
    useful = [line for line in lines if not _NOISE.search(line)]
    errors = (line for line in reversed(useful) if _PYTHON_ERROR.search(line) or line.startswith(NOTE))
    return next(errors, useful[-1] if useful else "")


def without_private_parts(line: str) -> str:
    """The line without a key, and with the last part only of each path."""
    line = line.strip()
    for folder in _known_folders():
        line = line.replace(folder, "/…")
    for pattern in _PATHS:
        line = pattern.sub(r"\1", line)
    line = _without_keys(line).replace("/…/", "").replace("/…", "…")
    return line if len(line) <= _LONGEST_LINE else line[:_LONGEST_LINE] + "…"


def _known_folders() -> Iterable[str]:
    """Their names can have spaces: they are replaced first, the longest first."""
    folders = {str(folder) for folder in (settings.MODELS_DIR, settings.NADIR_HOME, settings.BASE_DIR, Path.home())}
    folders |= {os.path.realpath(folder) for folder in folders}
    return sorted((folder for folder in folders if len(folder) > 1), key=len, reverse=True)


def _without_keys(line: str) -> str:
    for found in sorted(find_secrets(line, 0, ()), key=lambda item: item.start, reverse=True):
        line = f"{line[:found.start]}[hidden]{line[found.end:]}"
    return line


def note_in_log(log: Path, text: str) -> None:
    """Tell in the log what the engine could not: it was killed, it never answered."""
    try:
        with open(log, "a", encoding="utf-8") as file:
            file.write(f"\n{NOTE}{text}\n")
    except OSError:
        pass  # The log only helps: the start failed anyway.
