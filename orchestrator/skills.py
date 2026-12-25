"""Skills: instructions that teach a model how to do a task (MLX-174).

Each skill has its folder in the data of Nadir, with its ``SKILL.md`` and what Nadir knows
about it. The other files of a skill are never kept, read or run: only their names are shown.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from django.conf import settings

from orchestrator.memory_pressure import load_transformer_shape
from orchestrator.model_utils import resolve_model_dir
from orchestrator.models import InferenceInstance

MOST_UPLOAD_BYTES = 20 * 1024 * 1024
LONGEST_NAME = 64
LONGEST_DESCRIPTION = 1024
_MOST_TEXT_BYTES = 200 * 1024
_MOST_NAMES = 100
_TEXT_FILE = "SKILL.md"
_STATE_FILE = "nadir.json"
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_START = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)(.*)\Z", re.DOTALL)
_SCRIPTS = {
    ".applescript", ".bash", ".bat", ".cjs", ".cmd", ".command", ".js", ".mjs", ".php", ".pl", ".ps1", ".py", ".rb",
    ".scpt", ".sh", ".swift", ".ts", ".zsh",
}
# Room for a question and its answer.
_ROOM_TOKENS = 1024


class SkillError(ValueError):
    """A skill that cannot be used, with the reason for the user."""


@dataclass(frozen=True)
class Skill:
    """A skill, and what Nadir knows about it."""

    name: str
    description: str
    instructions: str
    # What the start of the file says besides, a licence for example.
    others: dict[str, Any] = field(default_factory=dict)
    is_on: bool = True
    left_out: tuple[str, ...] = ()

    @property
    def scripts(self) -> list[str]:
        """Files that would run, among those left out."""
        paths = [PurePosixPath(name) for name in self.left_out]
        return [str(path) for path in paths if path.suffix.lower() in _SCRIPTS or "scripts" in path.parts[:-1]]


# --- The text of a skill ---


def new_skill(meta: dict[str, Any], instructions: str, left_out: Iterable[str] = ()) -> Skill:
    """Check a skill.

    Raises:
        SkillError: with the reason for the user.
    """
    name, description = meta.get("name"), meta.get("description")
    if not isinstance(name, str) or len(name) > LONGEST_NAME or not _NAME.fullmatch(name):
        raise SkillError(
            f"The name of the skill is not valid. Use up to {LONGEST_NAME} small letters, digits and hyphens, "
            "for example review-my-texts."
        )
    if not isinstance(description, str) or not description.strip():
        raise SkillError("The skill has no description. Say what it does and when to use it.")
    if len(description) > LONGEST_DESCRIPTION:
        raise SkillError(f"The description of the skill is too long: {LONGEST_DESCRIPTION} characters at most.")
    if not instructions.strip():
        raise SkillError("The skill has no instructions. Say what the model must do.")
    if len(instructions.encode()) > _MOST_TEXT_BYTES:
        raise SkillError(f"The instructions are too long: {_MOST_TEXT_BYTES // 1024} KB at most.")
    others = {key: value for key, value in meta.items() if key not in ("name", "description")}
    names = tuple(str(name)[:200] for name in left_out)[:_MOST_NAMES]
    return Skill(name, description.strip(), instructions.strip(), others, left_out=names)


def parse(content: bytes, left_out: Iterable[str] = ()) -> Skill:
    """The skill of a ``SKILL.md`` file.

    Raises:
        SkillError: with the reason for the user.
    """
    if len(content) > _MOST_TEXT_BYTES + 4 * LONGEST_DESCRIPTION:
        raise SkillError(f"{_TEXT_FILE} is too large: {_MOST_TEXT_BYTES // 1024} KB at most.")
    try:
        text = content.decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError as error:
        raise SkillError(f"{_TEXT_FILE} is not a text file.") from error
    parts = _START.match(text)
    if parts is None:
        raise SkillError(f"{_TEXT_FILE} must start with its name and description, between two lines of three hyphens.")
    try:
        meta = yaml.safe_load(parts[1])
    except (yaml.YAMLError, ValueError, RecursionError) as error:
        raise SkillError(
            f"The start of {_TEXT_FILE} cannot be read. If the description has a colon, put it between quotes."
        ) from error
    if not isinstance(meta, dict):
        raise SkillError(f"The start of {_TEXT_FILE} must give a name and a description.")
    return new_skill(meta, parts[2], left_out)


def _text(skill: Skill) -> str:
    meta = {"name": skill.name, "description": skill.description, **skill.others}
    return f"---\n{yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, width=1000)}---\n\n{skill.instructions}\n"


def from_upload(file_name: str, content: bytes, left_out: Iterable[str] = ()) -> Skill:
    """The skill of a ``.zip`` file, or of a ``SKILL.md`` file.

    Raises:
        SkillError: with the reason for the user.
    """
    if not file_name.lower().endswith(".zip"):
        return parse(content, left_out)
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            return _from_archive(archive)
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, RuntimeError, EOFError) as error:
        raise SkillError("This .zip file cannot be read. It may be damaged, or have a password.") from error


def _from_archive(archive: zipfile.ZipFile) -> Skill:
    """Only reads the text of the skill, in memory: nothing of the archive is written."""
    files = {
        PurePosixPath(entry.filename): entry
        for entry in archive.infolist()
        if not entry.is_dir() and not entry.filename.startswith("__MACOSX/") and not stat.S_ISLNK(entry.external_attr >> 16)
    }
    found = sorted((path for path in files if path.name == _TEXT_FILE), key=lambda path: len(path.parts))
    if not found:
        raise SkillError(f"There is no {_TEXT_FILE} in this .zip file.")
    if len(found) > 1 and len(found[1].parts) == len(found[0].parts):
        raise SkillError("There are several skills in this .zip file. Add them one by one.")
    folder = found[0].parent
    others = [path.relative_to(folder) for path in files if path != found[0] and path.is_relative_to(folder)]
    with archive.open(files[found[0]]) as file:
        # One more than allowed is enough to refuse it: the size that the archive tells can be false.
        content = file.read(_MOST_TEXT_BYTES * 2)
    return parse(content, sorted(str(path) for path in others if path.name != ".DS_Store"))


# --- The folder of the skills ---


def _root() -> Path:
    return Path(settings.NADIR_HOME) / "data" / "skills"


def _folder(name: str) -> Path:
    """The folder of a skill, always inside that of the skills."""
    folder = _root() / name
    if not _NAME.fullmatch(name) or len(name) > LONGEST_NAME or folder.is_symlink():
        raise SkillError("This skill is no longer there.")
    return folder


def get_skill(name: str) -> Skill:
    """
    Raises:
        SkillError: the skill is not there, or its file is damaged.
    """
    folder = _folder(name)
    file = folder / _TEXT_FILE
    if file.is_symlink() or not file.is_file():
        raise SkillError("This skill is no longer there.")
    skill = parse(file.read_bytes())
    state = _state(folder / _STATE_FILE)
    left_out = state.get("left_out")
    return Skill(
        name, skill.description, skill.instructions, skill.others,
        is_on=state.get("is_on") is not False,
        left_out=tuple(map(str, left_out)) if isinstance(left_out, list) else (),
    )


def _state(file: Path) -> dict[str, Any]:
    try:
        state = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def all_skills() -> list[Skill]:
    """By name. A damaged one is left out."""
    try:
        names = sorted(folder.name for folder in _root().iterdir())
    except FileNotFoundError:
        return []
    skills = []
    for name in names:
        try:
            skills.append(get_skill(name))
        except (SkillError, OSError):
            continue
    return skills


def _is_there(name: str) -> bool:
    try:
        get_skill(name)
    except SkillError:
        return False
    return True


def save_skill(skill: Skill, *, replaces: str = "") -> None:
    """Keep a skill, in place of the one it replaces.

    Raises:
        SkillError: another skill has this name.
    """
    if skill.name != replaces and _is_there(skill.name):
        raise SkillError(f"There is already a skill named {skill.name}. Remove it first, or choose another name.")
    folder = _folder(skill.name)
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / _STATE_FILE, json.dumps({"is_on": skill.is_on, "left_out": skill.left_out}))
    _write(folder / _TEXT_FILE, _text(skill))
    if replaces and replaces != skill.name:
        remove_skill(replaces)


def _write(target: Path, text: str) -> None:
    """In one step: a skill is never half written."""
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".new-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(text)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def remove_skill(name: str) -> None:
    shutil.rmtree(_folder(name), ignore_errors=True)


# --- In a conversation ---


def skills_text(names: Any) -> str:
    """What the chosen skills add to the instructions of a conversation.

    Raises:
        SkillError: with a message for the user.
    """
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise SkillError("The page sent an unexpected message. Reload it.")
    texts = []
    for name in dict.fromkeys(names):
        try:
            skill = get_skill(name)
        except SkillError:
            skill = None
        if skill is None or not skill.is_on:
            raise SkillError(f"The skill {name[:LONGEST_NAME]} is off, or no longer there. Reload the page.")
        texts.append(_for_the_model(skill))
    return "\n\n".join(texts)


def _for_the_model(skill: Skill) -> str:
    return f"# Skill: {skill.name}\n\n{skill.description}\n\n{skill.instructions}"


# --- For a specialized model ---


def checked_skill_names(names: Any, owner: str) -> tuple[str, ...]:
    """
    Raises:
        SkillError: with a message for the user.
    """
    if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) and _NAME.fullmatch(name) for name in names):
        raise SkillError(f"{owner}: the skills must be a list of names.")
    return tuple(dict.fromkeys(names))


def text_of_skills_on(names: Iterable[str]) -> str:
    """Without those that are off or removed: the apps still get their answers, and the Skills page says it."""
    skills = []
    for name in names:
        try:
            skills.append(get_skill(name))
        except (SkillError, OSError):
            continue
    return "\n\n".join(_for_the_model(skill) for skill in skills if skill.is_on)


def models_with(name: str) -> list[str]:
    """The specialized models that use this skill, on every Mac."""
    configs = InferenceInstance.anywhere.values_list("server_config", flat=True)
    items = [item for config in configs for item in (config or {}).get("specialized") or []]
    return sorted({item["name"] for item in items if name in (item.get("skills") or [])})


def skills_to_choose(instance: InferenceInstance) -> dict[str, Any]:
    """The skills for the window of the specialized models, with the tokens that each one takes."""
    count, is_exact = token_counter(instance)
    return {
        "skills": [
            {"name": skill.name, "description": skill.description, "tokens": count(_for_the_model(skill))}
            for skill in all_skills() if skill.is_on
        ],
        "isExact": is_exact,
        "context": context_tokens(instance),
    }


def skills_size(names: list[str], instance: InferenceInstance) -> dict[str, Any]:
    """How many tokens the skills take, and how many the model can read, when it is known.

    Raises:
        SkillError: with a message for the user.
    """
    text = skills_text(names)
    count, is_exact = token_counter(instance)
    tokens = count(text)
    size: dict[str, Any] = {"tokens": tokens, "is_exact": is_exact}
    context = context_tokens(instance)
    if context:
        size |= {"context": context, "fits": tokens + _ROOM_TOKENS <= context}
    return size


def token_counter(instance: InferenceInstance) -> tuple[Callable[[str], int], bool]:
    """What counts the tokens of a text for this model, and whether it is exact."""
    # The files of a model of another Mac are there.
    counter = None if instance.mac_id else _tokenizer(str(resolve_model_dir(instance.model_name) / "tokenizer.json"))
    if counter is None:
        # About four characters for a token, when the model does not say.
        return lambda text: len(text) // 4, False
    return lambda text: len(counter.encode(text, add_special_tokens=False).ids), True


@lru_cache(maxsize=1)
def _tokenizer(path: str) -> Any:
    from tokenizers import Tokenizer

    try:
        return Tokenizer.from_file(path)
    except Exception:  # The library raises nothing more precise.
        return None


def context_tokens(instance: InferenceInstance) -> int | None:
    """The longest conversation this server accepts, or None when it is unknown."""
    if instance.mac_id:
        return instance.facts.get("context")
    shape = load_transformer_shape(instance.model_name)
    limits = [(instance.server_config or {}).get("max_kv_size"), shape.max_position_embeddings if shape else None]
    return min((limit for limit in limits if isinstance(limit, int) and limit > 0), default=None)
