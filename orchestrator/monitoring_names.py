"""The names of the models whose texts go to the monitoring tools (MLX-202).

A name is here only when the user agreed, for one tool and its address. With another address, another model or a new name, only
measures leave. A file that cannot be read means "measures only".
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from django.conf import settings

from mlx_orchestrator.user_settings import write_settings_file
from orchestrator.answer_defaults import CHAT_MODES
from orchestrator.gateway_aliases import specialized_names
from orchestrator.models import InferenceInstance
from orchestrator.monitoring import FIRST, KeptFile


# In characters, for the conversation and for the answer.
LONGEST_TEXT = 32_000


def _file() -> Path:
    return Path(settings.NADIR_HOME) / "data" / "monitoring-texts.json"


def _read(path: Path) -> dict[str, str]:
    stored = json.loads(path.read_text(encoding="utf-8"))
    return {str(key): str(url) for key, url in stored.items()}


_kept: KeptFile[dict[str, str]] = KeptFile(_file, _read)


def _key(instance_id: int, special: str, tool_id: str) -> str:
    """An identifier is never used again: a model that comes back starts with measures only.

    The first tool has no number here: it was once the only one.
    """
    return f"{_prefix(tool_id)}{instance_id}/{special.casefold()}"


def _prefix(tool_id: str) -> str:
    return "" if tool_id == FIRST else f"{tool_id}:"


def _parts(key: str) -> tuple[str, str]:
    """The number of the tool, and the one of the model."""
    tool_id, _, instance_id = key.partition("/")[0].rpartition(":")
    return tool_id or FIRST, instance_id


def sends_texts(instance_id: int, special: str, url: str, tool_id: str = FIRST) -> bool:
    """Whether the texts of this name go to this tool, at this address. ``special`` is empty for the model itself."""
    return (_kept.value() or {}).get(_key(instance_id, special, tool_id)) == url


@dataclass(frozen=True)
class Agreement:
    """What the user agreed to when a request started. It can be withdrawn while the request waits to be sent."""

    instance_id: int
    special: str
    url: str
    tool_id: str = FIRST

    def is_given(self) -> bool:
        return sends_texts(self.instance_id, self.special, self.url, self.tool_id)


def choose_texts(instance: InferenceInstance, special: str, url: str, *, is_on: bool, tool_id: str = FIRST) -> None:
    """
    Raises:
        ValueError: with a message for the user.
    """
    if instance.launch_mode not in CHAT_MODES or special not in ("", *specialized_names(instance.server_config)):
        raise ValueError("This model is no longer there. Reload the page.")
    key = _key(instance.pk, special, tool_id)
    _change(lambda chosen: {**{name: to for name, to in chosen.items() if name != key}, **({key: url} if is_on else {})})


def forget_former_names(instance_id: int, server_config: dict[str, Any]) -> None:
    """A specialized name that was removed, then created again, is a new name."""
    left = {name.casefold() for name in ("", *specialized_names(server_config))}
    _change(lambda chosen: {
        key: url for key, url in chosen.items()
        if _parts(key)[1] != str(instance_id) or key.partition("/")[2] in left
    })


def forget_all_names(tool_id: str = FIRST) -> None:
    """All the names go back to measures only, for this tool."""
    _change(lambda chosen: {key: url for key, url in chosen.items() if _parts(key)[0] != tool_id})


def _change(change: Callable[[dict[str, str]], dict[str, str]]) -> None:
    before = _kept.value() or {}
    after = change(before)
    if after != before:
        write_settings_file(after, _file())
