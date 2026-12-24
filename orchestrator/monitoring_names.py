"""The names of the models whose texts go to the monitoring tool (MLX-202).

A name is here only when the user agreed, for one address. With another address, another model or a new name, only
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
from orchestrator.monitoring import KeptFile


# In characters, for the conversation and for the answer.
LONGEST_TEXT = 32_000


def _file() -> Path:
    return Path(settings.NADIR_HOME) / "data" / "monitoring-texts.json"


def _read(path: Path) -> dict[str, str]:
    stored = json.loads(path.read_text(encoding="utf-8"))
    return {str(key): str(url) for key, url in stored.items()}


_kept: KeptFile[dict[str, str]] = KeptFile(_file, _read)


def _key(instance_id: int, special: str) -> str:
    """An identifier is never used again: a model that comes back starts with measures only."""
    return f"{instance_id}/{special.casefold()}"


def sends_texts(instance_id: int, special: str, url: str) -> bool:
    """Whether the texts of this name go to this address. ``special`` is empty for the model itself."""
    return (_kept.value() or {}).get(_key(instance_id, special)) == url


@dataclass(frozen=True)
class Agreement:
    """What the user agreed to when a request started. It can be withdrawn while the request waits to be sent."""

    instance_id: int
    special: str
    url: str

    def is_given(self) -> bool:
        return sends_texts(self.instance_id, self.special, self.url)


def choose_texts(instance: InferenceInstance, special: str, url: str, *, is_on: bool) -> None:
    """
    Raises:
        ValueError: with a message for the user.
    """
    if instance.launch_mode not in CHAT_MODES or special not in ("", *specialized_names(instance.server_config)):
        raise ValueError("This model is no longer there. Reload the page.")
    key = _key(instance.pk, special)
    _change(lambda chosen: {**{name: to for name, to in chosen.items() if name != key}, **({key: url} if is_on else {})})


def forget_former_names(instance_id: int, server_config: dict[str, Any]) -> None:
    """A specialized name that was removed, then created again, is a new name."""
    left = {_key(instance_id, name) for name in ("", *specialized_names(server_config))}
    own = f"{instance_id}/"
    _change(lambda chosen: {key: url for key, url in chosen.items() if key in left or not key.startswith(own)})


def forget_all_names() -> None:
    _file().unlink(missing_ok=True)


def _change(change: Callable[[dict[str, str]], dict[str, str]]) -> None:
    before = _kept.value() or {}
    after = change(before)
    if after != before:
        write_settings_file(after, _file())
