"""Do not go through the whole memory of the engine at each question (MLX-308).

After an answer mlx-vlm looks for forgotten objects among all those of the model, that never change: always for Claude's
format, and for OpenAI's when the answer is sent whole. The other answers wait. And seven times in a question, it adds up
the size of each place for the beginnings of texts, most of them empty.
"""

from __future__ import annotations

import gc
import importlib
import logging
from typing import Any

logger = logging.getLogger(__name__)


def install_in_mlx_vlm() -> None:
    try:
        app, manager = importlib.import_module("mlx_vlm.server.app"), importlib.import_module("mlx_vlm.apc").APCManager
        _set_the_model_aside(app)
        _count_the_used_places(manager, importlib.import_module("mlx_vlm.apc")._cache_nbytes)
    except (ImportError, AttributeError):
        logger.warning("The memory of the engine is looked at as a whole at each question: this mlx-vlm works in another way.")


def _set_the_model_aside(app: Any) -> None:
    """What is there once the model is loaded is not searched again, until the model leaves."""
    find, unload = app._get_cached_model, app._unload_model_cache_group
    is_aside = False

    def _find(*given: Any, **options: Any) -> Any:
        nonlocal is_aside
        found = find(*given, **options)
        if not is_aside:
            is_aside = True
            gc.collect()
            gc.freeze()
        return found

    def _unload(cache_group: str) -> bool:
        nonlocal is_aside
        is_aside = False
        gc.unfreeze()
        return unload(cache_group)

    app._get_cached_model, app._unload_model_cache_group = _find, _unload


def _count_the_used_places(manager: Any, size_of: Any) -> None:
    if not callable(manager._resident_bytes_locked):
        raise AttributeError("_resident_bytes_locked")

    def _resident_bytes(self: Any) -> int:
        used = [part for place in self.pool if place.components for part in place.components.values()]
        return sum(part.resident_bytes() for part in used) + sum(size_of(entry.prompt_cache) for entry in self._exact_cache.values())

    manager._resident_bytes_locked = _resident_bytes
