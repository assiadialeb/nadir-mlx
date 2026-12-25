"""Keep the beginning of several long conversations in the prompt cache of mlx-vlm (MLX-256).

As it comes, one long request takes every place and removes the other conversations: each message then reads its whole
conversation again, although most of the memory is free. Here the memory is the limit, and what serves least goes first.
"""

from __future__ import annotations

import importlib
import inspect
import logging
from typing import Any

logger = logging.getLogger(__name__)

# The memory limit comes first. 32,768 blocks of 16 tokens are 524,288 tokens.
LIMITS = {"APC_NUM_BLOCKS": "32768", "APC_CHECKPOINT_ENTRIES": "64"}
# States that one request can keep along its way: another question on the same document starts from there.
_MOST_FOR_ONE = 8
_KNOWN = {
    "store_exact_cache": ["self", "token_ids", "prompt_cache", "extra_hash"],
    "release": ["self", "blocks"],
}


def install_in_mlx_vlm() -> None:
    try:
        manager = importlib.import_module("mlx_vlm.apc").APCManager
        coordinator = importlib.import_module("mlx_vlm.apc_coordinator").APCCoordinator
        store, release, lengths = manager.store_exact_cache, manager.release, coordinator.checkpoint_lengths
        if any(list(inspect.signature(getattr(manager, name)).parameters) != known for name, known in _KNOWN.items()):
            raise AttributeError("signature")
    except (ImportError, AttributeError):
        logger.warning("Long conversations may be read again more often: this mlx-vlm works in another way.")
        return

    def store_exact_cache(self: Any, token_ids: Any, *given: Any, **options: Any) -> bool:
        is_stored = store(self, token_ids, *given, **options)
        if is_stored:
            with self.lock:
                _put_steps_first(self._exact_cache)
        return is_stored

    def release_end_first(self: Any, blocks: Any) -> None:
        """The first released is the first removed. Without its beginning, the rest of a conversation is useless."""
        release(self, list(blocks)[::-1])

    def checkpoint_lengths(self: Any, *given: Any, **options: Any) -> list[int]:
        """The engine lets one request fill the whole cache."""
        manager = self.manager
        with manager.lock:
            most = manager._exact_cache_max
            manager._exact_cache_max = min(most, _MOST_FOR_ONE)
            try:
                return lengths(self, *given, **options)
            finally:
                manager._exact_cache_max = most

    manager.store_exact_cache, manager.release = store_exact_cache, release_end_first
    coordinator.checkpoint_lengths = checkpoint_lengths


def _put_steps_first(entries: Any) -> None:
    """The first entries are removed first: the steps of the newest conversation, not the end of another one.

    A step that another conversation shares, such as long instructions, keeps its place.
    """
    newest = entries[next(reversed(entries))]
    steps = [key for key, entry in entries.items() if entry is not newest and _continues(newest, entry)]
    others = [entry for entry in entries.values() if entry is not newest and not _continues(newest, entry)]
    for key in reversed(steps):
        if not any(_continues(other, entries[key]) for other in others):
            entries.move_to_end(key, last=False)


def _continues(entry: Any, start: Any) -> bool:
    size = len(start.token_ids)
    return entry.extra_hash == start.extra_hash and entry.token_ids[:size] == start.token_ids
