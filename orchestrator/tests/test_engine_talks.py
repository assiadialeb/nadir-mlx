"""Several long conversations stay in the prompt cache of mlx-vlm (MLX-256)."""

from __future__ import annotations

import logging
import sys
import threading
from collections import OrderedDict
from types import ModuleType, SimpleNamespace

import pytest

from orchestrator import engine_talks

pytestmark = pytest.mark.ticket("MLX-256")


def engine():
    """What mlx-vlm 0.8.6 does with its entries, without the models."""

    class APCManager:
        def __init__(self, most):
            self.lock, self._exact_cache_max = threading.RLock(), most
            self._exact_cache, self.released = OrderedDict(), []

        def store_exact_cache(self, token_ids, prompt_cache, *, extra_hash=0):
            if not prompt_cache:
                return False
            key = (tuple(token_ids), extra_hash)
            self._exact_cache[key] = SimpleNamespace(token_ids=key[0], extra_hash=extra_hash)
            self._exact_cache.move_to_end(key)
            while len(self._exact_cache) > self._exact_cache_max:
                self._exact_cache.popitem(last=False)
            return True

        def release(self, blocks):
            self.released += blocks

    class APCCoordinator:
        def __init__(self, manager):
            self.manager = manager

        def checkpoint_lengths(self, token_ids, media_token_ids, *, extra_hash=0):
            if media_token_ids:
                raise ValueError
            return list(range(1, len(token_ids) + 1))[-self.manager._exact_cache_max:]

    return APCManager, APCCoordinator


@pytest.fixture()
def classes(monkeypatch):
    manager, coordinator = engine()
    for name, held in (("apc", {"APCManager": manager}), ("apc_coordinator", {"APCCoordinator": coordinator})):
        module = ModuleType(f"mlx_vlm.{name}")
        vars(module).update(held)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return manager, coordinator


def read(manager, coordinator, text, extra_hash=0):
    """A request: the engine keeps some states along its way."""
    for size in coordinator(manager).checkpoint_lengths(text, set()):
        manager.store_exact_cache(text[:size], ["state"], extra_hash=extra_hash)


def kept(manager):
    return ["".join(entry.token_ids) for entry in manager._exact_cache.values()]


@pytest.mark.ac("AC1")
def test_ac1_alone_the_engine_forgets_the_other_conversations(classes):
    manager, coordinator = classes[0](8), classes[1]
    read(manager, coordinator, "a" * 20)
    read(manager, coordinator, "b" * 20)
    assert not any(text.startswith("a") for text in kept(manager))


@pytest.mark.ac("AC2")
def test_ac2_the_steps_go_before_the_end_of_another_conversation(classes):
    engine_talks.install_in_mlx_vlm()
    manager, coordinator = classes[0](10), classes[1]
    for letter in "abcde":
        read(manager, coordinator, letter * 20)
    assert {letter * 20 for letter in "abcde"} <= set(kept(manager))
    assert len(kept(manager)) == 10
    # The next message: the former end of this conversation is only a step now.
    read(manager, coordinator, "a" * 25)
    assert kept(manager)[-1] == "a" * 25
    assert {letter * 20 for letter in "bcde"} <= set(kept(manager))


@pytest.mark.ac("AC2")
def test_ac2_what_two_conversations_share_keeps_its_place(classes):
    engine_talks.install_in_mlx_vlm()
    manager = classes[0](4)
    for text in ("rules", "rules-one", "rules", "rules-two", "x", "xy"):
        manager.store_exact_cache(text, ["state"])
    # "x" is a step of "xy" alone: the first to go.
    assert kept(manager) == ["x", "rules", "rules-two", "xy"]


def test_another_image_is_another_conversation(classes):
    engine_talks.install_in_mlx_vlm()
    manager = classes[0](4)
    manager.store_exact_cache("ab", ["state"], extra_hash=1)
    manager.store_exact_cache("z", ["state"])
    manager.store_exact_cache("abc", ["state"], extra_hash=2)
    assert kept(manager) == ["ab", "z", "abc"]
    assert manager.store_exact_cache("abcd", []) is False


@pytest.mark.ac("AC3")
def test_ac3_one_request_does_not_take_every_place(classes):
    engine_talks.install_in_mlx_vlm()
    manager, coordinator = classes[0](64), classes[1]
    assert len(coordinator(manager).checkpoint_lengths("a" * 100, set())) == 8
    with pytest.raises(ValueError):
        coordinator(manager).checkpoint_lengths("a", {1})
    assert manager._exact_cache_max == 64


@pytest.mark.ac("AC2")
def test_ac2_the_beginning_of_a_conversation_is_removed_last(classes):
    engine_talks.install_in_mlx_vlm()
    manager = classes[0](4)
    manager.release(iter(["start", "middle", "end"]))
    assert manager.released == ["end", "middle", "start"]


def test_another_engine_is_left_as_it_is(classes, monkeypatch, caplog):
    manager, _coordinator = classes
    release = manager.release
    monkeypatch.setattr(manager, "store_exact_cache", lambda self, tokens: True)
    with caplog.at_level(logging.WARNING):
        engine_talks.install_in_mlx_vlm()
    assert "read again" in caplog.text
    assert manager.release is release
