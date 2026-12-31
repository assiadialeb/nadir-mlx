"""The engine does not go through its whole memory at each question (MLX-308)."""

from __future__ import annotations

import gc
import logging
from types import SimpleNamespace

import pytest

from orchestrator import engine_memory

pytestmark = pytest.mark.ticket("MLX-308")


class Part:
    def __init__(self, size):
        self.size = size

    def resident_bytes(self):
        return self.size


class Manager:
    def __init__(self):
        places = [{}, {"kv": Part(3), "state": Part(4)}, {}, {"kv": Part(5)}]
        self.pool = [SimpleNamespace(components=parts) for parts in places]
        self._exact_cache = {"text": SimpleNamespace(prompt_cache=100)}

    def _resident_bytes_locked(self):
        parts = sum(part.resident_bytes() for place in self.pool for part in place.components.values())
        return parts + sum(entry.prompt_cache for entry in self._exact_cache.values())


@pytest.fixture()
def engine(monkeypatch):
    """The parts of mlx-vlm that load a model, remove it, and keep the beginnings of texts."""
    manager = type("APCManager", (Manager,), {})
    app = SimpleNamespace(_get_cached_model=lambda name, **_options: f"{name} loaded", _unload_model_cache_group=lambda group: group == "text")
    modules = {"mlx_vlm.server.app": app, "mlx_vlm.apc": SimpleNamespace(APCManager=manager, _cache_nbytes=lambda size: size)}
    monkeypatch.setattr(engine_memory.importlib, "import_module", modules.__getitem__)
    yield SimpleNamespace(app=app, manager=manager)
    gc.unfreeze()


@pytest.mark.ac("MLX-308:AC1")
def test_the_model_is_set_aside_once(engine, monkeypatch):
    engine_memory.install_in_mlx_vlm()
    assert engine.app._get_cached_model("qwen", model_kind="auto") == "qwen loaded"
    assert gc.get_freeze_count() > 1000

    monkeypatch.setattr(engine_memory.gc, "freeze", lambda: pytest.fail("a second time"))
    assert engine.app._get_cached_model("qwen") == "qwen loaded"


@pytest.mark.ac("MLX-308:AC2")
def test_a_model_that_leaves_is_searched_again(engine):
    engine_memory.install_in_mlx_vlm()
    for _ in range(2):
        engine.app._get_cached_model("qwen")
        assert gc.get_freeze_count() > 1000
        assert engine.app._unload_model_cache_group("text") is True
        assert gc.get_freeze_count() == 0


@pytest.mark.ac("MLX-308:AC3")
def test_the_size_is_the_same(engine):
    before = engine.manager()._resident_bytes_locked()
    engine_memory.install_in_mlx_vlm()

    assert engine.manager()._resident_bytes_locked() == before == 112


@pytest.mark.ac("MLX-308:AC4")
def test_another_mlx_vlm_keeps_its_way_and_the_log_says_so(engine, caplog):
    del engine.app._unload_model_cache_group
    find = engine.app._get_cached_model
    with caplog.at_level(logging.WARNING, logger=engine_memory.__name__):
        engine_memory.install_in_mlx_vlm()

    assert "works in another way" in caplog.text and engine.app._get_cached_model is find
