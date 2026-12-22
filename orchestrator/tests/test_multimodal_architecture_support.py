"""Multimodal is only offered for architectures the installed mlx-vlm implements (MLX-143)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from django.contrib.auth import get_user_model
from django.test import override_settings
from django.urls import reverse

from orchestrator.model_utils import get_model_capabilities
from orchestrator.server_manager import _validated_model_path
from orchestrator.ui_selectors import build_models_by_server_type

pytestmark = pytest.mark.ticket("MLX-143")

VISION = {"vision_config": {"model_type": "pixtral"}}


@pytest.fixture
def models_dir(tmp_path: Path):
    root = tmp_path / "models"
    root.mkdir()
    with override_settings(MODELS_DIR=str(root)):
        yield root


@pytest.fixture(autouse=True)
def fake_mlx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install an mlx_vlm that implements only mistral5; mlx_lm knows nothing."""
    models = tmp_path / "mlx_vlm" / "models"
    models.mkdir(parents=True)
    (models / "mistral5.py").write_text("raise RuntimeError('must not be imported')\n")

    def _get_classes(config: dict) -> None:
        raise ValueError("Model type not supported.")

    packages = {
        "mlx_vlm": {"__path__": [str(models.parent)]},
        "mlx_vlm.models": {"__path__": [str(models)]},
        "mlx_vlm.speculative": {"__path__": []},
        "mlx_vlm.speculative.drafters": {"__path__": []},
        "mlx_vlm.utils": {
            "get_model_type": lambda config: {"remapped": "mistral5"}.get(
                config["model_type"], config["model_type"]
            )
        },
        "mlx_lm": {},
        "mlx_lm.utils": {"_get_classes": _get_classes},
    }
    for name, attributes in packages.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    return models


def _write_model(models_dir: Path, name: str, config: dict) -> str:
    folder = models_dir / name
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"w")
    return name


def test_unknown_architecture_is_not_offered(models_dir) -> None:
    name = _write_model(models_dir, "Chonk-oQ4e-mtp", {"model_type": "mistral_large5", **VISION})
    caps = get_model_capabilities(name)

    assert caps["supports_multimodal"] is False
    assert name not in build_models_by_server_type([{"name": name, **caps}])["MULTIMODAL"]


@pytest.mark.parametrize("model_type", ["mistral5", "remapped"])
def test_known_architecture_is_offered_without_importing_it(models_dir, model_type) -> None:
    name = _write_model(models_dir, "Chonk-4bit", {"model_type": model_type, **VISION})

    assert get_model_capabilities(name)["supports_multimodal"] is True
    assert _validated_model_path(name, "MULTIMODAL").endswith(name)


def test_multimodal_comes_back_once_mlx_vlm_supports_it(models_dir, fake_mlx) -> None:
    name = _write_model(models_dir, "Chonk-oQ4e-mtp", {"model_type": "mistral_large5", **VISION})
    (fake_mlx / "mistral_large5.py").touch()

    assert get_model_capabilities(name)["supports_multimodal"] is True


def test_launch_is_rejected_with_the_model_type(models_dir) -> None:
    name = _write_model(models_dir, "Chonk-oQ4e-mtp", {"model_type": "mistral_large5", **VISION})

    with pytest.raises(ValueError, match="mlx-vlm does not support model type 'mistral_large5'"):
        _validated_model_path(name, "MULTIMODAL")
    with pytest.raises(ValueError) as excinfo:
        _validated_model_path(name, "TEXT")
    assert "Use Multimodal" not in str(excinfo.value)


def test_text_only_model_keeps_the_generic_message(models_dir) -> None:
    name = _write_model(models_dir, "Text-7B", {"model_type": "mistral5"})

    with pytest.raises(ValueError, match="does not support multimodal inference"):
        _validated_model_path(name, "MULTIMODAL")


def test_missing_mlx_vlm_does_not_hide_models(models_dir, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", None)
    name = _write_model(models_dir, "Chonk", {"model_type": "mistral_large5", **VISION})

    assert get_model_capabilities(name)["supports_multimodal"] is True


@pytest.mark.django_db
def test_installed_page_explains_why_a_model_has_no_mode(models_dir, client) -> None:
    _write_model(models_dir, "Chonk-oQ4e-mtp", {"model_type": "mistral_large5", **VISION})
    _write_model(models_dir, "Chonk-4bit", {"model_type": "mistral5", **VISION})
    client.force_login(get_user_model().objects.create_user("operator"))

    html = client.get(reverse("models")).content.decode()

    assert html.count("Cannot be served") == 1
    assert "<code>mistral_large5</code>" in html
