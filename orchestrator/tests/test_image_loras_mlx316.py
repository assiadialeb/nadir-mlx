"""LoRA files of the image models (MLX-316)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from orchestrator import image_server, mlx_image_launcher
from orchestrator.image_loras import read_loras
from orchestrator.image_model_loader import load_image_model, resolve_image_profile
from orchestrator.macs import copies
from orchestrator.mcp import options
from orchestrator.server_config_schema import validate_and_normalize_server_config
from orchestrator.server_manager import _build_launch_command

pytestmark = pytest.mark.ticket("MLX-316")

KLEIN = "flux2-klein-4b-mflux-q4"


@pytest.fixture
def models(tmp_path, settings) -> Path:
    settings.MODELS_DIR = str(tmp_path / "models")
    for path in (tmp_path / "models" / "loras", tmp_path / "models" / KLEIN):
        path.mkdir(parents=True)
    for file in ("models/loras/pixel.safetensors", "models/loras/notes.txt", "private.safetensors"):
        (tmp_path / file).write_bytes(b"0")
    return tmp_path / "models"


def checked(*loras) -> dict:
    return validate_and_normalize_server_config("IMAGE", {"advanced": {"loras": list(loras)}}, KLEIN)


@pytest.mark.ac("MLX-316:AC1")
def test_each_file_has_its_strength(models) -> None:
    given = ["loras/pixel.safetensors", {"path": "loras/pixel.safetensors", "scale": 0.1}]
    config = checked(*given)
    assert config["advanced"]["loras"] == given
    command = _build_launch_command(str(models / KLEIN), 11499, "IMAGE", config, KLEIN)
    path = str(models.resolve() / "loras/pixel.safetensors")
    assert json.loads(command[command.index("--loras") + 1]) == [{"path": path, "scale": 1.0}, {"path": path, "scale": 0.1}]
    assert "--loras" not in _build_launch_command(str(models / KLEIN), 11499, "IMAGE", checked(), KLEIN)


@pytest.mark.ac("MLX-316:AC2")
@pytest.mark.ac("MLX-316:AC3")
@pytest.mark.parametrize(("lora", "reason"), [
    ("../private.safetensors", "must be in the models folder"),
    ("/etc/a.safetensors", "must be in the models folder"),
    ("loras/gone.safetensors", "is not a .safetensors file"),
    ("loras/notes.txt", "is not a .safetensors file"),
    ("loras", "is not a .safetensors file"),
    ({"scale": 1}, "write each file as"),
    ({"path": "loras/pixel.safetensors", "strength": 1}, "write each file as"),
    ({"path": "loras/pixel.safetensors", "scale": "1"}, "must be a number"),
    ({"path": "loras/pixel.safetensors", "scale": True}, "must be a number"),
    ({"path": "loras/pixel.safetensors", "scale": 9}, "must be a number"),
])
def test_a_wrong_file_is_refused_with_the_reason(models, lora, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        checked(lora)


@pytest.mark.ac("MLX-316:AC2")
def test_a_link_out_of_the_models_folder_is_refused(models) -> None:
    (models / "loras/link.safetensors").symlink_to(models.parent / "private.safetensors")
    with pytest.raises(ValueError, match="must be in the models folder"):
        checked("loras/link.safetensors")
    with pytest.raises(ValueError, match="a list of files"):
        read_loras("loras/pixel.safetensors", models)


@pytest.fixture
def engine(monkeypatch) -> list[dict]:
    """The image engine, without it. What each model gets is kept."""
    got: list[dict] = []
    configs = SimpleNamespace(
        from_name=lambda *_given, **_options: "config",
        **{name: lambda: "config" for name in ("flux2_klein_4b", "z_image_turbo", "qwen_image", "fibo")},
    )
    doors = {
        "mflux.models.common.config": {"ModelConfig": configs},
        "mflux.models.flux.variants.txt2img.flux": {"Flux1": None},
        "mflux.models.flux2.variants": {"Flux2Klein": None},
        "mflux.models.z_image": {"ZImageTurbo": None},
        "mflux.models.qwen.variants.txt2img.qwen_image": {"QwenImage": None},
        "mflux.models.fibo.variants.txt2img.fibo": {"FIBO": None},
    }
    for module, names in doors.items():
        made = {name: value or (lambda **options: got.append(options)) for name, value in names.items()}
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**made))
    monkeypatch.setattr("orchestrator.image_model_loader.register_progress_logger", lambda _model: None)
    return got


@pytest.mark.ac("MLX-316:AC1")
@pytest.mark.parametrize("name", ["FLUX.1-schnell-4bit", KLEIN, "z-image-turbo-4bit", "qwen-image-4bit"])
def test_the_engine_gets_the_files_and_the_strengths(engine, name) -> None:
    path = Path("/models") / name
    load_image_model(path, resolve_image_profile(path), [{"path": "/a", "scale": 1.0}, {"path": "/b", "scale": 0.5}])
    load_image_model(path, resolve_image_profile(path))
    common = {"quantize": 4, "model_path": str(path), "model_config": "config"}
    assert engine == [{**common, "lora_paths": ["/a", "/b"], "lora_scales": [1.0, 0.5]}, common]


@pytest.mark.ac("MLX-316:AC4")
def test_a_family_without_loras_says_so(engine) -> None:
    path = Path("/models/fibo-4bit")
    with pytest.raises(ValueError, match="family \\(fibo\\) do not take LoRA"):
        load_image_model(path, resolve_image_profile(path), [{"path": "/a", "scale": 1.0}])
    load_image_model(path, resolve_image_profile(path))
    assert len(engine) == 1


@pytest.mark.ac("MLX-316:AC3")
def test_the_start_says_why_a_file_does_not_fit(models, monkeypatch) -> None:
    def load(_path, _profile, loras):
        raise ValueError(f"No LoRA layers were applied from {loras[0]['path']}." if loras else "broken")

    monkeypatch.setattr(image_server, "load_image_model", load)
    # It would stay closed for the tests that follow.
    monkeypatch.setattr(mlx_image_launcher, "refuse_model_code", lambda _argv: None)
    start = ["launcher", "--model", str(models / KLEIN), "--port", "1"]
    monkeypatch.setattr(sys, "argv", [*start, "--loras", '[{"path": "other", "scale": 1.0}]'])
    with pytest.raises(SystemExit, match="did not start with its LoRA files: No LoRA layers were applied from other"):
        mlx_image_launcher.main()
    monkeypatch.setattr(sys, "argv", start)
    with pytest.raises(ValueError, match="broken"):
        mlx_image_launcher.main()


@pytest.mark.ac("MLX-316:AC6")
def test_only_the_page_of_this_mac_chooses_the_files() -> None:
    assert "loras" in options._READ_ONLY
    assert "loras" in copies.OWN
