"""Each Mac only downloads the files that hold its layers of a shared model (MLX-296).

A folder with some of the files has a mark. It is never a model of its Mac: only its part of a shared model uses it.
"""

from __future__ import annotations

import logging
import re
from math import ceil
from pathlib import Path
from typing import Any

from django.conf import settings
from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field, PositiveInt, ValidationError, field_validator, model_validator

from orchestrator.downloader import start_model_download
from orchestrator.huggingface_client import huggingface_key
from orchestrator.macs.split import files_of_part
from orchestrator.model_utils import get_folder_name, is_model_complete, resolve_model_dir, validate_hf_repo_id
from orchestrator.models import ModelDownload

logger = logging.getLogger(__name__)

MOST_MACS = 8
_MARK = ".nadir-part.json"
_COMMIT = re.compile(r"[0-9a-f]{40}")
_GB = 1000**3
# Taken by the second step, or of no use to the engine.
_HEAVY = ["*.safetensors", "*.bin", "*.gguf", "*.npz", "*.pt", "*.pth", "*.onnx", "*.h5", "*.msgpack"]


class Cut(BaseModel):
    """The layers of each Mac, the main one first, and which part is for this Mac."""

    parts: list[PositiveInt] = Field(min_length=2, max_length=MOST_MACS)
    rank: PositiveInt
    # The Macs work together on each layer, by the direct cable: ``parts`` is then only what each one weighs (MLX-297).
    direct: bool = False

    @model_validator(mode="after")
    def _is_one_of_them(self) -> Cut:
        if self.rank >= len(self.parts):
            raise ValueError("There is no such part.")
        return self


class Wanted(Cut):
    repo_id: str = Field(max_length=255)
    # The same version of the files as on the main Mac. Empty: the last one.
    revision: str = Field(default="", pattern=r"^([0-9a-f]{40})?$")

    _has_good_name = field_validator("repo_id")(validate_hf_repo_id)


class Kept(Cut):
    """What a helper has for its last part of a model: the size of each of its files of weights."""

    files: dict[str, int] = {}


# --- On a helper ---


def download_part(wanted: Wanted) -> None:
    """With the Hugging Face key of this Mac. The files that are already there stay.

    Raises:
        ValueError, RuntimeError: refused, with the reason for the user.
    """
    folder = resolve_model_dir(get_folder_name(wanted.repo_id))
    logger.info("The main Mac asks: the files of part %s of %s", wanted.rank, wanted.repo_id)
    start_model_download(wanted.repo_id, when_ready=lambda _folder: None, fetch=lambda: _fetch(wanted, folder))
    if folder.is_dir():
        _mark(folder, wanted)


def _fetch(wanted: Wanted, folder: Path) -> None:
    given = {"repo_id": wanted.repo_id, "revision": wanted.revision or None, "local_dir": str(folder), "token": huggingface_key()}
    snapshot_download(**given, ignore_patterns=_HEAVY)
    _mark(folder, wanted)
    files = files_of_part(folder, wanted.parts, wanted.rank, wanted.direct)
    snapshot_download(**given, allow_patterns=sorted(files))
    if absent := [name for name in files if not (folder / name).is_file()]:
        raise RuntimeError(f"Hugging Face does not have {absent[0]}.")


def _mark(folder: Path, cut: Cut) -> None:
    (folder / _MARK).write_text(Cut(parts=cut.parts, rank=cut.rank, direct=cut.direct).model_dump_json(), encoding="utf-8")


def kept_parts() -> dict[str, Kept]:
    """For each folder that a shared model uses, complete or not."""
    found = {}
    for mark in sorted(Path(settings.MODELS_DIR).glob(f"*/{_MARK}")):
        try:
            cut = Cut.model_validate_json(mark.read_bytes())
            sizes = {file.name: file.stat().st_size for file in mark.parent.glob("*.safetensors")}
        except (OSError, ValidationError):
            continue  # Deleted since, or written by another program.
        found[mark.parent.name] = Kept(**cut.model_dump(), files=sizes)
    return found


def partial_models() -> list[dict[str, Any]]:
    """For the page of this Mac: the folders that no model of this Mac can use, and that take disk space."""
    waited = set(map(get_folder_name, ModelDownload.objects.filter(status="DOWNLOADING").values_list("repo_id", flat=True)))
    return [
        {"name": name, "gb": ceil(sum(kept.files.values()) / _GB), "layers": kept.parts[kept.rank], "of": sum(kept.parts)}
        for name, kept in kept_parts().items() if name not in waited and not is_model_complete(resolve_model_dir(name))
    ]


# --- On the main Mac ---


def origin_of(folder: str) -> tuple[str, str] | None:
    """The repository of Hugging Face where this Mac took a model, and its version. None: it came in another way."""
    known = ModelDownload.objects.filter(repo_id__endswith=f"/{folder}", status="COMPLETED").first()
    if known is None:
        return None
    note = resolve_model_dir(folder) / ".cache" / "huggingface" / "download" / "config.json.metadata"
    try:
        commit = note.read_text(encoding="utf-8").split("\n", 1)[0]
    except OSError:
        commit = ""
    return known.repo_id, commit if _COMMIT.fullmatch(commit) else ""


def needed(folder: str, parts: list[int], rank: int, direct: bool = False) -> dict[str, int]:
    """The files of weights for a part, and their sizes on this Mac, that has them all."""
    path = resolve_model_dir(folder)
    try:
        return {name: (path / name).stat().st_size for name in files_of_part(path, parts, rank, direct)}
    except (OSError, ValueError):
        return {}  # This Mac lost the model: its start tells it.


def missing_bytes(folder: str, parts: list[int], rank: int, kept: Kept | None, direct: bool = False) -> int:
    """What a helper without the whole model still has to download."""
    there = kept.files if kept else {}
    return sum(size for name, size in needed(folder, parts, rank, direct).items() if there.get(name) != size)

