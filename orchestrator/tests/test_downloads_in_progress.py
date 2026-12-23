"""A model that is still downloading is not shown as finished (MLX-183)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model

from orchestrator import downloader, views
from orchestrator.model_utils import is_model_complete, reconcile_stale_downloads, sync_model_download_status
from orchestrator.models import ModelDownload

pytestmark = [pytest.mark.ticket("MLX-183"), pytest.mark.django_db]

INDEX = "model.safetensors.index.json"


def shard(number: int) -> str:
    return f"model-{number:05}-of-00003.safetensors"


@pytest.fixture
def folder(tmp_path, settings) -> Path:
    """The first of three parts is there. The index is not, as when Hugging Face sends it late."""
    settings.MODELS_DIR = tmp_path
    path = tmp_path / "Big-100B"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"model_type": "glm4_moe"}))
    (path / shard(1)).write_bytes(b"weights")
    return path


def record_of(folder: Path, status: str = "DOWNLOADING") -> ModelDownload:
    return ModelDownload.objects.create(repo_id=f"maker/{folder.name}", local_path=str(folder), status=status)


def finish(folder: Path) -> None:
    for number in (2, 3):
        (folder / shard(number)).write_bytes(b"weights")


@pytest.mark.ac("MLX-183:AC1")
def test_without_its_index_a_model_needs_all_its_parts(folder) -> None:
    assert not is_model_complete(folder)
    (folder / shard(2)).write_bytes(b"weights")
    assert not is_model_complete(folder)
    (folder / shard(3)).write_bytes(b"weights")
    assert is_model_complete(folder)


@pytest.mark.ac("MLX-183:AC1")
def test_the_index_and_other_names_are_read_as_before(folder) -> None:
    (folder / INDEX).write_text(json.dumps({"weight_map": {"a": shard(1)}}))
    assert is_model_complete(folder)
    (folder / INDEX).unlink()
    (folder / shard(1)).rename(folder / "weights.safetensors")
    assert is_model_complete(folder)


@pytest.mark.ac("MLX-183:AC2")
def test_a_page_never_ends_a_download_in_progress(folder) -> None:
    finish(folder)
    running, stopped = record_of(folder), ModelDownload.objects.create(
        repo_id="other/Big-100B", local_path=str(folder), status="FAILED", error_message="No network")
    sync_model_download_status()
    running.refresh_from_db()
    stopped.refresh_from_db()
    assert (running.status, stopped.status, stopped.error_message) == ("DOWNLOADING", "COMPLETED", "")


@pytest.mark.ac("MLX-183:AC2")
@pytest.mark.parametrize(("is_whole", "status"), [(True, "COMPLETED"), (False, "FAILED")])
def test_a_restart_still_tells_how_a_download_ended(folder, is_whole, status) -> None:
    if is_whole:
        finish(folder)
    record = record_of(folder)
    reconcile_stale_downloads()
    record.refresh_from_db()
    assert record.status == status


@pytest.mark.ac("MLX-183:AC3")
def test_every_download_is_shown_until_it_ends(folder, client, monkeypatch) -> None:
    monkeypatch.setattr(views, "ensure_downloads_reconciled", lambda: None)
    monkeypatch.setattr(downloader, "start_if_first", lambda name: None)
    other = folder.parent / "Second-95B"
    other.mkdir()
    first, second = record_of(folder), record_of(other)
    client.force_login(get_user_model().objects.create_user("downloader"))

    def shown() -> list[bool]:
        html = client.get("/servers/").content.decode()
        return [f'data-download="{record.pk}"' in html for record in (first, second)]

    assert shown() == [True, True]
    monkeypatch.setattr(downloader, "snapshot_download", lambda **_options: finish(folder))
    downloader._download_thread(first.repo_id, first.pk)
    assert shown() == [False, True]
