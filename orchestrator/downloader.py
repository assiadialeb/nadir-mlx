import os
import logging
import threading
from collections.abc import Callable

from huggingface_hub import snapshot_download
from django.conf import settings

from .first_model import start_if_first
from .huggingface_client import download_error, huggingface_key
from .instance_locks import USER_ACTION_SLOT_WAIT_SECONDS, download_lock, is_downloading
from .models import ModelDownload
from .models_folder import assert_available
from .model_support import refuse_unknown_architecture
from .model_utils import (
    get_folder_name,
    get_model_path,
    is_model_complete,
    validate_hf_repo_id,
)
from .ui_selectors import infer_hf_model_capabilities, main_mode


logger = logging.getLogger(__name__)


def _download(
    repo_id: str, download_id: int, when_ready: Callable[[str], None] | None, fetch: Callable[[], None] | None,
) -> None:
    with download_lock(repo_id, wait_seconds=USER_ACTION_SLOT_WAIT_SECONDS) as is_mine:
        if is_mine:
            # A page can have found it without its lock, just before.
            ModelDownload.objects.filter(pk=download_id).update(status="DOWNLOADING", error_message="")
            _download_thread(repo_id, download_id, when_ready, fetch)


def _download_thread(
    repo_id: str, download_id: int, when_ready: Callable[[str], None] | None = None, fetch: Callable[[], None] | None = None,
) -> None:
    record = ModelDownload.objects.get(id=download_id)
    local_dir = record.local_path

    try:
        # Checked here too: never create a folder in place of an unplugged disk.
        assert_available()
        os.makedirs(settings.MODELS_DIR, exist_ok=True)

        if fetch:
            fetch()
            if not is_model_complete(local_dir):
                record.delete()  # Some of the files are no model of this Mac.
                return
        else:
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_dir,
                token=huggingface_key(),
            )

        if not is_model_complete(local_dir):
            raise RuntimeError("Download finished but model files are incomplete.")

        record.status = "COMPLETED"
        record.error_message = ""
        record.save(update_fields=["status", "error_message"])
    except Exception as exc:
        record.refresh_from_db()
        if is_model_complete(local_dir):
            record.status = "COMPLETED"
            record.error_message = ""
        else:
            record.status = "FAILED"
            record.error_message = download_error(exc, repo_id)
        record.save(update_fields=["status", "error_message"])
    if record.status == "COMPLETED":
        try:
            (when_ready or start_if_first)(get_folder_name(repo_id))
        except Exception:
            logger.exception("%s is downloaded, but could not be added", repo_id)


def _reject_folder_used_by_other_repo(repo_id: str, local_dir: str) -> None:
    """Refuse a download whose folder already holds another publisher's model.

    Folders are named after the repo without its publisher, so two publishers
    can share one: files would mix, or the wrong model would pass as installed.
    """
    # Compare against a listing so no path is opened from the submitted repo id.
    models_dir = settings.MODELS_DIR
    existing_folders = os.listdir(models_dir) if os.path.isdir(models_dir) else []
    folder_name = get_folder_name(repo_id)
    if folder_name not in existing_folders:
        return

    other = ModelDownload.objects.filter(local_path=local_dir).exclude(repo_id=repo_id).first()
    if other:
        raise ValueError(
            f"The folder {folder_name} already holds {other.repo_id}. "
            "Delete that model before downloading this one."
        )


def start_model_download(
    repo_id: str, when_ready: Callable[[str], None] | None = None, fetch: Callable[[], None] | None = None,
) -> ModelDownload:
    """``when_ready`` receives the folder, in place of the start of a first model.

    ``fetch`` takes only some of the files, in place of the whole model (MLX-296).
    """
    validate_hf_repo_id(repo_id)
    assert_available()
    folder_name = get_folder_name(repo_id)
    local_dir = str(get_model_path(folder_name))

    _reject_folder_used_by_other_repo(repo_id, local_dir)

    if is_model_complete(local_dir):
        record, _ = ModelDownload.objects.update_or_create(
            repo_id=repo_id,
            defaults={
                "local_path": local_dir,
                "status": "COMPLETED",
                "error_message": "",
            },
        )
        return record

    refuse_unknown_architecture(repo_id, main_mode(infer_hf_model_capabilities(folder_name)))

    record = ModelDownload.objects.filter(repo_id=repo_id).first()
    if record:
        if record.status == "DOWNLOADING" and is_downloading(repo_id):
            return record
        record.status = "DOWNLOADING"
        record.error_message = ""
        record.local_path = local_dir
        record.save(update_fields=["status", "error_message", "local_path"])
    else:
        record = ModelDownload.objects.create(
            repo_id=repo_id,
            local_path=local_dir,
            status="DOWNLOADING",
        )

    thread = threading.Thread(
        target=_download,
        args=(repo_id, record.id, when_ready, fetch),
        daemon=True,
    )
    thread.start()
    return record
