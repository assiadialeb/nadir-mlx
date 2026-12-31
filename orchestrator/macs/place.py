"""Install a model on a helper from the main Mac (MLX-242).

The helper downloads it from Hugging Face with its own key, then adds it to its list, off. It announces its memory, its
free disk and its downloads, so that the main Mac can say whether a model fits, and what happens.
"""

from __future__ import annotations

import logging
from functools import partial
from ipaddress import IPv4Interface
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, field_validator

from mlx_orchestrator.version import nadir_version
from orchestrator.downloader import start_model_download
from orchestrator.gateway_aliases import validate_instance_gateway_aliases
from orchestrator.gpu_memory import gpu_room_bytes
from orchestrator.macs import links, orders, rdma
from orchestrator.macs.files import Kept, kept_parts
from orchestrator.mac_model_fit import MacHardwareProfile, bandwidth_class_from_chip, load_mac_hardware_profile, memory_speed
from orchestrator.model_registry import apply_registry_server_defaults
from orchestrator.model_rows import written_so_far
from orchestrator.model_utils import get_folder_name, get_model_capabilities, reconcile_stale_downloads, validate_hf_repo_id
from orchestrator.models import InferenceInstance, MacLink, ModelDownload
from orchestrator.models_folder import free_bytes
from orchestrator.server_config_schema import build_default_server_config, validate_and_normalize_server_config
from orchestrator.server_manager import LaunchMode, is_port_free
from orchestrator.ui_selectors import main_mode

logger = logging.getLogger(__name__)

_MOST = 50
_PORTS = range(11400, 11501)
_GB = 1000**3


class Download(BaseModel):
    repo_id: str = Field(max_length=255)
    status: Literal["DOWNLOADING", "FAILED"]
    done: str = Field(default="", max_length=60)
    error: str = Field(default="", max_length=1000)

    _has_good_name = field_validator("repo_id")(validate_hf_repo_id)


# With its network, as ``10.0.0.1/30``.
_CableAddress = Annotated[str, AfterValidator(lambda address: str(IPv4Interface(address)))]


class Place(BaseModel):
    chip: str = Field(default="", max_length=100)
    memory: int | None = None
    gpu_memory: int | None = None
    free_disk: int | None = None
    # For a model that several Macs share: the memory that is free now, and the bytes read from it in one second.
    room: int | None = None
    speed: int | None = None
    # Its addresses that are on a slow network, and why.
    slow: dict[str, links.Slow] = {}
    downloads: list[Download] = Field(default=[], max_length=_MOST)
    # Its ports for the direct cable, when it allows it, or why it has none (MLX-297).
    rdma: dict[str, _CableAddress] = {}
    no_rdma: str = Field(default="", max_length=100)
    # The files that it has for its parts of shared models (MLX-296).
    kept: dict[str, Kept] = {}
    version: str = ""


class Wish(BaseModel):
    repo_id: str = Field(max_length=255)
    # Those of the same model on another Mac (MLX-249).
    mode: LaunchMode | None = None
    config: dict[str, Any] = {}


# --- On a helper ---


def my_place() -> dict[str, Any]:
    reconcile_stale_downloads()  # Nobody opens the pages of a helper.
    profile, free, room = load_mac_hardware_profile(), free_bytes(), gpu_room_bytes()
    is_direct = links.may_be_direct()
    downloads = ModelDownload.objects.filter(status__in=("DOWNLOADING", "FAILED")).order_by("-pk")[:_MOST]
    return Place(
        chip=profile.chip_label[:100], memory=profile.total_ram_bytes, gpu_memory=profile.gpu_limit_bytes,
        # In whole GB: the main Mac writes only what changes.
        free_disk=None if free is None else free // _GB * _GB,
        room=None if room is None else room // _GB * _GB, speed=memory_speed(profile.chip_label),
        slow=links.my_slow_addresses(), kept=kept_parts(), version=nadir_version(),
        rdma=rdma.ready() if is_direct else {}, no_rdma=rdma.missing() if is_direct else "it does not allow it yet",
        downloads=[
            Download(
                repo_id=download.repo_id, status=download.status, error=download.error_message[:1000],
                done=written_so_far(download) if download.status == "DOWNLOADING" else "",
            ) for download in downloads
        ],
    ).model_dump()


def install(wish: Wish) -> None:
    """
    Raises:
        ValueError, RuntimeError: refused, with the reason for the user.
    """
    logger.info("The main Mac asks: install %s", validate_hf_repo_id(wish.repo_id))
    given = orders.allowed(wish.config, {})
    add = partial(add_to_list, mode=wish.mode, given=given)
    if start_model_download(wish.repo_id, when_ready=add).status == "COMPLETED":
        add(get_folder_name(wish.repo_id))


def add_to_list(folder: str, mode: LaunchMode | None, given: dict[str, Any]) -> InferenceInstance:
    """In the list of this Mac, off: the main Mac sees it, and its options start it."""
    if known := InferenceInstance.objects.filter(model_name=folder).first():
        return known
    if mode:
        config = validate_and_normalize_server_config(mode, given, folder)
    else:
        mode = main_mode(get_model_capabilities(folder))
        config = apply_registry_server_defaults(mode, folder, build_default_server_config(mode))
    validate_instance_gateway_aliases(config, folder)
    taken = set(InferenceInstance.objects.values_list("port", flat=True))
    port = next((port for port in _PORTS if port not in taken and is_port_free(port)), None)
    if port is None:
        raise ValueError("This Mac has no place for one more model.")
    return InferenceInstance.objects.create(
        model_name=folder, port=port, launch_mode=mode, status="STOPPED", server_config=config,
        desired_state=InferenceInstance.DESIRED_STATE_STOPPED,
    )


# --- On the main Mac ---


def macs_to_install_on(user: Any) -> list[MacLink]:
    if not user.is_staff:
        return []
    return list(MacLink.objects.filter(role=MacLink.HELPER, is_here=True, may_manage=True))


def chosen_mac(user: Any, number: str) -> MacLink | None:
    """None: this Mac.

    Raises:
        ValueError: never this Mac in place of another one.
    """
    if not number:
        return None
    for link in macs_to_install_on(user):
        if str(link.pk) == number:
            return link
    raise ValueError("This Mac does not answer, or does not let you manage its models.")


def profile_of(link: MacLink) -> MacHardwareProfile:
    place = Place.model_validate(link.place)
    return MacHardwareProfile(
        total_ram_bytes=place.memory, chip_label=place.chip or link.name, bandwidth_class=bandwidth_class_from_chip(place.chip),
        is_apple_silicon=True, gpu_limit_bytes=place.gpu_memory,
    )


def tell_downloads(found: list[dict[str, Any]], link: MacLink) -> None:
    """What this Mac has of these models of Hugging Face, in place of what the main one has."""
    downloads = {download.repo_id: download for download in Place.model_validate(link.place).downloads}
    installed = set(InferenceInstance.anywhere.filter(mac=link).values_list("model_name", flat=True))
    for model in found:
        download = downloads.get(model["repo_id"])
        status = "COMPLETED" if model["name"] in installed else download.status if download else "NOT_STARTED"
        model.update(download_status=status, error_message=download.error if download else "")


def downloads_elsewhere() -> list[dict[str, Any]]:
    """In progress on the helpers that answer."""
    return [
        {"key": f"{link.pk}-{download.repo_id}", "mac": link, "repo_id": download.repo_id, "done": download.done}
        for link in MacLink.objects.filter(role=MacLink.HELPER, is_here=True)
        for download in Place.model_validate(link.place).downloads if download.status == "DOWNLOADING"
    ]
