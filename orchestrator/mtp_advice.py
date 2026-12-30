"""Advise fast generation (MTP) from the way a server is really used (MLX-193).

It helps one request at a time and slows many at once: how many depends on the family. The limits below were measured, so a family that was
not measured gets no advice. Nothing changes by itself: the Models page shows the advice and a button.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from django.conf import settings
from django.utils import timezone

from mlx_orchestrator.user_settings import write_settings_file
from orchestrator.instance_changes import change_options
from orchestrator.model_registry import resolve_registry_family
from orchestrator.models import GatewayRequestMetric, InferenceInstance
from orchestrator.perf_profiles import resolve_perf_profiles_for_model

PERIOD = timedelta(days=7)
FEWEST_REQUESTS = 50
# Below this, requests almost never meet: turning it on is safe.
_ALONE = 1.2
# From how many requests at the same time the fast generation was measured slower than the usual one.
# The accelerator of Qwen4 rests by itself when it is slower: see engine_guesses.
_SLOWER_FROM = {"mistral5_vlm": 2.0, "qwen4_vlm": math.inf}
_MTP_KEYS = ("draft_kind", "draft_model", "draft_block_size")

TURN_ON = "on"
TURN_OFF = "off"


@dataclass(frozen=True)
class RealUse:
    """What a server received, and since when: Nadir keeps a limited number of measures."""

    requests: int
    at_once: float
    most: int
    since: datetime

    @property
    def is_shorter(self) -> bool:
        return timezone.now() - self.since < PERIOD - timedelta(days=1)


@dataclass(frozen=True)
class Advice:
    turn: str
    use: RealUse


def _together(times: Iterable[tuple[datetime, float]]) -> tuple[float, int]:
    """How many requests ran at the same time while the server worked: on average, and at most."""
    # An end comes before a start at the same moment: one after the other is not together.
    events = sorted(
        event
        for start, length in times
        for event in ((start.timestamp(), 1), (start.timestamp() + length / 1000, -1))
    )
    running = most = 0
    before = busy = work = 0.0
    for moment, change in events:
        if running:
            busy += moment - before
            work += running * (moment - before)
        running += change
        most = max(most, running)
        before = moment
    return (work / busy if busy else 0.0), most


def real_use(instance: InferenceInstance) -> RealUse | None:
    """The use of the last 7 days, or None when it is too small to say anything."""
    times = list(
        GatewayRequestMetric.objects.filter(
            instance=instance, started_at__gte=timezone.now() - PERIOD, total_ms__gt=0, completion_tokens__gt=0,
        ).values_list("started_at", "total_ms")
    )
    if len(times) < FEWEST_REQUESTS:
        return None
    at_once, most = _together(times)
    return RealUse(requests=len(times), at_once=round(at_once, 1), most=most, since=min(start for start, _ in times))


def _fast_settings(instance: InferenceInstance) -> dict[str, Any] | None:
    """What the profile of this model writes to turn the fast generation on."""
    for profile in resolve_perf_profiles_for_model(instance.model_name, instance.launch_mode):
        advanced = profile["server_config"].get("advanced") or {}
        if advanced.get("draft_kind") == "mtp":
            return advanced
    return None


def advice_for(instance: InferenceInstance) -> Advice | None:
    limit = _SLOWER_FROM.get(resolve_registry_family(instance.model_name) or "")
    if limit is None or instance.pk in _hidden():
        return None
    is_on = ((instance.server_config or {}).get("advanced") or {}).get("draft_kind") == "mtp"
    if not is_on and _fast_settings(instance) is None:
        return None
    use = real_use(instance)
    if use is None:
        return None
    if is_on and use.at_once >= limit:
        return Advice(TURN_OFF, use)
    if not is_on and use.at_once < _ALONE:
        return Advice(TURN_ON, use)
    return None


def follow(instance: InferenceInstance, turn: str) -> None:
    """Turn the fast generation on or off. A model that runs restarts.

    Raises:
        ValueError: the advice changed since the page was shown, or the options are refused.
        InstanceSlotBusy: another start or stop is in progress.
    """
    advice = advice_for(instance)
    if advice is None or advice.turn != turn:
        raise ValueError("This advice is no longer up to date. Reload the page.")
    config = dict(instance.server_config or {})
    advanced = {key: value for key, value in (config.get("advanced") or {}).items() if key not in _MTP_KEYS}
    if turn == TURN_ON:
        advanced |= _fast_settings(instance) or {}
    change_options(
        instance, port=None, launch_mode=None, server_config={**config, "advanced": advanced},
        restart=instance.status in ("RUNNING", "LOADING"),
    )


def _file() -> Path:
    return Path(settings.NADIR_HOME) / "data" / "hidden-advice.json"


def _hidden() -> set[int]:
    """The servers whose user does not want this advice."""
    try:
        items = json.loads(_file().read_text(encoding="utf-8"))["mtp"]
    except (OSError, ValueError, KeyError, TypeError):
        return set()
    return {item for item in items if isinstance(item, int)} if isinstance(items, list) else set()


def hide(instance: InferenceInstance) -> None:
    write_settings_file({"mtp": sorted(_hidden() | {instance.pk})}, _file())
