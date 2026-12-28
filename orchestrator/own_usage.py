"""What a key used since a moment, for the model that this key asks (MLX-274).

Only the numbers of the caller: a model cannot ask for those of another key.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from django.db.models import Min, QuerySet, Sum
from django.utils import timezone

from orchestrator import costs, usage
from orchestrator.gateway.caller import Caller
from orchestrator.models import ModelPrice, UsageLine

_TOKENS = ("tokens_read", "tokens_cached", "tokens_written")
# Only told when there are some.
_OTHERS = {"images": "images", "characters": "characters_spoken", "milliseconds": "seconds_of_recording"}
# That of one token, at the lowest price.
_SMALLEST = Decimal("0.0000000001")


@dataclass(frozen=True)
class Asker:
    """Who asks the model, and since when. The model does not choose them."""

    caller: Caller
    # Empty when it is not known.
    asked_at: datetime | None = None


def usage_since(asker: Asker, since: datetime) -> dict[str, Any]:
    """The requests of this key that started after ``since``, with their cost, for each model when there are several.

    Those of the question in progress are apart. Each call of the tool adds one: in the totals, a model saw them
    change and asked again and again.
    """
    usage.write_now()
    lines = UsageLine.objects.filter(person=asker.caller.person_id, key=asker.caller.key_id, at__gte=since)
    before, after = lines, lines.none()
    if asker.asked_at is not None:
        before, after = lines.filter(at__lt=asker.asked_at), lines.filter(at__gte=asker.asked_at)
    rows, later = _sums(before), _sums(after)
    prices = ModelPrice.objects.in_bulk({row["price"] for row in (*rows, *later) if row["price"] is not None})
    told = _told(rows, prices)
    if rows:
        told["first_request_at"] = timezone.localtime(min(row["first"] for row in rows)).isoformat(timespec="seconds")
    of_models: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        of_models[row["model"]].append(row)
    if len(of_models) > 1:
        told["models"] = {name: _told(of_models[name], prices) for name in sorted(of_models)}
    if later:
        told["since_this_question"] = _told(later, prices)
    if prices:
        told["currency"] = costs.currency()
    without = sorted({row["model"] for row in (*rows, *later) if row["price"] not in prices})
    if without:
        told["without_a_price"] = without
    return told


def _sums(lines: QuerySet[UsageLine]) -> list[dict[str, Any]]:
    sums = {name: Sum(name) for name in usage.AMOUNTS}
    return list(lines.order_by().values("model", "price").annotate(first=Min("at"), **sums))


def _told(rows: Iterable[Mapping[str, Any]], prices: Mapping[int, ModelPrice]) -> dict[str, Any]:
    rows = list(rows)
    total = {name: sum(row[name] for row in rows) for name in usage.AMOUNTS}
    told = {name: total[name] for name in ("requests", *_TOKENS)}
    for name, shown in _OTHERS.items():
        if total[name]:
            told[shown] = round(total[name] / 1000) if name == "milliseconds" else total[name]
    priced = [row for row in rows if row["price"] in prices]
    if priced:
        cost = sum((costs.cost_of(prices[row["price"]], row) for row in priced), costs.FREE)
        # A text: a model can read 4.92E-7 as 4.92.
        told["cost"] = f"{cost.quantize(_SMALLEST).normalize():f}"
    return told
