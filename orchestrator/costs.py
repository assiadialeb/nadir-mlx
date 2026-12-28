"""Prices of the models, and what the usage costs (MLX-207).

A price is never changed: a new one is added, and each line of usage keeps the number of its own. The amounts are
added up as whole numbers for each price, then multiplied: nothing is rounded before the total.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from django.db import transaction

from orchestrator.gateway_aliases import instance_gateway_aliases
from orchestrator.models import Currency, InferenceInstance, ModelPrice, UsageLine
from orchestrator.people import note

CURRENCIES = {
    "EUR": ("Euro", "€"), "USD": ("US dollar", "$"), "GBP": ("Pound sterling", "£"), "CHF": ("Swiss franc", "CHF "),
    "CAD": ("Canadian dollar", "CA$"), "AUD": ("Australian dollar", "A$"), "JPY": ("Yen", "¥"), "MAD": ("Moroccan dirham", "MAD "),
    "SEK": ("Swedish krona", "SEK "), "NOK": ("Norwegian krone", "NOK "), "DKK": ("Danish krone", "DKK "), "PLN": ("Zloty", "PLN "),
}
FREE = Decimal(0)
_MILLION, _HOUR = Decimal(1_000_000), Decimal(3_600_000)
_CENT = Decimal("0.01")
_HIGHEST = Decimal(1_000_000)


@dataclass(frozen=True)
class Unit:
    label: str
    per: str


UNITS = {
    "read": Unit("Read", "1 million tokens"), "cached": Unit("From the cache", "1 million tokens"),
    "written": Unit("Written", "1 million tokens"), "image": Unit("Image", "1 image"),
    "characters": Unit("Text to say", "1 million characters"), "hour": Unit("Recording", "1 hour"),
}
_TEXT = ("read", "cached", "written")
_UNITS_OF_MODES = {
    "EMBEDDING": ("read",), "RERANKER": ("read",), "IMAGE": ("image",), "TTS": ("characters",), "STT": ("hour",),
}
# The groups of the Prices page, in its order. The units of a group have the same "per".
KINDS = {
    _TEXT: "Chat", ("read",): "Embeddings and reranking", ("image",): "Images", ("characters",): "Voice", ("hour",): "Transcriptions",
}


def cost_of(price: ModelPrice | None, amounts: Mapping[str, int]) -> Decimal:
    """What these amounts cost. The tokens from the cache are among those read, with their own price."""
    if price is None:
        return FREE
    tokens = (
        (amounts["tokens_read"] - amounts["tokens_cached"]) * (price.read or FREE)
        + amounts["tokens_cached"] * (price.cached or FREE) + amounts["tokens_written"] * (price.written or FREE)
    )
    return (
        (tokens + amounts["characters"] * (price.characters or FREE)) / _MILLION
        + amounts["images"] * (price.image or FREE) + amounts["milliseconds"] * (price.hour or FREE) / _HOUR
    )


def cost_of_lines(lines: Sequence[UsageLine]) -> Decimal | None:
    """What a request cost, with all its lines. None without a price: zero would say that it is free."""
    prices = ModelPrice.objects.in_bulk([line.price for line in lines if line.price is not None])
    if not prices:
        return None
    return sum((cost_of(prices.get(line.price), vars(line)) for line in lines), FREE)


def prices_for_apps() -> dict[str, dict[str, str]]:
    """The price of one token for each name that has a price, in lower case, in the format of OpenRouter (MLX-272).

    That format has no currency: here it is given. An empty price is free, as in the costs.
    """
    numbers = prices_in_use()
    if not numbers:
        return {}
    prices, code = ModelPrice.objects.in_bulk(set(numbers.values())), currency()
    return {
        name: {
            "currency": code, "prompt": _for_one(prices[number].read), "completion": _for_one(prices[number].written),
            "input_cache_read": _for_one(prices[number].cached),
        }
        for name, number in numbers.items()
    }


def _for_one(price: Decimal | None) -> str:
    # In full, never as 3E-7. A text keeps every decimal.
    return f"{((price or FREE) / _MILLION).normalize():f}"


def currency() -> str:
    return Currency.objects.values_list("code", flat=True).first() or "EUR"


def as_money(amount: Decimal, code: str) -> str:
    """For a page. A very small cost is not shown as zero."""
    symbol = CURRENCIES[code][1]
    return f"under {symbol}0.01" if FREE < amount < _CENT else f"{symbol}{amount.quantize(_CENT):,}"


@transaction.atomic
def choose_currency(who: str, code: str) -> None:
    if code not in CURRENCIES:
        raise ValueError("Choose a currency of the list.")
    if code != currency():
        Currency.objects.update_or_create(pk=1, defaults={"code": code})
        note(who, f"The currency is now {code}. No amount was converted.")


def current_prices() -> dict[str, ModelPrice]:
    """The last price of each name, in lower case. A name without a price of its own is not there."""
    # The oldest first: the last one stays.
    last = {price.name: price for price in ModelPrice.objects.order_by("pk")}
    return {name: price for name, price in last.items() if any(value is not None for value in price.amounts().values())}


@dataclass(frozen=True)
class PricedName:
    name: str
    # The name whose price is used when this one has none.
    model: str
    units: tuple[str, ...]


def names_to_price() -> list[PricedName]:
    """Each model, followed by its other names."""
    names = []
    for instance in InferenceInstance.named().order_by("model_name"):
        aliases = instance_gateway_aliases(instance)
        units = _UNITS_OF_MODES.get(instance.launch_mode, _TEXT)
        names += [PricedName(name, aliases[0], units) for name in aliases]
    return names


def prices_in_use() -> dict[str, int]:
    """The number of the price of each name that an app can ask for."""
    own = current_prices()
    if not own:
        return {}
    found = {row.name.casefold(): own.get(row.name.casefold()) or own.get(row.model.casefold()) for row in names_to_price()}
    return {name: price.pk for name, price in found.items() if price is not None}


@transaction.atomic
def save_prices(who: str, written: Mapping[str, Mapping[str, str]]) -> int:
    """Keep the prices that changed, for each name. Returns how many.

    Raises:
        ValueError: with a message for the user.
    """
    before, changed = current_prices(), []
    for row in names_to_price():
        if row.name not in written:
            continue
        amounts = {unit: _read_price(written[row.name].get(unit, ""), row.name) for unit in row.units}
        price = ModelPrice(name=row.name.casefold(), **amounts)
        last = before.get(price.name)
        if price.amounts() != (last.amounts() if last else dict.fromkeys(UNITS)):
            changed.append(price)
            note(who, f"{row.name}: {_in_words(amounts)}.")
    ModelPrice.objects.bulk_create(changed)
    return len(changed)


def _read_price(text: str, name: str) -> Decimal | None:
    text = text.strip().replace(",", ".")
    if not text:
        return None
    try:
        price = Decimal(text)
        is_right = 0 <= price <= _HIGHEST and price == round(price, 4)
    except InvalidOperation:
        is_right = False
    if not is_right:
        raise ValueError(f"{name}: a price is a number from 0 to {_HIGHEST:,}, with 4 decimals at most.")
    return price


def _in_words(amounts: Mapping[str, Any]) -> str:
    given = [f"{UNITS[unit].label.lower()} {value.normalize():f} for {UNITS[unit].per}" for unit, value in amounts.items() if value is not None]
    return f"price {', '.join(given)}" if given else "no price of its own"
