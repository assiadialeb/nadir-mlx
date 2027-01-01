"""Monthly budgets of the people and the groups (MLX-207).

The gateway asks for each request. It reads the register once a second at most: requests sent at the same moment
can pass a budget a little.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from django.db.models import Q, Sum
from django.utils import timezone

from orchestrator import costs
from orchestrator.models import ModelPrice, PeopleGroup, Person, UsageLine, WithBudget
from orchestrator.usage import AMOUNTS, start_of_month

logger = logging.getLogger(__name__)

READ_EVERY_SECONDS = 1.0
WARN_AT = 80
_HIGHEST = Decimal(10**13)
_MOST_AT_ONCE = 1000


def next_month(now: datetime) -> datetime:
    """When the budgets start again."""
    return start_of_month(now, -1)


@dataclass(frozen=True)
class Budget:
    """A budget, and what is used of it this month."""

    owner: WithBudget
    used: Decimal
    code: str

    @property
    def percent(self) -> int:
        """Rounded down: 100 is shown only when it is reached."""
        return int(self.used * 100 / self.owner.budget)

    @property
    def is_reached(self) -> bool:
        return self.used >= self.owner.budget

    @property
    def is_near(self) -> bool:
        return self.percent >= WARN_AT

    @property
    def shown_use(self) -> str:
        return self._shown(self.used)

    @property
    def shown_limit(self) -> str:
        return self._shown(self.owner.budget)

    def _shown(self, amount: Decimal) -> str:
        return f"{int(amount):,} tokens" if self.owner.budget_in_tokens else costs.as_money(amount, self.code)


def budgets_of_the_month(now: datetime) -> list[Budget]:
    """Every budget: the people, then the groups."""
    people, groups = (list(model.objects.exclude(budget=None)) for model in (Person, PeopleGroup))
    if not people and not groups:
        return []
    used, code = _used_since(start_of_month(now), people, groups), costs.currency()
    return [Budget(owner, used[_key(owner)][owner.budget_in_tokens], code) for owner in (*people, *groups)]


def _key(owner: WithBudget) -> tuple[type[WithBudget], int]:
    return type(owner), owner.pk


def _used_since(start: datetime, people: list[Person], groups: list[PeopleGroup]) -> dict[Any, list[Decimal]]:
    """For each owner: the money, then the tokens."""
    prices = ModelPrice.objects.in_bulk()
    used: dict[Any, list[Decimal]] = defaultdict(lambda: [costs.FREE, costs.FREE])
    lines = UsageLine.objects.filter(Q(person__in=[row.pk for row in people]) | Q(group__in=[row.pk for row in groups]), at__gte=start)
    # No budget for the administrator: these lines have a person.
    sums: Any = lines.order_by().values("person", "group", "price").annotate(**{f"all_{name}": Sum(name) for name in AMOUNTS})
    for row in sums:
        amounts = {name: row[f"all_{name}"] for name in AMOUNTS}
        money, tokens = costs.cost_of(prices.get(row["price"]), amounts), amounts["tokens_read"] + amounts["tokens_written"]
        for owner in ((Person, row["person"]), (PeopleGroup, row["group"])):
            used[owner][0] += money
            used[owner][1] += tokens
    return used


# What the gateway knows, for one second.


@dataclass(frozen=True)
class Accounts:
    # The number of the price of each name, in lower case.
    prices: Mapping[str, int] = field(default_factory=dict)
    # Why the requests of a person, or of a main group, are refused.
    refused_people: Mapping[int, str] = field(default_factory=dict)
    refused_groups: Mapping[int, str] = field(default_factory=dict)

    def refusal(self, person: int, group: int | None) -> str:
        return self.refused_people.get(person) or self.refused_groups.get(group or 0, "")


@dataclass
class _Desk:
    accounts: Accounts = field(default_factory=Accounts)
    read_at: float = float("-inf")
    lock: threading.Lock = field(default_factory=threading.Lock)


_desk = _Desk()


def accounts() -> Accounts:
    """The last reading. It never waits for the database."""
    return _desk.accounts


def read_accounts() -> Accounts:
    """The same, read again when it is older than a second."""
    with _desk.lock:
        if time.monotonic() - _desk.read_at >= READ_EVERY_SECONDS:
            try:
                _desk.accounts = _read(timezone.now())
            except Exception:
                # The administrator needs no budget to work: the last reading stays.
                logger.exception("Budgets: the prices and the budgets could not be read")
            _desk.read_at = time.monotonic()
        return _desk.accounts


def _read(now: datetime) -> Accounts:
    refused = [budget.owner for budget in budgets_of_the_month(now) if budget.is_reached and budget.owner.budget_refuses]
    again = f"It starts again on {timezone.localtime(next_month(now)):%-d %B %Y}."
    return Accounts(
        costs.prices_in_use(),
        {owner.pk: f"Your budget for this month is used up. {again}" for owner in refused if isinstance(owner, Person)},
        {owner.pk: f"The budget of your group for this month is used up. {again}" for owner in refused if isinstance(owner, PeopleGroup)},
    )


# The form of the People page.


def read_budget(form: Mapping[str, str]) -> dict[str, Any]:
    """The fields of a budget.

    Raises:
        ValueError: with a message for the user, as the function below.
    """
    in_tokens = form.get("budget_unit") == "tokens"
    budget = _number(form.get("budget", ""), "The budget", _HIGHEST, decimals=0 if in_tokens else 2)
    return {"budget": budget, "budget_in_tokens": in_tokens, "budget_refuses": form.get("at_limit") == "refuse"}


def read_requests_at_once(form: Mapping[str, str]) -> int | None:
    number = _number(form.get("requests_at_once", ""), "The number of requests at the same time", Decimal(_MOST_AT_ONCE), decimals=0)
    return None if number is None else int(number)


def _number(text: str, what: str, highest: Decimal, *, decimals: int) -> Decimal | None:
    text = text.strip().replace(",", ".")
    if not text:
        return None
    try:
        number = Decimal(text)
        is_right = 0 < number <= highest and number == round(number, decimals)
    except InvalidOperation:
        is_right = False
    if not is_right:
        kind = f"a number with {decimals} decimals at most" if decimals else "a whole number"
        raise ValueError(f"{what} must be {kind}, above 0 and up to {highest:,}. Leave it empty for no limit.")
    return number
