"""Who used the models and what it costs, for the monitoring tools that the user chose (MLX-234).

The numbers are those of the lines of the Usage page. The key of a person, and its fingerprint, never leave.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from orchestrator import costs
from orchestrator.models import UsageLine
from orchestrator.monitoring import NAMES
from orchestrator.otlp import Value
from orchestrator.usage import AMOUNTS
from orchestrator.usage_report import Names

GROUP = "nadir.group"
PERSON = "nadir.person"
PERSON_NUMBER = "nadir.person.id"
COST = "nadir.cost"
CURRENCY = "nadir.currency"
IS_ESTIMATE = "nadir.usage.is_estimate"
SECONDS = "nadir.usage.seconds"
# The amounts of a line, by the name that leaves. The length of a recording leaves in seconds.
_SENT = {f"nadir.usage.{name}": name for name in AMOUNTS if name != "milliseconds"}


def usage_attributes(lines: Sequence[UsageLine]) -> dict[str, Value]:
    """A request makes one line, and one more when Nadir wrote a summary for it: they have the same owner."""
    names, owner = Names(), lines[0]
    amounts = {sent: sum(getattr(line, name) for line in lines) for sent, name in _SENT.items()}
    known: dict[str, Value] = {
        GROUP: names.group(owner.group), PERSON: names.person(owner.person),
        **{sent: amount for sent, amount in amounts.items() if amount},
        IS_ESTIMATE: any(line.is_estimate for line in lines),
    }
    if owner.person is not None:
        known[PERSON_NUMBER] = owner.person
    if milliseconds := sum(line.milliseconds for line in lines):
        known[SECONDS] = milliseconds / 1000
    return {**known, **_cost(lines)}


def _cost(lines: Sequence[UsageLine]) -> dict[str, Value]:
    """Nothing without a price: zero would say that it is free."""
    total = costs.cost_of_lines(lines)
    return {} if total is None else {COST: float(total), CURRENCY: costs.currency()}


def allowed(usage: Mapping[str, Value], who: str) -> Mapping[str, Value]:
    """What this choice lets leave."""
    if not who:
        return {}
    if who == NAMES or PERSON_NUMBER not in usage:
        return usage
    return {**usage, PERSON: f"Person {usage[PERSON_NUMBER]}"}
