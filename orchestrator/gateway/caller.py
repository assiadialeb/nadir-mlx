"""Who sends the request, and the models that they can use (MLX-205).

``auth.identify_caller`` finds the caller of each request. The services ask ``current_caller``: they do not
have to receive it, so a new route has the same rules as the others.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from contextvars import ContextVar
from dataclasses import dataclass

from django.db import close_old_connections, connection
from starlette.types import ASGIApp, Receive, Scope, Send

from orchestrator.budgets import read_accounts
from orchestrator.gateway.router import GatewayRouteError
from orchestrator.models import GroupMember, GroupModel, Person, PersonKey
from orchestrator.people import KEY_START, fingerprint


@dataclass(frozen=True)
class Caller:
    """A person, or the administrator, who has no ``person_id``."""

    person_id: int | None = None
    key_id: int | None = None
    # In lower case: the names of the models are found whatever their case.
    models: frozenset[str] = frozenset()
    is_administrator: bool = False
    # The main group: what the person uses is counted for it.
    group_id: int | None = None
    # Why a request to a model is refused now: a budget is used up.
    refusal: str = ""
    # Empty: no limit.
    requests_at_once: int | None = None
    # An overnight job has a pace of its own.
    is_job: bool = False
    # Benchmarks are not counted.
    is_counted: bool = True

    def may_use(self, model: str) -> bool:
        return self.is_administrator or model.strip().casefold() in self.models


ADMINISTRATOR = Caller(is_administrator=True)
UNCOUNTED = Caller(is_administrator=True, is_counted=False)
NOBODY = Caller()

# Outside of a request, Nadir works for the administrator.
_caller: ContextVar[Caller] = ContextVar("nadir_gateway_caller", default=ADMINISTRATOR)


def current_caller() -> Caller:
    return _caller.get()


def set_caller(caller: Caller) -> None:
    _caller.set(caller)


class NobodyFirstMiddleware:
    """A request is from nobody until its key is checked: a route that forgets to check can use no model."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            set_caller(NOBODY)
        await self.app(scope, receive, send)


def unknown_model(alias: str) -> GatewayRouteError:
    """The answer for a model that does not exist, and for a model that the caller may not use."""
    return GatewayRouteError(
        status_code=404,
        code="model_not_found",
        message=f"No inference instance is registered for alias '{alias}'.",
    )


def check_may_use(model: str) -> None:
    if not current_caller().may_use(model):
        raise unknown_model(model.strip())


def callers_with_keys(keys: Iterable[str]) -> dict[str, Caller]:
    """The person of each key. An unknown or removed key is not in the answer, nor the key of a suspended person.

    All the keys are read together: with many requests at once, it is much faster than one after the other.
    """
    prints = {fingerprint(key): key for key in keys if key.startswith(KEY_START)}
    if not prints:
        return {}
    _drop_dead_connection()
    found = list(
        PersonKey.objects.filter(fingerprint__in=prints, person__is_active=True)
        .order_by().values_list("fingerprint", "person_id", "pk", "person__main_group_id", "person__requests_at_once")
    )
    models, accounts = _models_of({person_id for _mark, person_id, *_rest in found}), read_accounts()
    return {
        prints[mark]: Caller(
            person_id, key_id, models[person_id], group_id=group_id,
            refusal=accounts.refusal(person_id, group_id), requests_at_once=at_once,
        )
        for mark, person_id, key_id, group_id, at_once in found
    }


def _models_of(people: set[int]) -> dict[int, frozenset[str]]:
    """The names that the groups of each person give."""
    members = list(GroupMember.objects.filter(person__in=people).order_by().values_list("person_id", "group_id"))
    given: dict[int, set[str]] = defaultdict(set)
    groups = {group_id for _person_id, group_id in members}
    for group_id, name in GroupModel.objects.filter(group__in=groups).order_by().values_list("group_id", "name"):
        given[group_id].add(name)
    names: dict[int, set[str]] = {person_id: set() for person_id in people}
    for person_id, group_id in members:
        names[person_id] |= given[group_id]
    return {person_id: frozenset(mine) for person_id, mine in names.items()}


def caller_for_person(person_id: str) -> Caller | None:
    """The person of an overnight job, who left no key."""
    _drop_dead_connection()
    person = Person.objects.filter(pk=person_id, is_active=True).first() if person_id.isdecimal() else None
    if person is None:
        return None
    return Caller(
        person.pk, models=_models_of({person.pk})[person.pk], group_id=person.main_group_id, is_job=True,
        refusal=read_accounts().refusal(person.pk, person.main_group_id),
    )


def _drop_dead_connection() -> None:
    """After a restart of PostgreSQL, a thread of the gateway would keep a connection that no longer works."""
    if connection.vendor != "sqlite":
        close_old_connections()
