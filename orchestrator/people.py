"""People, their groups and their keys: who can use which model (MLX-205).

Every change is written in the journal. It applies to the next request: the gateway reads the database each time.
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Iterable, Mapping
from typing import Any

from django.db import transaction

from orchestrator.gateway_aliases import instance_gateway_aliases
from orchestrator.models import GroupModel, InferenceInstance, PeopleChange, PeopleGroup, Person, PersonKey

LONGEST_NAME = 100
# Tells the gateway that a key can be the one of a person: any other key is refused without a search.
KEY_START = "nadir-p-"


def fingerprint(key: str) -> str:
    """A key is long and random: nobody can go back from its SHA-256 to the key."""
    return hashlib.sha256(key.encode()).hexdigest()


def people_exist() -> bool:
    return Person.objects.exists()


def model_names() -> list[str]:
    """Every name that an app can ask for, specialized names included."""
    names = {alias.casefold(): alias for row in InferenceInstance.objects.all() for alias in instance_gateway_aliases(row)}
    return [names[key] for key in sorted(names)]


@transaction.atomic
def add_group(who: str, name: str, models: Iterable[str], limits: Mapping[str, Any] | None = None) -> PeopleGroup:
    """``limits``: the fields of the budget. Without it, they do not change.

    Raises:
        ValueError: with a message for the user, as every function of this file.
    """
    group = PeopleGroup.objects.create(name=_free_name(PeopleGroup, name, "group"))
    note(who, f"Added the group {group.name}.")
    _give_models(who, group, models)
    _limit(who, group, limits)
    return group


@transaction.atomic
def change_group(
    who: str, group: PeopleGroup, name: str, models: Iterable[str], limits: Mapping[str, Any] | None = None,
) -> None:
    _rename(who, group, name, "group")
    _give_models(who, group, models)
    _limit(who, group, limits)


@transaction.atomic
def remove_group(who: str, group: PeopleGroup) -> None:
    people = list(group.people.all())
    group.delete()
    note(who, f"Removed the group {group.name}.")
    for person in people:
        person.refresh_from_db()
        _choose_main_group(who, person, person.main_group_id)


@transaction.atomic
def add_person(
    who: str, name: str, *, is_app: bool, groups: Iterable[int], main_group: int | None, limits: Mapping[str, Any] | None = None,
) -> Person:
    person = Person.objects.create(name=_free_name(Person, name, "person or app"), is_app=is_app)
    note(who, f"Added {person.name} ({_kind(person)}).")
    _join_groups(who, person, groups, main_group)
    _limit(who, person, limits)
    return person


@transaction.atomic
def change_person(
    who: str, person: Person, name: str, *, is_app: bool, groups: Iterable[int], main_group: int | None,
    limits: Mapping[str, Any] | None = None,
) -> None:
    _rename(who, person, name, "person or app")
    if person.is_app != is_app:
        person.is_app = is_app
        person.save(update_fields=["is_app"])
        note(who, f"{person.name} is now {'an app' if is_app else 'a person'}.")
    _join_groups(who, person, groups, main_group)
    _limit(who, person, limits)


@transaction.atomic
def suspend_person(who: str, person: Person, *, is_active: bool) -> None:
    if person.is_active == is_active:
        return
    person.is_active = is_active
    person.save(update_fields=["is_active"])
    note(who, f"{person.name}: {'access given back' if is_active else 'suspended'}.")


def remove_person(who: str, person: Person) -> None:
    """The keys, the files and the overnight jobs of the person go too."""
    from orchestrator.batch_services import delete_work_of

    with transaction.atomic():
        delete_work_of(person)
        person.delete()
        note(who, f"Removed {person.name}, with the keys, the files and the jobs.")


@transaction.atomic
def add_key(who: str, person: Person, name: str) -> str:
    """The new key. It is the only time that it can be read."""
    name = _checked_name(name)
    if person.keys.filter(name__iexact=name).exists():
        raise ValueError(f"{person.name} already has a key named “{name}”.")
    key = KEY_START + secrets.token_urlsafe(32)
    PersonKey.objects.create(person=person, name=name, fingerprint=fingerprint(key))
    note(who, f"{person.name}: added the key “{name}”.")
    return key


@transaction.atomic
def remove_key(who: str, key: PersonKey) -> None:
    key.delete()
    note(who, f"{key.person.name}: removed the key “{key.name}”.")


def note(who: str, what: str) -> None:
    PeopleChange.objects.create(who=who[:150], what=what)


def _kind(person: Person) -> str:
    return "app" if person.is_app else "person"


def _checked_name(name: str) -> str:
    name = " ".join(name.split())
    if not name:
        raise ValueError("Write a name.")
    if len(name) > LONGEST_NAME:
        raise ValueError(f"This name is too long: {LONGEST_NAME} characters at most.")
    return name


def _free_name(model: type[Person] | type[PeopleGroup], name: str, what: str, *, but: int | None = None) -> str:
    name = _checked_name(name)
    if model.objects.filter(name__iexact=name).exclude(pk=but).exists():
        raise ValueError(f"There is already a {what} named “{name}”.")
    return name


def _rename(who: str, row: Person | PeopleGroup, name: str, what: str) -> None:
    name, before = _free_name(type(row), name, what, but=row.pk), row.name
    if name != before:
        row.name = name
        row.save(update_fields=["name"])
        note(who, f"Renamed {before} to {name}.")


def _limit(who: str, row: Person | PeopleGroup, limits: Mapping[str, Any] | None) -> None:
    changed = {name: value for name, value in (limits or {}).items() if getattr(row, name) != value}
    if not changed:
        return
    for name, value in changed.items():
        setattr(row, name, value)
    row.save(update_fields=list(changed))
    note(who, f"{row.name}: {limits_in_words(row) or 'no limit'}.")


def limits_in_words(row: Person | PeopleGroup) -> str:
    """The budget and the requests at once. Empty: no limit."""
    words = []
    if row.budget is not None:
        amount = f"{row.budget.normalize():,f}{' tokens' if row.budget_in_tokens else ''}"
        words.append(f"budget of {amount} a month, {'then refused' if row.budget_refuses else 'then a warning'}")
    if getattr(row, "requests_at_once", None) is not None:
        words.append(f"{row.requests_at_once} at once")
    return ", ".join(words)


def _give_models(who: str, group: PeopleGroup, models: Iterable[str]) -> None:
    before = set(group.models.values_list("name", flat=True))
    after = {name.strip().casefold() for name in models if name.strip()}
    if unknown := after - before - {name.casefold() for name in model_names()}:
        raise ValueError(f"No model is named “{min(unknown)}”.")
    group.models.filter(name__in=before - after).delete()
    GroupModel.objects.bulk_create(GroupModel(group=group, name=name) for name in sorted(after - before))
    _note_difference(who, f"{group.name}: models", before, after)


def _join_groups(who: str, person: Person, groups: Iterable[int], main_group: int | None) -> None:
    before = set(person.groups.all())
    after = set(PeopleGroup.objects.filter(pk__in=set(groups)))
    person.groups.set(after)
    _note_difference(who, f"{person.name}: groups", {group.name for group in before}, {group.name for group in after})
    _choose_main_group(who, person, main_group)


def _choose_main_group(who: str, person: Person, wanted: int | None) -> None:
    """The one wanted, when the person is in it. Otherwise the first of their groups."""
    groups = {group.pk: group for group in person.groups.all()}
    main = groups.get(wanted) or next(iter(groups.values()), None)
    if person.main_group_id != (main.pk if main else None):
        person.main_group = main
        person.save(update_fields=["main_group"])
        note(who, f"{person.name}: the main group is {main.name if main else 'empty'}.")


def _note_difference(who: str, what: str, before: set[str], after: set[str]) -> None:
    changes = [f"{sign} {name}" for sign, names in (("+", after - before), ("−", before - after)) for name in sorted(names)]
    if changes:
        note(who, f"{what}: {', '.join(changes)}.")
