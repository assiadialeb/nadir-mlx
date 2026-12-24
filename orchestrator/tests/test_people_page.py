"""The People page, its journal, and its rules (MLX-205)."""

from __future__ import annotations

import re

import pytest

from orchestrator import people
from orchestrator.models import InferenceInstance, PeopleChange, PeopleGroup, Person, PersonKey

pytestmark = [pytest.mark.ticket("MLX-205"), pytest.mark.django_db]


@pytest.fixture()
def page(client, django_user_model, monkeypatch):
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", "only-the-administrator")
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


@pytest.fixture()
def server() -> InferenceInstance:
    config = {"model_id": "Qwen", "specialized": [{"name": "legal", "system_prompt": "Law."}]}
    return InferenceInstance.objects.create(model_name="Q", port=11400, launch_mode="TEXT", status="RUNNING", server_config=config)


def send(page, path: str, **data) -> str:
    answer = page.post(f"/people/{path}", data, follow=True)
    assert answer.status_code == 200
    return answer.content.decode()


def journal() -> list[str]:
    return [change.what for change in reversed(PeopleChange.objects.all())]


@pytest.mark.ac("MLX-205:AC1")
@pytest.mark.ac("MLX-205:AC4")
@pytest.mark.ac("MLX-205:AC9")
def test_people_and_groups_are_created_and_changed(page, server) -> None:
    assert "Group added" in send(page, "groups/add/", name="Sales", models=["Qwen", "legal"])
    send(page, "groups/add/", name="Legal", models=["legal"])
    sales, legal = PeopleGroup.objects.get(name="Sales"), PeopleGroup.objects.get(name="Legal")
    send(page, "add/", name=" Ana   Silva ", kind="person", groups=[sales.pk, legal.pk], main_group=legal.pk)
    text = send(page, "add/", name="Open WebUI", kind="app", groups=[sales.pk])
    ana, app = Person.objects.get(name="Ana Silva"), Person.objects.get(name="Open WebUI")
    assert (ana.main_group, ana.is_app, app.main_group, app.is_app) == (legal, False, sales, True)
    assert "App · Sales · 0 keys" in text
    assert "2 models · Ana Silva, Open WebUI" in text

    send(page, f"{ana.pk}/change/", name="Ana S.", kind="app", groups=[sales.pk], main_group=legal.pk)
    ana.refresh_from_db()
    assert (ana.name, ana.is_app, ana.main_group) == ("Ana S.", True, sales)  # The main group is one of theirs.
    send(page, f"groups/{sales.pk}/change/", name="Sales", models=["legal"])
    assert [model.name for model in sales.models.all()] == ["legal"]
    assert journal() == [
        "Added the group Sales.", "Sales: models: + legal, + qwen.", "Added the group Legal.", "Legal: models: + legal.",
        "Added Ana Silva (person).", "Ana Silva: groups: + Legal, + Sales.", "Ana Silva: the main group is Legal.",
        "Added Open WebUI (app).", "Open WebUI: groups: + Sales.", "Open WebUI: the main group is Sales.",
        "Renamed Ana Silva to Ana S..", "Ana S. is now an app.", "Ana S.: groups: − Legal.", "Ana S.: the main group is Sales.",
        "Sales: models: − qwen.",
    ]
    assert set(PeopleChange.objects.values_list("who", flat=True)) == {"boss"}
    text = page.get("/people/").content.decode()
    assert "<td>boss</td><td>Sales: models: − qwen.</td>" in text


@pytest.mark.ac("MLX-205:AC2")
@pytest.mark.ac("MLX-205:AC8")
def test_a_key_is_shown_once(page) -> None:
    ana = people.add_person("boss", "Ana", is_app=False, groups=[], main_group=None)
    text = send(page, f"{ana.pk}/keys/add/", name="Laptop")
    key = re.search(r"nadir-p-[\w-]{40,}", text)[0]
    assert "Copy it now" in text
    kept = PersonKey.objects.get()
    assert kept.fingerprint == people.fingerprint(key)
    assert (kept.name, len(kept.fingerprint)) == ("Laptop", 64)
    after = page.get("/people/").content.decode()
    assert key not in after
    assert "nadir-p-" not in after
    assert key not in " ".join(journal())
    assert "already has a key" in send(page, f"{ana.pk}/keys/add/", name="laptop")
    assert "nadir-p-" in send(page, f"{ana.pk}/keys/add/", name="Phone")
    assert "Key removed" in send(page, f"keys/{kept.pk}/remove/")
    assert [row.name for row in PersonKey.objects.all()] == ["Phone"]


@pytest.mark.ac("MLX-205:AC3")
@pytest.mark.ac("MLX-205:AC9")
def test_a_person_is_suspended_then_removed(page) -> None:
    ana = people.add_person("boss", "Ana", is_app=False, groups=[], main_group=None)
    people.add_key("boss", ana, "Laptop")
    assert "Suspended</span>" in send(page, f"{ana.pk}/suspend/", is_active="false")
    send(page, f"{ana.pk}/suspend/", is_active="false")
    assert "Suspended</span>" not in send(page, f"{ana.pk}/suspend/", is_active="true")
    assert "Ana is removed" in send(page, f"{ana.pk}/remove/")
    assert not Person.objects.exists()
    assert not PersonKey.objects.exists()
    assert journal()[-3:] == ["Ana: suspended.", "Ana: access given back.", "Removed Ana, with the keys, the files and the jobs."]


@pytest.mark.ac("MLX-205:AC1")
def test_removing_a_group_leaves_its_people_with_another_main_group(page, server) -> None:
    sales, legal = (people.add_group("boss", name, ["legal"]) for name in ("Sales", "Legal"))
    ana = people.add_person("boss", "Ana", is_app=False, groups=[sales.pk, legal.pk], main_group=sales.pk)
    bob = people.add_person("boss", "Bob", is_app=False, groups=[sales.pk], main_group=None)
    send(page, f"groups/{sales.pk}/remove/")
    ana.refresh_from_db()
    bob.refresh_from_db()
    assert (ana.main_group, bob.main_group) == (legal, None)
    assert "no group: no model" in page.get("/people/").content.decode()


@pytest.mark.parametrize("path, data, reason", [
    ("add/", {"name": "ANA"}, "already a person or app named"),
    ("add/", {"name": "  "}, "Write a name"),
    ("add/", {"name": "a" * 101}, "too long"),
    ("groups/add/", {"name": "sales"}, "already a group named"),
    ("groups/add/", {"name": "New", "models": ["ghost"]}, "No model is named"),
])
def test_a_wrong_form_changes_nothing(page, path, data, reason) -> None:
    people.add_group("boss", "Sales", [])
    people.add_person("boss", "Ana", is_app=False, groups=[], main_group=None)
    before = journal()
    assert reason in send(page, path, **data)
    assert journal() == before
    assert (Person.objects.count(), PeopleGroup.objects.count()) == (1, 1)


@pytest.mark.ac("MLX-205:AC4")
def test_a_name_that_no_model_has_now_stays_given(page, server) -> None:
    group = people.add_group("boss", "Sales", ["legal", "Qwen"])
    server.delete()
    text = page.get("/people/").content.decode()
    assert "legal <span class=\"text-slate-500\">(no model has this name now)" in text
    send(page, f"groups/{group.pk}/change/", name="Sales", models=["legal"])
    assert [model.name for model in group.models.all()] == ["legal"]


@pytest.mark.ac("MLX-205:AC7")
def test_people_need_the_key_of_the_gateway(page, monkeypatch) -> None:
    monkeypatch.delenv("NADIR_GATEWAY_API_KEY")
    text = page.get("/people/").content.decode()
    assert "First, create the key for your apps" in text
    assert 'data-sheet="person-sheet"' not in text
    assert "in Settings first" in send(page, "add/", name="Ana")
    assert not Person.objects.exists()


@pytest.mark.ac("MLX-205:AC7")
def test_the_key_of_the_gateway_stays_while_there_are_people(page, monkeypatch) -> None:
    ana = people.add_person("boss", "Ana", is_app=False, groups=[], main_group=None)
    monkeypatch.delenv("NADIR_GATEWAY_API_KEY")
    removed = []
    monkeypatch.setattr("orchestrator.settings_views.secret_store.remove_secret", removed.append)
    assert "Remove the people first" in page.post("/settings/keys/gateway/remove/", follow=True).content.decode()
    people.remove_person("boss", ana)
    page.post("/settings/keys/gateway/remove/")
    assert removed == ["NADIR_GATEWAY_API_KEY"]


@pytest.mark.ac("MLX-205:AC7")
def test_somebody_alone_sees_no_new_page_in_the_sidebar(page) -> None:
    assert 'title="People"' not in page.get("/settings/").content.decode()
    assert 'href="/people/"' in page.get("/settings/").content.decode()
    people.add_person("boss", "Ana", is_app=False, groups=[], main_group=None)
    assert 'title="People"' in page.get("/settings/").content.decode()


def test_only_an_administrator_opens_the_page(client, django_user_model) -> None:
    assert client.get("/people/").status_code == 302
    client.force_login(django_user_model.objects.create_user("guest"))
    assert client.get("/people/").status_code == 403
    assert client.post("/people/add/", {"name": "Me"}).status_code == 403
    assert not Person.objects.exists()


@pytest.mark.ac("MLX-205:AC11")
def test_the_copy_to_postgresql_takes_the_people(server) -> None:
    """Each table comes after those that it names. The real copy was tried by hand, on PostgreSQL 17."""
    from orchestrator.management.commands import migrate_sqlite_to_postgres as copy

    tables = [name.removeprefix("orchestrator.") for name in copy._MIGRATION_MODELS]
    assert tables[-6:] == ["PeopleGroup", "GroupModel", "Person", "GroupMember", "PersonKey", "PeopleChange"]
    group = people.add_group("boss", "Sales", ["legal"])
    people.add_key("boss", people.add_person("boss", "Ana", is_app=False, groups=[group.pk], main_group=None), "Laptop")
    copy.Command()._clear_target_tables()
    rows = [model.objects.count() for model in (PeopleGroup, Person, PersonKey, PeopleChange, InferenceInstance)]
    assert rows == [0, 0, 0, 0, 0]
