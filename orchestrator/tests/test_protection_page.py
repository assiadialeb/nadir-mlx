"""The Protection page (MLX-186)."""

from __future__ import annotations

import pytest

from orchestrator.instance_locks import InstanceSlotBusy
from orchestrator.models import InferenceInstance
from orchestrator.protection import RULES, PersonalRule, add_rule, protection_rules
from orchestrator.server_config_schema import validate_and_normalize_server_config

pytestmark = [pytest.mark.ticket("MLX-186"), pytest.mark.django_db]


@pytest.fixture(autouse=True)
def home(settings, tmp_path):
    settings.NADIR_HOME = settings.MODELS_DIR = str(tmp_path)
    return tmp_path


@pytest.fixture()
def page(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


@pytest.fixture()
def server() -> InferenceInstance:
    config = {"model_id": "qwen", "specialized": [{"name": "code", "reasoning": "on"}]}
    return InferenceInstance.objects.create(
        model_name="Qwen", port=11400, launch_mode="TEXT", status="RUNNING",
        server_config=validate_and_normalize_server_config("TEXT", config, "Qwen"))


def switch(page, server, rule: str, *, special: str = "", is_on: bool = True):
    data = {"rule": rule, "special": special, **({"is_on": "true"} if is_on else {})}
    answer = page.post(f"/protection/models/{server.pk}/", data, follow=True)
    server.refresh_from_db()
    return answer.content.decode()


@pytest.mark.ac("MLX-186:AC3")
def test_a_switch_for_each_rule_of_each_name(page, server) -> None:
    text = page.get("/protection/").content.decode()
    assert text.count('role="switch"') == 8
    assert "checked" not in text.split('id="try"')[0]  # AC1: all are off at first.
    assert 'aria-label="Personal data for qwen" checked' in switch(page, server, "personal")
    assert 'aria-label="Secrets for code" checked' in switch(page, server, "secrets", special="code")
    assert server.server_config["protection"] == ["personal"]
    assert server.server_config["specialized"][0]["protection"] == ["secrets"]
    switch(page, server, "personal", is_on=False)
    switch(page, server, "secrets", special="code", is_on=False)
    assert not server.server_config.get("protection")
    assert "protection" not in server.server_config["specialized"][0]
    assert server.status == "RUNNING"


@pytest.mark.ac("MLX-186:AC3")
def test_an_unknown_rule_or_name_changes_nothing(page, server) -> None:
    before = server.server_config
    assert "Unknown protection rule" in switch(page, server, "none")
    assert "no longer there" in switch(page, server, "size", special="gone")
    assert server.server_config == before


@pytest.mark.ac("MLX-186:AC1")
def test_the_settings_of_the_rules_are_saved(page) -> None:
    form = {"question": "warn", "answer": "mask", "kinds": ["IBAN", "EMAIL"], "exceptions": "@shop.fr\r\n\r\na@b.fr"}
    assert "Personal data: saved" in page.post("/protection/rules/personal/", form, follow=True).content.decode()
    page.post("/protection/rules/words/", {"question": "block", "answer": "off", "words": "Aurora\nBlue <b>", "message": "No."})
    page.post("/protection/rules/secrets/", {"question": "mask", "answer": "off", "formats": "ACME-####"})
    page.post("/protection/rules/size/", {"question": "warn", "limit": "900"})
    rules = protection_rules()
    assert rules["personal"] == PersonalRule("warn", "mask", ("EMAIL", "IBAN"), ("@shop.fr", "a@b.fr"))
    assert (rules["words"].words, rules["words"].message) == (("Aurora", "Blue <b>"), "No.")
    assert (rules["secrets"].formats, rules["size"].limit) == (("ACME-####",), 900)
    text = page.get("/protection/").content.decode()
    assert "Blue &lt;b&gt;" in text
    assert 'value="900"' in text


@pytest.mark.ac("MLX-186:AC1")
def test_wrong_settings_are_explained(page, home) -> None:
    text = page.post("/protection/rules/size/", {"limit": "0"}, follow=True).content.decode()
    assert "Size of the request: nothing was saved. The limit must be" in text
    assert not (home / "data" / "protection.json").exists()
    assert page.post("/protection/rules/other/").status_code == 404


@pytest.mark.ac("MLX-186:AC4")
def test_the_try_field_shows_what_each_rule_finds(page, home) -> None:
    text = "Hi <b>\nanne@mail.fr, password: a1b2c3d4"
    answer = page.post("/protection/try/", {"text": text})
    shown = answer.content.decode()
    assert "2 found" in shown
    assert 'title="Personal data">anne@mail.fr</mark>' in shown
    assert 'title="Secrets">a1b2c3d4</mark>' in shown
    assert "Hi &lt;b&gt;" in shown
    assert not (home / "data" / "protection.json").exists()
    assert "Nothing found" in page.post("/protection/try/", {"text": "Hello"}).content.decode()
    assert page.post("/protection/try/", {"text": "a" * 20_001}).status_code == 400


@pytest.mark.ac("MLX-186:AC4")
def test_a_value_found_by_two_rules_is_shown_once(page) -> None:
    shown = page.post("/protection/try/", {"text": "password: a1b2c3@mail.fr"}).content.decode()
    assert "1 found" in shown
    assert shown.count("</mark>") == 1


@pytest.mark.ac("MLX-186:AC9")
def test_a_problem_is_shown(page, home, monkeypatch) -> None:
    def broken(*_args):
        raise RuntimeError("secret text")

    with monkeypatch.context() as patch:
        patch.setattr(PersonalRule, "find", broken)
        answer = page.post("/protection/try/", {"text": "Hello"})
        assert (answer.status_code, "secret text" in answer.content.decode()) == (400, False)
    (home / "data").mkdir()
    (home / "data" / "protection.json").write_text("{")
    assert "refuse every request" in page.get("/protection/").content.decode()
    assert "nothing was saved" in page.post("/protection/rules/size/", {"limit": "5"}, follow=True).content.decode()


@pytest.mark.ac("MLX-186:AC1")
def test_only_an_administrator_changes_the_rules(client, django_user_model, server) -> None:
    client.force_login(django_user_model.objects.create_user("guest"))
    assert client.get("/protection/").status_code == 403
    assert client.post(f"/protection/models/{server.pk}/", {"rule": "size"}).status_code == 403
    assert client.post("/protection/rules/size/", {"limit": "5"}).status_code == 403


# The rules that the user writes (MLX-209)

own_rules = pytest.mark.ticket("MLX-209")
FORM = {
    "title": "Customer number", "question": "mask", "answer": "off", "words": "Aurora\r\n\r\nBlue <b>", "formats": "CUST-####",
    "message": "",
}


def own_names() -> list[str]:
    return [name for name in protection_rules() if name not in RULES]


@own_rules
@pytest.mark.ac("MLX-209:AC1")
@pytest.mark.ac("MLX-209:AC3")
def test_the_user_adds_a_rule_that_is_off_everywhere(page, server) -> None:
    empty = page.get("/protection/").content.decode()
    sheet = empty.split('id="rule-sheet"')[1]
    assert '<option value="mask" selected>' in sheet.split('name="question"')[1].split("</select>")[0]
    assert '<option value="off" selected>' in sheet.split('name="answer"')[1].split("</select>")[0]
    text = page.post("/protection/own/", FORM, follow=True).content.decode()
    [name] = own_names()
    assert protection_rules()[name].words == ("Aurora", "Blue <b>")
    assert "Customer number: saved" in text
    assert "hidden as [CUSTOMER_NUMBER_1]" in text
    assert "Blue &lt;b&gt;" in text
    assert text.count('role="switch"') == 10
    assert "checked" not in text.split('id="try"')[0]


@own_rules
@pytest.mark.ac("MLX-209:AC3")
def test_an_own_rule_has_a_switch_for_each_name(page, server) -> None:
    name = add_rule({"title": "Customer number", "words": ["Aurora"]})
    assert 'aria-label="Customer number for code" checked' in switch(page, server, name, special="code")
    assert server.server_config["specialized"][0]["protection"] == [name]
    assert "protection" not in server.server_config
    assert 'aria-label="Customer number for qwen" checked' in switch(page, server, name)
    assert server.server_config["protection"] == [name]
    switch(page, server, name, is_on=False)
    assert not server.server_config.get("protection")
    assert "no longer there" in switch(page, server, "own-ffffff")
    assert server.status == "RUNNING"


@own_rules
@pytest.mark.ac("MLX-209:AC2")
@pytest.mark.parametrize("name", ["", "existing"])
def test_a_refused_form_is_explained_and_kept(page, name: str) -> None:
    address = f"/protection/rules/{add_rule({'title': 'Client', 'words': ['Red']})}/" if name else "/protection/own/"
    before = protection_rules()
    answer = page.post(address, {**FORM, "formats": "##"})
    text = answer.content.decode()
    assert answer.status_code == 400
    assert "write at least 2 fixed characters, or 3 #." in text
    assert "Blue &lt;b&gt;" in text
    assert ("data-open" in text) == (not name)
    assert protection_rules() == before


@own_rules
@pytest.mark.ac("MLX-209:AC6")
def test_a_rename_keeps_the_switches(page, server) -> None:
    name = add_rule({"title": "Customer number", "words": ["Aurora"]})
    switch(page, server, name)
    text = page.post(f"/protection/rules/{name}/", {**FORM, "title": "Client"}, follow=True).content.decode()
    assert 'aria-label="Client for qwen" checked' in text
    assert "Customer number for" not in text


@own_rules
@pytest.mark.ac("MLX-209:AC6")
def test_a_deletion_says_who_uses_the_rule_and_removes_it(page, server) -> None:
    name, other = add_rule({"title": "Customer number", "words": ["Aurora"]}), add_rule({"title": "Other", "words": ["Red"]})
    for rule, special in ((name, ""), (name, "code"), (other, "code"), ("size", "")):
        switch(page, server, rule, special=special)
    assert "It is used by: qwen, code." in page.get("/protection/").content.decode()
    text = page.post(f"/protection/own/{name}/delete/", follow=True).content.decode()
    assert "Customer number: deleted. It was used by: qwen, code." in text
    server.refresh_from_db()
    assert server.server_config["protection"] == ["size"]
    assert server.server_config["specialized"][0]["protection"] == [other]
    assert own_names() == [other]
    switch(page, server, other, special="code", is_on=False)
    assert "Other: deleted. No model used it." in page.post(f"/protection/own/{other}/delete/", follow=True).content.decode()
    assert page.post("/protection/own/size/delete/").status_code == 404


@own_rules
@pytest.mark.ac("MLX-209:AC6")
def test_a_deletion_that_cannot_finish_keeps_the_rule(page, server, monkeypatch) -> None:
    second = InferenceInstance.objects.create(
        model_name="Zeta", port=11401, launch_mode="TEXT", status="RUNNING",
        server_config=validate_and_normalize_server_config("TEXT", {"model_id": "zeta"}, "Zeta"))
    name = add_rule({"title": "Customer number", "words": ["Aurora"]})
    switch(page, server, name)
    switch(page, second, name)
    from orchestrator import instance_changes

    change = instance_changes._change_while_running

    def busy(instance, *args):
        if instance.pk == second.pk:
            raise InstanceSlotBusy(11401)
        change(instance, *args)

    monkeypatch.setattr(instance_changes, "_change_while_running", busy)
    text = page.post(f"/protection/own/{name}/delete/", follow=True).content.decode()
    assert f"Customer number: not deleted. {InstanceSlotBusy(11401)} It is already off for: qwen." in text
    assert own_names() == [name]


@own_rules
@pytest.mark.ac("MLX-209:AC6")
def test_a_rule_lost_with_its_file_can_be_turned_off(page, server, home) -> None:
    name = add_rule({"title": "Customer number", "words": ["Aurora"]})
    switch(page, server, name)
    (home / "data" / "protection.json").unlink()
    assert 'aria-label="Deleted rule for qwen" checked' in page.get("/protection/").content.decode()
    assert "Deleted rule" not in switch(page, server, name, is_on=False)
    assert not server.server_config.get("protection")
    answer = page.post(f"/protection/rules/{name}/", FORM)
    assert (answer.status_code, "no longer there" in answer.content.decode()) == (400, True)


@own_rules
@pytest.mark.ac("MLX-209:AC5")
def test_the_try_field_names_every_rule_that_found_a_value(page) -> None:
    add_rule({"title": "Customer number", "formats": ["CUST-####"]})
    add_rule({"title": "Contacts", "words": ["anne@mail.fr"]})
    shown = page.post("/protection/try/", {"text": "CUST-1234 anne@mail.fr"}).content.decode()
    assert "2 found" in shown
    assert 'title="Customer number">CUST-1234</mark>' in shown
    assert 'title="Personal data, Contacts">anne@mail.fr</mark>' in shown


@own_rules
@pytest.mark.ac("MLX-209:AC8")
def test_after_twenty_rules_the_page_cannot_add_one(page) -> None:
    for number in range(20):
        add_rule({"title": f"Rule {number}", "words": ["a"]})
    assert 'id="rule-sheet"' not in page.get("/protection/").content.decode()
    assert "20 rules at most" in page.post("/protection/own/", FORM).content.decode()


@own_rules
@pytest.mark.ac("MLX-209:AC1")
def test_only_an_administrator_adds_and_deletes_rules(client, django_user_model) -> None:
    name = add_rule({"title": "Customer number", "words": ["Aurora"]})
    client.force_login(django_user_model.objects.create_user("guest"))
    assert client.post("/protection/own/", FORM).status_code == 403
    assert client.post(f"/protection/own/{name}/delete/").status_code == 403
    assert client.get(f"/protection/own/{name}/delete/").status_code in (403, 405)
    assert own_names() == [name]
