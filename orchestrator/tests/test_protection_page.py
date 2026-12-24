"""The Protection page (MLX-186)."""

from __future__ import annotations

import pytest

from orchestrator.models import InferenceInstance
from orchestrator.protection import PersonalRule, protection_rules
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
