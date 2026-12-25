"""The examples of rules, ready to use (MLX-243)."""

from __future__ import annotations

import pytest

from orchestrator.protection import OwnRule, protection_rules
from orchestrator.protection_examples import EXAMPLES

pytestmark = [pytest.mark.ticket("MLX-243"), pytest.mark.django_db]

ORDINARY = (
    "Bonjour, peux-tu résumer ce texte de 1200 mots ? The meeting is at 14:30 in room 12, for 3.5 hours. "
    "Version 2.10.4 costs 1,250.00 EUR. Call the function get_order(id=42) and follow the instructions of the README. "
    "This is not confidential, and the project is on time."
)


@pytest.fixture()
def page(client, django_user_model, settings, tmp_path):
    settings.NADIR_HOME = settings.MODELS_DIR = str(tmp_path)
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


@pytest.mark.ac("AC3")
@pytest.mark.parametrize("key", EXAMPLES)
def test_ac3_an_example_finds_its_sample_and_leaves_ordinary_text(key):
    example = EXAMPLES[key]
    assert [example.text[found.start:found.end] for found in example.rule.find(example.text)] == [example.found]
    assert not list(example.rule.find(ORDINARY))


@pytest.mark.ac("AC1")
def test_ac1_the_page_shows_every_example(page):
    text = page.get("/protection/").content.decode()
    for key, example in EXAMPLES.items():
        assert f'href="?example={key}#own"' in text
        assert example.about in text
        assert f">{example.found}</strong>" in text
    assert "data-open" not in text


@pytest.mark.ac("AC2")
@pytest.mark.parametrize("key", EXAMPLES)
def test_ac2_an_example_fills_in_the_form_and_can_be_added_as_it_is(page, key):
    answer = page.get("/protection/", {"example": key})
    assert "data-open" in answer.content.decode()
    assert not any(isinstance(rule, OwnRule) for rule in protection_rules().values())
    form = {name: answer.context["new"][name] for name in ("title", "question", "answer", "words", "formats", "message")}
    assert page.post("/protection/own/", form).status_code == 302
    assert [rule for rule in protection_rules().values() if isinstance(rule, OwnRule)] == [EXAMPLES[key].rule]


def test_an_unknown_example_opens_nothing(page):
    assert "data-open" not in page.get("/protection/", {"example": "none"}).content.decode()


@pytest.mark.ac("AC4")
def test_ac4_the_form_says_how_to_write_a_format(page):
    assert "CUST-1234 becomes CUST-####" in page.get("/protection/").content.decode()
