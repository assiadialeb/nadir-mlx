"""What the protection rules find in a text, and their settings (MLX-186)."""

from __future__ import annotations

import random
import re
import time

import pytest

from orchestrator import protection
from orchestrator.gateway.text_guard import ANSWER, QUESTION, AnswerGuard, Blocked, QuestionGuard, Side, Values
from orchestrator.protection import (
    BLOCK, MASK, OFF, WARN, PersonalRule, ProtectionError, SecretsRule, WordsRule, checked_names, checked_rule,
    protection_rules, save_rule,
)

pytestmark = pytest.mark.ticket("MLX-186")

# Made for the tests: they only have the right control digits.
IBAN = "FR76 3000 6000 0112 3456 7890 189"
CARD = "4111 1111 1111 1111"
SOCIAL_SECURITY = "2 85 05 78 006 084 41"
# In two parts: a scanner of secrets would stop the project.
KEY = "sk-" + "test1234567890abcdefghij"
PRIVATE_KEY = "-----BEGIN PRIVATE " + "KEY-----\nMIIEabc+/=\nxyz\n-----END PRIVATE KEY-----"


@pytest.fixture(autouse=True)
def home(settings, tmp_path):
    settings.NADIR_HOME = str(tmp_path)
    return tmp_path


def found(rule, text: str) -> list[tuple[str, str]]:
    return [(item.label, text[item.start:item.end]) for item in sorted(rule.find(text), key=lambda item: item.start)]


# AC5: what is found, and what is not


@pytest.mark.ac("MLX-186:AC5")
@pytest.mark.parametrize(("label", "value"), [
    ("EMAIL", "paul.martin+test@mail.exemple.fr"),
    ("PHONE", "06 12 34 56 78"), ("PHONE", "0612345678"), ("PHONE", "06.12.34.56.78"), ("PHONE", "+33 6 12 34 56 78"),
    ("PHONE", "06\u00a012\u00a034\u00a056\u00a078"), ("PHONE", "+44 20 7946 0958"), ("PHONE", "(555) 123-4567"),
    ("IBAN", IBAN), ("IBAN", IBAN.replace(" ", "")), ("IBAN", IBAN.replace(" ", "").lower()),
    ("IBAN", "GB29 NWBK 6016 1331 9268 19"), ("IBAN", "DE89 3704 0044 0532 0130 00"),
    ("CARD", CARD), ("CARD", CARD.replace(" ", "")), ("CARD", CARD.replace(" ", "-")), ("CARD", "3782 822463 10005"),
    ("SOCIAL_SECURITY", SOCIAL_SECURITY), ("SOCIAL_SECURITY", SOCIAL_SECURITY.replace(" ", "")),
])
def test_personal_data_is_found_in_a_sentence(label: str, value: str) -> None:
    for text in (f"Voici {value}, merci.", f"{value} 12/27 123", f"«{value}»", f"a\n{value}\nb", f"({value})"):
        # A phone number can take the digits that follow it, never lose its own.
        assert any(value in seen for _label, seen in found(PersonalRule(kinds=(label,)), text)), text


@pytest.mark.ac("MLX-186:AC5")
@pytest.mark.parametrize("text", [
    "FR76 3000 6000 0112 3456 7890 188", "4111 1111 1111 1112", "2 85 05 78 006 084 42", "FR76 3000 6000",
    "XX76 3000 6000 0112 3456 7890 189", "The 24 December 2026 at 10:45", "version 1.2.3-4", "1234567890123", "3.14159265358979",
    "git clone git@github.com:owner/project.git", "@decorator", "2026-12-24T10:45:00", "192.168.1.111", "0.0612345678",
])
def test_other_numbers_are_left_alone(text: str) -> None:
    assert found(PersonalRule(), text) == []


@pytest.mark.ac("MLX-186:AC5")
def test_a_card_after_other_digits_is_found() -> None:
    assert found(PersonalRule(kinds=("CARD",)), f"1234 {CARD} 123") == [("CARD", CARD)]


@pytest.mark.ac("MLX-186:AC5")
def test_a_social_security_number_of_corsica_has_its_own_key() -> None:
    key = 97 - int("2850519006084") % 97
    number = f"285052A006084{key:02}"
    assert found(PersonalRule(kinds=("SOCIAL_SECURITY",)), number) == [("SOCIAL_SECURITY", number)]


@pytest.mark.ac("MLX-186:AC1")
def test_exceptions_and_kinds_of_personal_data() -> None:
    text = f"help@shop.fr, paul@shop.fr, paul@mail.fr, {CARD}"
    rule = PersonalRule(exceptions=("HELP@shop.fr", "4111-1111-1111-1111"))
    assert [value for _label, value in found(rule, text)] == ["paul@shop.fr", "paul@mail.fr"]
    assert [value for _label, value in found(PersonalRule(exceptions=("@shop.fr",)), text)] == ["paul@mail.fr", CARD]
    assert found(PersonalRule(kinds=("PHONE",)), text) == []


@pytest.mark.ac("MLX-186:AC1")
@pytest.mark.parametrize(("text", "value"), [
    (f"Use {KEY}.", KEY), ("ghp_" + "a1" * 18, "ghp_" + "a1" * 18), (f"key:\n{PRIVATE_KEY}\nend", PRIVATE_KEY),
    ("password: hunter2x", "hunter2x"), ('{"api_' + 'key": "abc123def"}', "abc123def"), ("DB_PASSWORD=S3cret-Value", "S3cret-Value"),
    ("mot de passe : Soleil2024!", "Soleil2024!"), ("the password is 12345678", "12345678"),
    ("postgres://nadir:pa55@db.local/x", "pa55"), ("-----BEGIN PRIVATE " + "KEY-----\nMIIE", "-----BEGIN PRIVATE " + "KEY-----\nMIIE"),
])
def test_secrets_are_found(text: str, value: str) -> None:
    assert ("SECRET", value) in found(SecretsRule(), text)


@pytest.mark.ac("MLX-186:AC1")
@pytest.mark.parametrize("text", [
    "password = request.form", "password: str", "token = 128000", "max_tokens: 128000", "import sk-learn-with-a-long-name-here",
    "the password is wrong", "password = os.environ[KEY1]", "[SECRET_1]", "password: [SECRET_1]", "https://nadir.local:8000/a@b",
])
def test_words_of_a_program_are_not_secrets(text: str) -> None:
    assert found(SecretsRule(), text) == []


@pytest.mark.ac("MLX-186:AC1")
def test_the_user_adds_formats() -> None:
    rule = checked_rule("secrets", {"formats": ["ACME-####-*"]})
    assert found(rule, "badge ACME-1234-red and ACME-12-x") == [("SECRET", "ACME-" + "1234-red")]
    for wrong in ("*", "a*b*", "####", "with space", "(x+)+$", "a" * 101):
        with pytest.raises(ValueError):
            checked_rule("secrets", {"formats": [wrong]})


@pytest.mark.ac("MLX-186:AC1")
def test_forbidden_words_are_whole_words() -> None:
    rule = WordsRule(words=("Aurora", "projet été", "c++"))
    assert [value for _label, value in found(rule, "AURORA, auroral, le PROJET ÉTÉ, du C++.")] == ["AURORA", "PROJET ÉTÉ", "C++"]
    assert found(WordsRule(), "anything") == []


@pytest.mark.ac("MLX-186:AC6")
@pytest.mark.parametrize("text", [
    "a" * 200_000, "a@" * 100_000, "a." * 100_000, "1 " * 100_000, "AB12 " * 40_000, "+1 (" * 50_000, "4111 " * 40_000,
    "password " * 20_000, "password: " * 20_000, "://a:" * 40_000, "eyJ" * 60_000, "eyJ-" * 50_000, "sk-" * 60_000, "ACME-" * 40_000, "-----BEGIN " * 18_000,
], ids=lambda text: text[:12])
def test_a_long_text_does_not_block_the_gateway(text: str) -> None:
    rules = (PersonalRule(), checked_rule("secrets", {"formats": ["ACME-*#"]}), WordsRule(words=("acme acme",)))
    # The work of this thread only: other tests run at the same time (MLX-233).
    started = time.thread_time()
    for rule in rules:
        list(rule.find(text))
    assert time.thread_time() - started < 2


# AC6: a text in pieces gives the same result as the whole text

PIECES = [
    "Bonjour ", "le ", "été ", "«", "»", "\n", ", ", ". ", "请联系", '{"a": "', '"}', "`", "(", ")", "12 ", "2026 ", "A ", "PARIS ", "x=1 ",
    "paul@mail.fr", IBAN, "GB29 NWBK 6016 1331 9268 19", CARD, SOCIAL_SECURITY, "06 12 34 56 78", "+33 6 12 34 56 78", KEY,
    "password: hunter2x", "mot de passe : Soleil2024", "mot de passe : Été-à-2024", '"api_key" : "abc123def"', PRIVATE_KEY, "projet été", "projet ", "Aurora",
    "[EMAIL_1]", "[EMAIL_9]", "[", "ACME-1234", "http://u:pa55@h/ ", "-----BEGIN CERTIFICATE-----\nabc\n-----END CERTIFICATE-----",
]


def guard(rules: dict, *, in_json: bool = False) -> AnswerGuard:
    values = Values()
    values.hide("real@value.org", "EMAIL")
    return AnswerGuard(Side(ANSWER, rules, set()), values, in_json=in_json)


@pytest.mark.ac("MLX-186:AC6")
@pytest.mark.parametrize("rules", [
    {},
    {"personal": PersonalRule(answer=MASK), "secrets": SecretsRule(answer=MASK, formats=("ACME-####",)),
     "words": WordsRule(answer=MASK, words=("projet été", "Aurora"))},
], ids=["values put back only", "all rules"])
def test_a_text_cut_anywhere_gives_the_same_answer(rules: dict) -> None:
    chance = random.Random(186)
    for _ in range(3000):
        text = "".join(chance.choice(PIECES) + chance.choice(("", " ", "")) for _ in range(chance.randint(1, 9)))
        whole = guard(rules).feed(text, last=True)
        pieces, shown, place = guard(rules), "", 0
        while place < len(text):
            size = chance.choice((1, 1, 2, 3, 5, 17))
            shown += pieces.feed(text[place:place + size])
            place += size
        assert shown + pieces.feed("", last=True) == whole, repr(text)


@pytest.mark.ac("MLX-186:AC6")
def test_the_text_waits_only_for_a_possible_value() -> None:
    free = guard({})
    assert free.feed("Hello wor") == "Hello wor"
    assert [free.feed(piece) for piece in (" [EMA", "IL_1", "] x")] == [" ", "", "real@value.org x"]
    checked = guard({"personal": PersonalRule(answer=MASK)})
    assert [checked.feed(piece) for piece in ("Hello wor", "ld and 06 12", " 34 56 78 ", "ok ")] == [
        "Hello ", "world and ", "", "[PHONE] ok ",
    ]
    # No space in Chinese: the text still comes as it is written.
    assert checked.feed("请联系我们") == "请联系我们"


# AC2: warn, mask or block


def side(name: str, **rules) -> Side:
    return Side(name, rules, set())


@pytest.mark.ac("MLX-186:AC2")
def test_warn_changes_nothing_mask_hides_block_refuses() -> None:
    text = "Write to paul@mail.fr"
    for action, expected in ((OFF, text), (WARN, text), (MASK, "Write to [EMAIL_1]")):
        rules = side(QUESTION, personal=PersonalRule(question=action))
        assert QuestionGuard(rules, Values()).checked(text) == expected
        assert rules.used == (set() if action == OFF else {f"personal:{action}:question"})
    with pytest.raises(Blocked) as refused:
        QuestionGuard(side(QUESTION, personal=PersonalRule(question=BLOCK)), Values()).checked(text)
    assert "an email address" in str(refused.value)
    assert "paul" not in str(refused.value)


@pytest.mark.ac("MLX-186:AC2")
def test_the_same_value_keeps_the_same_mark() -> None:
    values = Values()
    checked = QuestionGuard(side(QUESTION, personal=PersonalRule()), values).checked("a@b.fr c@d.fr a@b.fr")
    assert checked == "[EMAIL_1] [EMAIL_2] [EMAIL_1]"
    assert values.put_back(checked) == "a@b.fr c@d.fr a@b.fr"


@pytest.mark.ac("MLX-186:AC2")
def test_two_values_that_overlap_are_hidden_together() -> None:
    rules = side(QUESTION, personal=PersonalRule(), secrets=SecretsRule())
    assert QuestionGuard(rules, Values()).checked("password: a1@mail.fr!x") == "password: [SECRET_1]"


@pytest.mark.ac("MLX-186:AC2")
def test_every_text_of_a_message_is_read_and_nothing_else() -> None:
    messages = [
        {"role": "user", "name": "a@b.fr", "content": [
            {"type": "text", "text": "a@b.fr"}, {"type": "image_url", "image_url": {"url": "data:a@b.fr"}},
        ]},
        {"role": "assistant", "content": None, "reasoning_content": "a@b.fr", "tool_calls": [
            {"id": "a@b.fr", "type": "function", "function": {"name": "send", "arguments": '{"name": "a@b.fr", "card": 4111111111111111}'}},
            {"id": "2", "type": "function", "function": {"name": "send", "arguments": {"name": "a@b.fr"}}},
        ]},
        {"role": "tool", "tool_call_id": "1", "content": '{"text": "line\\na@b.fr", "ok": true, "n": 1.5}'},
        {"role": "tool", "tool_call_id": "2", "content": "[not json a@b.fr"},
    ]
    user, assistant, tool, other = QuestionGuard(side(QUESTION, personal=PersonalRule()), Values()).checked(messages)
    assert user["name"] == "a@b.fr"
    assert user["content"] == [{"type": "text", "text": "[EMAIL_1]"}, messages[0]["content"][1]]
    assert assistant["reasoning_content"] == "[EMAIL_1]"
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"name": "[EMAIL_1]", "card": "[CARD_1]"}'
    assert assistant["tool_calls"][1]["function"]["arguments"] == {"name": "[EMAIL_1]"}
    assert tool["content"] == '{"text": "line\\n[EMAIL_1]", "ok": true, "n": 1.5}'
    assert other["content"] == "[not json [EMAIL_1]"


@pytest.mark.ac("MLX-186:AC6")
def test_a_value_put_back_in_json_keeps_it_readable() -> None:
    values = Values()
    values.hide('a\n"b"', "SECRET")
    assert AnswerGuard(side(ANSWER), values, in_json=True).feed('{"k":"[SECRET_1]"}', last=True) == '{"k":"a\\n\\"b\\""}'


# AC9: a rule that fails


@pytest.mark.ac("MLX-186:AC9")
def test_a_rule_that_fails_stops_the_text_without_showing_it(monkeypatch) -> None:
    def broken(*_args):
        raise RuntimeError("paul@mail.fr")

    monkeypatch.setattr(PersonalRule, "find", broken)
    with pytest.raises(ProtectionError) as failed:
        QuestionGuard(side(QUESTION, personal=PersonalRule()), Values()).checked("paul@mail.fr")
    assert str(failed.value) == "The rule 'personal' failed (RuntimeError)."
    assert failed.value.__suppress_context__


# AC1: the settings


@pytest.mark.ac("MLX-186:AC1")
def test_the_settings_are_kept_and_work_without_any(home) -> None:
    assert protection_rules()["personal"] == PersonalRule()
    save_rule("words", {"words": ["  Aurora ", "aurora borealis", "Aurora", ""], "message": " No. "})
    save_rule("size", {"limit": "500", "question": WARN})
    rules = protection_rules()
    assert rules["words"] == WordsRule(words=("Aurora", "aurora borealis"), message="No.")
    assert (rules["size"].limit, rules["size"].question) == (500, WARN)
    assert (home / "data" / "protection.json").stat().st_mode & 0o077 == 0
    assert protection_rules() is rules  # Not read again for each request.


@pytest.mark.ac("MLX-186:AC9")
@pytest.mark.parametrize("text", ["{", "[]", '{"personal": {"question": "maybe"}}', '{"personal": {"new": 1}}', '{"words": 3}'])
def test_a_damaged_file_is_not_no_rule(home, text: str) -> None:
    (home / "data").mkdir()
    (home / "data" / "protection.json").write_text(text)
    with pytest.raises(ProtectionError):
        protection_rules()
    with pytest.raises(ProtectionError):
        save_rule("size", {"limit": 5})
    assert (home / "data" / "protection.json").read_text() == text


@pytest.mark.ac("MLX-186:AC1")
@pytest.mark.parametrize(("name", "given"), [
    ("personal", {"kinds": ["NAME"]}), ("personal", {"question": "delete"}), ("personal", {"exceptions": "a@b.fr"}),
    ("words", {"words": ["x" * 101]}), ("words", {"words": [str(number) for number in range(201)]}), ("words", {"message": "x" * 301}),
    ("size", {"limit": 0}), ("size", {"limit": True}), ("size", {"limit": "many"}), ("size", {"question": MASK}), ("size", {"answer": OFF}),
])
def test_wrong_settings_are_refused(name: str, given: dict) -> None:
    with pytest.raises(ValueError):
        checked_rule(name, given)


@pytest.mark.ac("MLX-186:AC3")
def test_the_rules_of_a_name() -> None:
    assert checked_names(["size", "personal", "size"]) == ["personal", "size"]
    for wrong in ("personal", ["unknown"], [1]):
        with pytest.raises(ValueError):
            checked_names(wrong)


def test_the_labels_can_be_put_back() -> None:
    values = Values()
    for label in (*protection.finders.PERSONAL_KINDS, "SECRET", "WORD"):
        assert values.put_back(values.hide(f"value {label}", label)) == f"value {label}"
        assert re.fullmatch(r"\[[A-Z_]+_1\]", values.marks[f"value {label}"])


# A refusal says all that must be removed, and where it is (MLX-211)

ALL_BLOCKED = {"personal": PersonalRule(question=BLOCK)}
IBAN = "FR14 2004 1010 0505 0001 3M02 606"


def message(role: str, content: str) -> dict:
    return {"role": role, "content": content}


@pytest.mark.ticket("MLX-211")
@pytest.mark.ac("MLX-211:AC4")
@pytest.mark.ac("MLX-211:AC5")
@pytest.mark.parametrize(("messages", "reason"), [
    ([message("user", "paul@mail.fr")], "the question holds an email address."),
    ([message("user", f"paul@mail.fr {IBAN} anne@mail.fr")], "the question holds an email address and an IBAN."),
    (
        [message("user", f"paul@mail.fr {IBAN} 06 12 34 56 78")],
        "the question holds an email address, a phone number and an IBAN.",
    ),
    (
        [message("user", "paul@mail.fr"), message("assistant", "Hi"), message("user", IBAN)],
        "an earlier message holds an email address; the question holds an IBAN. "
        "To go on, remove that message or start a new conversation.",
    ),
    ([message("system", "Help: paul@mail.fr"), message("user", "Hi")], "the instructions hold an email address."),
    (
        [message("user", "Read it"), message("assistant", ""), message("tool", "paul@mail.fr")],
        "the result of a tool holds an email address.",
    ),
])
def test_a_refusal_names_each_kind_and_its_place(messages, reason: str) -> None:
    with pytest.raises(Blocked) as refused:
        QuestionGuard(side(QUESTION, **ALL_BLOCKED), Values()).messages(messages)
    assert str(refused.value) == f"Blocked by a protection rule of Nadir: {reason}"


@pytest.mark.ticket("MLX-211")
@pytest.mark.ac("MLX-211:AC6")
def test_the_message_of_the_user_comes_first() -> None:
    words = WordsRule(question=BLOCK, words=("Aurora",), message="This project is private.")
    rules = side(QUESTION, words=words, **ALL_BLOCKED)
    with pytest.raises(Blocked) as refused:
        QuestionGuard(rules, Values()).messages([message("user", "Aurora paul@mail.fr Aurora")])
    assert str(refused.value) == (
        "This project is private. Blocked by a protection rule of Nadir: the question holds an email address.")
    assert rules.used == {"words:block:question", "personal:block:question"}


@pytest.mark.ticket("MLX-211")
def test_messages_that_are_not_a_list_are_read_too() -> None:
    with pytest.raises(Blocked):
        QuestionGuard(side(QUESTION, **ALL_BLOCKED), Values()).messages("paul@mail.fr")
