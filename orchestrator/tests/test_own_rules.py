"""The protection rules that the user writes: their lines, their settings and their limits (MLX-209)."""

from __future__ import annotations

import json
import random
import re
import time

import pytest

from orchestrator.gateway.text_guard import ANSWER, QUESTION, AnswerGuard, Blocked, QuestionGuard, Side, Values
from orchestrator.protection import (
    BLOCK, MASK, OFF, RULES, WARN, OwnRule, ProtectionError, add_rule, checked_names, checked_rule, forget_rule,
    protection_rules, save_rule, title_of,
)
from orchestrator.protection_lines import Lines, _plain

pytestmark = pytest.mark.ticket("MLX-209")

CUSTOMER = {"title": "Customer number", "words": ["Aurora"], "formats": ["CUST-####"]}


@pytest.fixture(autouse=True)
def home(settings, tmp_path):
    settings.NADIR_HOME = str(tmp_path)
    return tmp_path


def rule(**given) -> OwnRule:
    return checked_rule("own-000001", {"title": "Customer number", **given})


def values(own: OwnRule, text: str) -> list[str]:
    return [text[item.start:item.end] for item in own.find(text)]


# AC2: the notation


@pytest.mark.ac("MLX-209:AC2")
@pytest.mark.parametrize(("line", "text", "expected"), [
    ("CUST-####", "CUST-1234, CUST-123, CUST-12345, xCUST-1234, cust-1234, (CUST-5678)", ["CUST-1234", "CUST-5678"]),
    ("###", "123 1234 a123 12", ["123"]),
    ("AB*", "AB AB1 AB-c_2. ABé", ["AB1", "AB-c_2"]),
    ("*-FR", "x12-FR -FR y-FRA", ["x12-FR"]),
    ("K*#Z", "Kab1Z K1Z Kab12Z", ["Kab1Z", "Kab12Z"]),
    ("a.b/c", "a.b/c axb/c", ["a.b/c"]),
])
def test_what_a_format_finds(line: str, text: str, expected: list[str]) -> None:
    assert values(rule(formats=[line]), text) == expected


@pytest.mark.ac("MLX-209:AC2")
def test_a_word_is_whole_and_a_sign_is_only_a_sign() -> None:
    own = rule(words=["Aurora", "projet été", "c++", "a*b", "C#"])
    text = "AURORA auroral PROJET ÉTÉ C++ a*b axxb c# c1"
    assert values(own, text) == ["AURORA", "PROJET ÉTÉ", "C++", "a*b", "c#"]
    # A letter that takes more room without its capital does not move the others.
    assert values(own, "İİ aurora") == ["aurora"]


@pytest.mark.ac("MLX-209:AC2")
@pytest.mark.parametrize(("line", "reason"), [
    ("##", "at least 2 fixed characters, or 3 #"), ("a*", "at least 2 fixed characters, or 3 #"), ("*", "at least 2"),
    ("AB**", "one * only"), ("(a+)+$", "can only have letters"), ("AB 12", "without spaces"), ("x" * 201, "200 characters"),
])
def test_a_format_that_is_refused_says_why(line: str, reason: str) -> None:
    with pytest.raises(ValueError, match=re.escape(reason)):
        rule(formats=[line])


def as_expression(line: str) -> str:
    shapes = {"#": "[0-9]", "*": "[A-Za-z0-9_-]+"}
    return "".join(shapes.get(character) or re.escape(character) for character in line)


def one_by_one(words: list[str], formats: list[str], text: str) -> list[tuple[int, int]]:
    """The same values, found with one regular expression for each line and every place."""
    plain = _plain(text)
    readings = [(rf"(?<!\w){re.escape(_plain(word))}(?!\w)", plain) for word in words]
    readings += [(rf"(?<![A-Za-z0-9]){as_expression(line)}(?![A-Za-z0-9])", text) for line in formats]
    joined: list[tuple[int, int]] = []
    found = {match.span() for shape, read in readings for start in range(len(text)) if (match := re.compile(shape).match(read, start))}
    for start, end in sorted(found, key=lambda span: (span[0], -span[1])):
        if joined and start < joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end))
        else:
            joined.append((start, end))
    return joined


@pytest.mark.ac("MLX-209:AC2")
def test_the_lines_read_together_find_the_same_as_one_by_one() -> None:
    chance = random.Random(209)

    def some(characters: str, longest: int) -> str:
        return "".join(chance.choice(characters) for _ in range(chance.randint(1, longest)))

    for _ in range(4000):
        words = [word for _ in range(3) if (word := some("aé1- ", 4).strip())]
        formats = [some("a1-.#", 3) + chance.choice(("", "*")) + some("a1-.#", 2) for _ in range(3)]
        text = some("aAé11-. ", 16)
        found = Lines(((tuple(words), tuple(formats)),)).find(text)
        assert [(start, end) for _rule, start, end in found] == one_by_one(words, formats, text), (words, formats, text)


# AC4: the marks


@pytest.mark.ac("MLX-209:AC4")
@pytest.mark.parametrize(("title", "label"), [
    ("Customer number", "CUSTOMER_NUMBER"), ("  Numéro   client ", "NUMERO_CLIENT"), ("Client 2", "CLIENT2"),
    ("2024 / clients (EU)", "2024_CLIENTS_EU"), ("x" * 40, "X" * 40), ("Client 2 bis 3", "CLIENT2_BIS3"),
])
def test_the_mark_comes_from_the_name(title: str, label: str) -> None:
    own = rule(title=title, words=["a"])
    assert own.label == label
    kept = Values()
    assert kept.put_back(kept.hide("value", label)) == "value"
    assert kept.marks["value"] == f"[{label}_1]"
    assert kept.put_back(f"[{label}]") == f"[{label}]"


@pytest.mark.ac("MLX-209:AC4")
@pytest.mark.parametrize(("title", "reason"), [
    ("customer-NUMBER", "already that of the rule 'Customer number'"), ("Email", "already that of a ready-made rule"),
    ("Word", "already that of a ready-made rule"), ("personal data", "name of a ready-made rule"),
    ("客户", "at least one letter"), ("2024", "at least one letter"), ("", "at least one letter"), ("x" * 41, "40 characters"),
])
def test_a_name_that_is_refused(title: str, reason: str) -> None:
    add_rule(CUSTOMER)
    with pytest.raises(ValueError, match=reason):
        add_rule({**CUSTOMER, "title": title})
    assert len(protection_rules()) == len(RULES) + 1


@pytest.mark.ac("MLX-209:AC4")
def test_two_names_that_differ_by_a_number_do_not_mix_their_values() -> None:
    rules = {"own-1": rule(title="Client", formats=["A-##"]), "own-2": rule(title="Client 2", formats=["B-##"], answer=MASK)}
    kept = Values()
    asked = QuestionGuard(Side(QUESTION, rules, set()), kept).checked("A-11 A-22 B-33")
    assert asked == "[CLIENT_1] [CLIENT_2] [CLIENT2_1]"
    answer = AnswerGuard(Side(ANSWER, rules, set()), kept)
    assert answer.feed(f"{asked} B-44", last=True) == "A-11 A-22 B-33 [CLIENT2]"


# AC1 and AC6: the settings


@pytest.mark.ac("MLX-209:AC1")
def test_a_new_rule_hides_in_the_question_only(home) -> None:
    name = add_rule(CUSTOMER)
    own = protection_rules()[name]
    assert (own.question, own.answer, own.message) == (MASK, OFF, "")
    assert (own.words, own.formats) == (("Aurora",), ("CUST-####",))
    assert checked_names([name, "size"]) == ["size", name]


@pytest.mark.ac("MLX-209:AC6")
def test_a_rule_is_changed_renamed_and_deleted(home) -> None:
    name, other = add_rule(CUSTOMER), add_rule({"title": "Project", "words": ["Blue"]})
    save_rule(name, {**CUSTOMER, "title": "Client", "answer": WARN})
    save_rule("size", {"limit": 5})
    rules = protection_rules()
    assert list(rules) == [*RULES, name, other]
    assert (title_of(name, rules), rules[name].answer, rules["size"].limit) == ("Client", WARN, 5)
    forget_rule(name)
    forget_rule("size")
    rules = protection_rules()
    assert list(rules) == [*RULES, other]
    assert title_of(name, rules) == "Deleted rule"
    with pytest.raises(ValueError, match="no longer there"):
        save_rule(name, CUSTOMER)


@pytest.mark.ac("MLX-209:AC1")
def test_the_file_of_the_former_version_is_read_as_it_is(home) -> None:
    (home / "data").mkdir()
    file = home / "data" / "protection.json"
    file.write_text('{"words": {"question": "block", "answer": "off", "words": ["Blue"], "message": ""}}')
    assert protection_rules()["words"].words == ("Blue",)
    save_rule("size", {"limit": 5})
    assert "own" not in json.loads(file.read_text())


@pytest.mark.ac("MLX-209:AC1")
@pytest.mark.parametrize("own", [
    3, [3], [{"title": "A", "words": ["a"]}], [{"id": "size", "title": "A", "words": ["a"]}], [{"id": "own-000001"}],
    [{"id": "own-000001", "title": "A", "words": ["a"]}, {"id": "own-000001", "title": "B", "words": ["a"]}],
    [{"id": "own-000001", "title": "A", "words": ["a"]}, {"id": "own-000002", "title": "a", "words": ["a"]}],
])
def test_a_damaged_rule_is_not_no_rule(home, own) -> None:
    (home / "data").mkdir()
    (home / "data" / "protection.json").write_text(json.dumps({"own": own}))
    with pytest.raises(ProtectionError):
        protection_rules()


@pytest.mark.ac("MLX-209:AC8")
def test_the_limits() -> None:
    lines = [f"word {number}" for number in range(200)]
    assert len(rule(words=lines[:150], formats=[f"AB{number}" for number in range(50)]).formats) == 50
    for wrong in ({"words": lines, "formats": ["AB1"]}, {"words": [*lines, "more"]}, {"words": ["x" * 201]}, {}):
        with pytest.raises(ValueError):
            rule(**wrong)
    for number in range(20):
        add_rule({"title": f"Rule {number}", "words": ["a"]})
    with pytest.raises(ValueError, match="20 rules at most"):
        add_rule({"title": "One more", "words": ["a"]})


# The question and the answer


def side(name: str, **rules: OwnRule) -> Side:
    return Side(name, rules, set())


@pytest.mark.ac("MLX-209:AC1")
def test_each_action_and_the_message_of_refusal() -> None:
    text = "Ask CUST-1234"
    for action, expected in ((OFF, text), (WARN, text), (MASK, "Ask [CUSTOMER_NUMBER_1]")):
        rules = side(QUESTION, own=rule(formats=["CUST-####"], question=action))
        assert QuestionGuard(rules, Values()).checked(text) == expected
        assert rules.used == (set() if action == OFF else {f"own:{action}:question"})
    for message, expected in (
        ("", "Blocked by a protection rule of Nadir: the {} holds a value of the rule 'Customer number'."),
        ("Ask Paul.", "Ask Paul."),
    ):
        own = rule(formats=["CUST-####"], question=BLOCK, answer=BLOCK, message=message)
        with pytest.raises(Blocked) as refused:
            QuestionGuard(side(QUESTION, own=own), Values()).checked(text)
        assert str(refused.value) == expected.format("question")
        with pytest.raises(Blocked) as refused:
            AnswerGuard(side(ANSWER, own=own), Values()).feed(text, last=True)
        assert str(refused.value) == expected.format("answer")


@pytest.mark.ac("MLX-209:AC5")
def test_the_strongest_action_wins_and_each_rule_is_noted() -> None:
    def rules(*actions: str) -> Side:
        return side(QUESTION, **{f"r{place}": rule(title=f"Rule {place}", words=["Aurora"], question=action)
                                 for place, action in enumerate(actions)})

    hidden = rules(WARN, MASK, MASK)
    assert QuestionGuard(hidden, Values()).checked("Aurora") == "[RULE1_1]"
    assert hidden.used == {"r0:warn:question", "r1:mask:question", "r2:mask:question"}
    with pytest.raises(Blocked, match="Rule 1"):
        QuestionGuard(rules(MASK, BLOCK), Values()).checked("Aurora")


@pytest.mark.ac("MLX-209:AC4")
def test_a_format_that_looks_like_the_mark_leaves_it_alone() -> None:
    own = {"own": rule(title="Cust", formats=["CUST*"], answer=MASK)}
    kept = Values()
    assert QuestionGuard(side(QUESTION, **own), kept).checked("CUST-12") == "[CUST_1]"
    assert AnswerGuard(side(ANSWER, **own), kept).feed("[CUST_1] [CUST_2] CUST-3", last=True) == "CUST-12 [[CUST]] [CUST]"


@pytest.mark.ac("MLX-209:AC5")
def test_a_failure_does_not_show_the_text(monkeypatch) -> None:
    def broken(*_args):
        raise RuntimeError("CUST-1234")

    monkeypatch.setattr(Lines, "find", broken)
    with pytest.raises(ProtectionError) as failed:
        QuestionGuard(side(QUESTION, own=rule(formats=["CUST-####"])), Values()).checked("CUST-1234")
    assert str(failed.value) == "Your own rules failed (RuntimeError)."


PIECES = [
    "projet été", "projet ", "PROJET", "Aurora", "aurora b", "«x»", "«x»", "c++", "c++", "é", ".", " ", " ", "\n", "x", "CUST-1234",
    "CUST-12", "34", "ID", "-a_b", "/", "客户", "[CLIENT_1]", "[CLIENT_9]", "[", "paul@mail.fr", "a b", " a b",
]


@pytest.mark.ac("MLX-209:AC7")
def test_an_answer_cut_anywhere_is_the_same() -> None:
    rules = {
        "own-1": rule(title="Client", formats=["CUST-####", "ID*/"], answer=MASK),
        "own-2": rule(title="Project", words=["projet été", "Aurora", "aurora borealis", "«x»", "c++", "客户", "a b a"], answer=MASK),
        "own-3": rule(title="Seen", words=["paul", "a b"], answer=WARN),
    }
    chance = random.Random(209)

    def guard() -> AnswerGuard:
        kept = Values()
        kept.hide("CUST-0000", "CLIENT")
        return AnswerGuard(Side(ANSWER, rules, set()), kept)

    for _ in range(6000):
        text = "".join(chance.choice(PIECES) for _ in range(chance.randint(1, 10)))
        pieces, shown, place = guard(), "", 0
        while place < len(text):
            size = chance.choice((1, 1, 2, 3, 5, 17))
            shown += pieces.feed(text[place:place + size])
            place += size
        assert shown + pieces.feed("", last=True) == guard().feed(text, last=True), repr(text)


@pytest.mark.ac("MLX-209:AC7")
def test_only_a_possible_value_waits() -> None:
    answer = AnswerGuard(side(ANSWER, own=rule(words=["projet été"], answer=MASK)), Values())
    assert [answer.feed(piece) for piece in ("été, proj", "et ", "été", "s et ", "projet été ")] == [
        "été, ", "", "", "projet étés et ", "[CUSTOMER_NUMBER] "]


# AC8: the time


def many(line) -> list[OwnRule]:
    """20 rules of 200 lines, written by ``line(number)``."""
    return [
        OwnRule(f"Rule {number}", answer=OFF, formats=tuple(line(number * 200 + place) for place in range(200)))
        for number in range(20)
    ]


def ones(count: int, number: int) -> str:
    """``1-1-1-``, where the bits of the number say which digits are any digit: all these lines find the same text."""
    return "".join("#-" if number >> place & 1 else "1-" for place in range(count))


@pytest.mark.ac("MLX-209:AC8")
@pytest.mark.parametrize(("line", "text"), [
    (lambda number: f"CUST-{number:04}-####-" + "x" * 180, "The customer CUST-0012-3456 called. " * 2800),
    (lambda number: ones(99, number) + "ZZ", "1-" * 50_000),
    (lambda number: ones(49, number) + "*" + "-1" * 49, "1-" * 50_000),
    (lambda number: "*" + ones(90, number) + "ZZ", "1-" * 50_000),
], ids=["usual", "all but the end", "run in the middle", "run first"])
def test_the_largest_rules_read_a_long_question_in_time(line, text: str) -> None:
    rules = {f"own-{place}": own for place, own in enumerate(many(line))}
    text = text[:100_000]
    guard = QuestionGuard(Side(QUESTION, rules, set()), Values())
    # The work of this thread only: other tests run at the same time (MLX-233).
    started = time.thread_time()
    guard.checked(text)
    # One second on the Mac of the product owner: the measure is in the pull request. Other Macs are slower.
    assert time.thread_time() - started < 4
