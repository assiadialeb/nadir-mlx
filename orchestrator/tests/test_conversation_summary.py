"""What a summary replaces, and what is accepted of it (MLX-200)."""

from __future__ import annotations

import pytest

from orchestrator.conversation_summary import (
    SummaryError,
    checked_summary,
    is_nearly_full,
    is_summary,
    is_worth_it,
    prepare,
    summary_message,
    tokens_of,
)

pytestmark = pytest.mark.ticket("MLX-200")

SYSTEM = {"role": "system", "content": "Be brief."}
CALL = {"role": "assistant", "content": "", "tool_calls": [
    {"id": "1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Nice"}'}},
]}
RESULT = {"role": "tool", "tool_call_id": "1", "name": "weather", "content": "It rains."}


def count(text: str) -> int:
    return len(text.split())


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def answer(text: str) -> dict:
    return {"role": "assistant", "content": text}


def talk(exchanges: int, words: int = 10) -> list[dict]:
    return [
        message for number in range(exchanges)
        for message in (user(f"question{number}"), answer(" ".join([f"answer{number}"] * words)))
    ]


@pytest.mark.ac("MLX-200:AC1")
def test_the_instructions_and_the_last_exchanges_stay() -> None:
    messages = [SYSTEM, *talk(7)]
    plan = prepare(messages, count)
    assert (plan.start, plan.end) == (1, 7)
    assert "question2" in plan.question
    assert "question3" not in plan.question
    assert "Be brief." not in plan.question


@pytest.mark.ac("MLX-200:AC1")
@pytest.mark.parametrize(("limit", "kept"), [(4000, 4), (2000, 2), (800, 0)])
def test_fewer_exchanges_stay_when_they_take_more_than_a_quarter(limit, kept) -> None:
    messages = talk(6, words=200)
    assert (len(messages) - prepare(messages, count, limit).end) // 2 == kept


@pytest.mark.ac("MLX-200:AC2")
def test_a_question_without_answer_always_stays() -> None:
    question = user("word " * 500)
    messages = [*talk(6), question]
    assert messages[prepare(messages, count, 1000).end:][-1] is question


@pytest.mark.ac("MLX-200:AC4")
@pytest.mark.parametrize("limit", [None, 700, 900, 2000])
@pytest.mark.parametrize("last", [[], [user("And now?")], [user("And now?"), CALL, RESULT]])
def test_a_call_and_its_result_stay_together(limit, last) -> None:
    messages = [m for number in range(7) for m in (user(f"q{number} " * 20), CALL, RESULT, answer("Take an umbrella."))]
    messages += last
    plan = prepare(messages, count, limit)
    # Cut only where the user speaks: what comes before is complete.
    assert plan.end == len(messages) or messages[plan.end]["role"] == "user"
    assert plan.end <= len(messages) - len(last)


@pytest.mark.ac("MLX-200:AC4")
def test_the_model_reads_the_calls_and_the_pictures_as_text() -> None:
    picture = {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "text", "text": "Look"},
    ]}
    plan = prepare([picture, CALL, RESULT, answer("Rain."), *talk(4)], count)
    assert "User: [A picture]\nLook" in plan.question
    assert 'Assistant: [It uses the tool weather: {"city": "Nice"}]' in plan.question
    assert "Result of the tool weather: It rains." in plan.question
    assert "base64" not in plan.question
    assert plan.size > 1000  # A picture takes room too.


def test_a_former_summary_is_summarized_with_what_follows() -> None:
    plan = prepare([summary_message("Her name is Ada."), *talk(5)], count)
    assert plan.end == 3
    assert "Earlier summary: Her name is Ada.\n\nUser: question0" in plan.question


@pytest.mark.ac("MLX-200:AC5")
@pytest.mark.parametrize("messages", [
    [], [SYSTEM], [user("Hello")], talk(4), [summary_message("Ada."), *talk(4)], [SYSTEM, *talk(2), user("More")],
])
def test_there_can_be_nothing_to_summarize(messages) -> None:
    with pytest.raises(SummaryError, match="nothing to summarize"):
        prepare(messages, count)


@pytest.mark.ac("MLX-200:AC2")
def test_the_question_always_fits_in_the_limit() -> None:
    long = f"START {'word ' * 3000} END"
    messages = [user("My name is Ada."), answer(long), user("Go on"), answer(long), user("And?")]
    plan = prepare(messages, count, 2000, reserved=100)
    assert plan.is_shortened
    assert count(plan.question) + plan.max_tokens + 100 <= 2000
    assert "My name is Ada." in plan.question
    assert "START" in plan.question
    assert "END" in plan.question
    assert " […] " in plan.question
    assert not prepare(messages, count, 20_000).is_shortened


@pytest.mark.ac("MLX-200:AC5")
def test_a_limit_can_be_too_short() -> None:
    with pytest.raises(SummaryError, match="too short"):
        prepare([*talk(3, words=300), user("And?")], count, 300)


@pytest.mark.parametrize(("text", "language"), [
    ("Quel est le prix de la maison et des travaux ?", "French"),
    ("What is the price of the house?", "English"),
    ("Was ist der Preis und die Zeit?", "German"),
    ("家はいくらですか", "the language of the user"),
])
def test_the_summary_is_in_the_language_of_the_user(text, language) -> None:
    assert f"Write in {language}, " in prepare([user(text), answer("The answer is in English."), *talk(4)], count).question


@pytest.mark.ac("MLX-200:AC5")
@pytest.mark.parametrize(("text", "is_cut", "reason"), [
    ("  \n", False, "wrote nothing"),
    ("word " * 500, False, "not shorter"),
    ("Ada wants", True, "did not finish"),
])
def test_a_bad_summary_is_refused(text, is_cut, reason) -> None:
    plan = prepare(talk(6), count)
    with pytest.raises(SummaryError, match=reason):
        checked_summary(text, plan, count, is_cut=is_cut)


def test_a_good_summary_is_accepted() -> None:
    plan = prepare(talk(8, words=100), count)
    assert checked_summary(" Ada wants a house.\n", plan, count) == "Ada wants a house."
    assert is_summary(summary_message("Ada wants a house."))
    assert not is_summary(user("Hello"))


@pytest.mark.ac("MLX-200:AC2")
def test_the_conversation_is_nearly_full_at_75_percent() -> None:
    assert [is_nearly_full(tokens, 1000) for tokens in (749, 750)] == [False, True]
    assert not is_nearly_full(10**9, None)
    plan = prepare(talk(8, words=100), count)
    assert plan.size == tokens_of(talk(4, words=100), count)
    assert is_worth_it(plan, plan.size * 8)
    assert not is_worth_it(plan, plan.size * 8 + 8)
