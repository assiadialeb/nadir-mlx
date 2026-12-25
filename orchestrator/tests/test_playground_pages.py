"""An OCR model reads the pages of a PDF one at a time (MLX-262)."""

from __future__ import annotations

import json

import httpx
import pytest
from django.conf import settings

from orchestrator.tests.test_playground import PICTURE, delta, make_model, one_answer, page, say, send  # noqa: F401

pytestmark = [pytest.mark.ticket("MLX-262"), pytest.mark.django_db]

OTHER = PICTURE.replace("base64,", "base64,AAAA")


def says(text: str, finish: str = "stop") -> httpx.Response:
    lines = (delta(content=text), delta(finish, usage={"prompt_tokens": 100, "completion_tokens": 20}))
    return httpx.Response(200, text="".join(f"data: {json.dumps(line)}\n\n" for line in lines))


def refuses(code: str) -> httpx.Response:
    return httpx.Response(400, json={"error": {"code": code, "message": "No."}})


def read(page, answers, *before, model=None, pictures=(PICTURE, OTHER), words="Read this."):  # noqa: F811
    """The text shown, the last event, and what the model was asked."""
    waiting = iter(answers)
    model = model or make_model("GLM-OCR-8bit", mode="MULTIMODAL")
    with one_answer(lambda _request: next(waiting)) as asked:
        _, events = send(page, model, messages=[*before, say(words, images=list(pictures), at="2026-12-26T10:00")])
    text = "".join(event.get("text", "") for event in events)
    return text, events[-1], [json.loads(request.content)["messages"] for request in asked]


@pytest.mark.ac("MLX-262:AC1")
@pytest.mark.ac("MLX-262:AC2")
def test_each_page_is_asked_alone_then_shown_in_order(page):  # noqa: F811
    text, last, asked = read(page, [says("One"), says("Two")], say("Hello"), {"role": "assistant", "text": "Hi"})
    assert text == "## Page 1\n\nOne\n\n## Page 2\n\nTwo"
    # Neither the other page, nor the messages before, nor the date.
    assert asked == [
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Read this."}]}]
        for url in (PICTURE, OTHER)
    ]
    done = last["done"]
    assert (done["tokens"], done["prompt_tokens"], done["is_cut"]) == (40, 200, False)
    assert "first_token_ms" in done and "tokens_per_second" not in done


@pytest.mark.ac("MLX-262:AC1")
def test_a_single_page_has_no_title(page):  # noqa: F811
    text, last, _ = read(page, [says("One")], pictures=[PICTURE])
    assert (text, last["done"]["tokens"]) == ("One", 20)


@pytest.mark.ac("MLX-262:AC6")
def test_pages_sent_without_words_get_an_instruction(page):  # noqa: F811
    _, _, asked = read(page, [says("One"), says("Two")], words=" ")
    assert [question["content"][-1]["text"] for [question] in asked] == ["Free OCR."] * 2


@pytest.mark.ac("MLX-262:AC3")
def test_a_page_that_fails_or_is_cut_does_not_stop_the_others(page):  # noqa: F811
    text, last, _ = read(page, [says("One", "length"), refuses("bad_gateway"), says("Three")], pictures=[PICTURE] * 3)
    first, second, third = text.split("\n\n## ")
    assert "not complete" in first and "stopped before the end" in second and third == "Page 3\n\nThree"
    assert last["done"]["tokens"] == 40


@pytest.mark.ac("MLX-262:AC3")
@pytest.mark.parametrize("answers, asked", [
    ([refuses("protection_blocked")], 1),
    ([refuses("bad_gateway"), refuses("bad_gateway")], 2),
])
def test_an_error_is_told_when_nothing_was_read(page, answers, asked):  # noqa: F811
    _, last, requests = read(page, answers)
    assert last["error"] and len(requests) == asked


@pytest.mark.ac("MLX-262:AC3")
def test_stopping_does_not_ask_for_the_next_page(page):  # noqa: F811
    from orchestrator.playground_pages import page_requests, read_pages

    requests = page_requests({"messages": [say(images=[PICTURE, OTHER])]}, make_model("GLM-OCR-8bit", mode="MULTIMODAL"))
    with one_answer(says("One")) as asked:
        events = read_pages(requests)
        assert [next(events), next(events)] == [{"text": "## Page 1\n\n"}, {"text": "One"}]
        events.close()
    assert len(asked) == 1


@pytest.mark.ac("MLX-262:AC4")
def test_another_vision_model_receives_all_the_pages(page):  # noqa: F811
    text, _, [[question]] = read(page, [says("Both")], model=make_model("Qwen3-VL-4B", mode="MULTIMODAL"))
    assert text == "Both" and [part["type"] for part in question["content"]] == ["image_url", "image_url", "text"]


@pytest.mark.ac("MLX-262:AC1")
def test_the_architecture_also_tells_an_ocr_model(page, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "MODELS_DIR", tmp_path)
    (tmp_path / "reader").mkdir()
    (tmp_path / "reader" / "config.json").write_text(json.dumps({"model_type": "glm_ocr", "vision_config": {"depth": 1}}))
    text, _, asked = read(page, [says("One"), says("Two")], model=make_model("reader", mode="MULTIMODAL"))
    assert len(asked) == 2 and "Page 2" in text
