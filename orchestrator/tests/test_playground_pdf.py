"""A PDF in the Playground: each page becomes a picture (MLX-248)."""

from __future__ import annotations

import base64
import io
import subprocess
import sys
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from PIL import Image

from orchestrator import pdf_pages, playground_views
from orchestrator.playground import MOST_IMAGES

pytestmark = pytest.mark.ticket("MLX-248")

on_a_mac = pytest.mark.skipif(sys.platform != "darwin", reason="macOS draws the pages")
STATIC = Path(__file__).resolve().parents[1] / "static/orchestrator/js"


@pytest.fixture
def page(client, db):
    client.force_login(get_user_model().objects.create_user("reader"))
    return client


def pdf(*sizes: tuple[int, int]) -> bytes:
    """Pages that are red at the top, and blue below."""
    pages = []
    for width, height in sizes:
        picture = Image.new("RGB", (width, height), "blue")
        picture.paste("red", (0, 0, width, height // 4))
        pages.append(picture)
    file = io.BytesIO()
    pages[0].save(file, "PDF", save_all=True, append_images=pages[1:])
    return file.getvalue()


def ask(page, content: bytes):
    return page.post("/playground/pages/", data=content, content_type="application/pdf")


def opened(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.removeprefix("data:image/jpeg;base64,"))))


@on_a_mac
@pytest.mark.ac("AC1")
def test_ac1_each_page_becomes_a_picture_the_right_way_up(page):
    answer = ask(page, pdf((300, 400), (400, 200))).json()
    first, second = map(opened, answer["pages"])
    assert (answer["total"], first.size, second.size) == (2, (1200, 1600), (1600, 800))
    assert first.getpixel((600, 50))[0] > 200 and first.getpixel((600, 1500))[2] > 200


@on_a_mac
@pytest.mark.ac("AC1")
def test_ac1_a_turned_page_is_shown_as_a_reader_does(page):
    turned = pdf((300, 400)).replace(b"/MediaBox", b"/Rotate 90 /MediaBox")
    [picture] = map(opened, ask(page, turned).json()["pages"])
    assert picture.size == (1600, 1200)
    assert picture.getpixel((1550, 600))[0] > 200


@on_a_mac
@pytest.mark.ac("AC2")
def test_ac2_only_the_pages_that_fit(page):
    answer = ask(page, pdf(*[(30, 40)] * 32)).json()
    assert (len(answer["pages"]), answer["total"]) == (MOST_IMAGES, 32)


@on_a_mac
@pytest.mark.ac("AC3")
@pytest.mark.parametrize("content", [b"", b"not a PDF", b"%PDF-1.4 cut"])
def test_ac3_a_damaged_file(page, content):
    response = ask(page, content)
    assert (response.status_code, response.json()["error"]) == (400, "This PDF cannot be read. It may be damaged.")


@on_a_mac
@pytest.mark.ac("AC4")
@pytest.mark.parametrize("content", [pdf((30, 40), (40, 30)), b"not a PDF"])
def test_ac4_the_other_process_gives_what_it_reads(content):
    read = pdf_pages._read(content, 1)
    try:
        assert pdf_pages.pages_of(content, 1) == read
    except ValueError as error:
        assert str(error) == read["error"]


@pytest.mark.ac("AC3")
def test_ac3_a_file_too_large(page, monkeypatch):
    monkeypatch.setattr(playground_views, "_MOST_BYTES", 5)
    response = ask(page, b"123456")
    assert response.status_code == 413 and "too large" in response.json()["error"]


@pytest.mark.ac("AC4")
@pytest.mark.parametrize(("end", "reason"), [
    (subprocess.CalledProcessError(-11, "python"), "may be damaged"),
    (subprocess.TimeoutExpired("python", 60), "too long"),
    (subprocess.CompletedProcess([], 0, b'{"error": "This PDF has a password."}'), "password"),
])
def test_ac4_the_other_process_can_fail(page, monkeypatch, end, reason):
    def run(*_given, **options):
        assert options["input"] == b"content"
        if isinstance(end, Exception):
            raise end
        return end

    monkeypatch.setattr(pdf_pages.subprocess, "run", run)
    response = ask(page, b"content")
    assert response.status_code == 400 and reason in response.json()["error"]


@pytest.mark.ac("AC1")
def test_ac1_the_page_takes_a_pdf(page):
    assert 'accept="image/*,application/pdf"' in page.get("/playground/").content.decode()
    assert "readPages(file, page)" in (STATIC / "playground.js").read_text()


@pytest.mark.django_db
def test_nobody_else_can_ask(client):
    assert ask(client, b"").status_code == 302
