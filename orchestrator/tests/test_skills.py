"""Skills of the Playground (MLX-174)."""

from __future__ import annotations

import io
import json
import re
import stat
import zipfile
from pathlib import Path

import httpx
import pytest
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile

from orchestrator import skills
from orchestrator.tests.test_playground import make_model, one_answer, send

pytestmark = [pytest.mark.ticket("MLX-174"), pytest.mark.django_db]

STATIC = Path(__file__).resolve().parents[1] / "static/orchestrator/js"
TEXT = "---\nname: short\ndescription: Answers in one line.\nlicense: MIT\n---\n\n# Rule\n\nOne line only.\n"
PAGE = "/playground/skills/"


@pytest.fixture(autouse=True)
def home(settings, tmp_path) -> Path:
    settings.NADIR_HOME = tmp_path / "nadir"
    skills._tokenizer.cache_clear()
    return settings.NADIR_HOME / "data" / "skills"


@pytest.fixture
def page(client):
    client.force_login(get_user_model().objects.create_superuser("teacher"))
    return client


def archive(files: dict[str, str | bytes], *, links: tuple[str, ...] = ()) -> bytes:
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w", zipfile.ZIP_DEFLATED) as file:
        for name, text in files.items():
            entry = zipfile.ZipInfo(name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = ((stat.S_IFLNK if name in links else stat.S_IFREG) | 0o644) << 16
            file.writestr(entry, text)
    return content.getvalue()


def add(page, content: bytes, name: str = "skill.zip", **fields) -> str:
    """The page that follows."""
    file = SimpleUploadedFile(name, content)
    return page.post(f"{PAGE}add/", {"file": file, **fields}, follow=True).content.decode()


def write(page, **fields):
    form = {"name": "short", "description": "Answers in one line.", "instructions": "One line only.", **fields}
    return page.post(f"{PAGE}save/", form, follow=True)


# --- Add ---


@pytest.mark.ac("MLX-174:AC1")
@pytest.mark.parametrize("path", ["SKILL.md", "short/SKILL.md"])
def test_a_skill_is_added_from_a_zip_file(page, path) -> None:
    html = add(page, archive({path: TEXT}))
    assert "short is added. Read it before you use it." in html
    skill = skills.get_skill("short")
    assert (skill.description, skill.instructions, skill.is_on) == ("Answers in one line.", "# Rule\n\nOne line only.", True)


@pytest.mark.ac("MLX-174:AC1")
def test_a_skill_is_added_from_a_folder(page) -> None:
    """The page sends the text of the skill, and only the names of the other files."""
    html = add(page, TEXT.replace("\n", "\r\n").encode(), "SKILL.md", left_out=json.dumps(["scripts/run", "notes.txt"]))
    assert "scripts/run, notes.txt" in html
    assert skills.get_skill("short").left_out == ("scripts/run", "notes.txt")
    script = (STATIC / "skills.js").read_text()
    assert "inFolder(file) === 'SKILL.md'" in script
    assert "webkitdirectory" in html


@pytest.mark.parametrize("left_out", ["not json", '{"a": 1}', "[1, 2]", ""])
def test_wrong_names_of_files_are_ignored(page, left_out) -> None:
    add(page, TEXT.encode(), "SKILL.md", left_out=left_out)
    assert skills.get_skill("short").left_out == ()


@pytest.mark.ac("MLX-174:AC1")
def test_a_skill_is_written_then_changed(page) -> None:
    assert "review-my-texts is saved." in write(page, name="Review my texts").content.decode()
    form = page.get(f"{PAGE}?edit=review-my-texts").content.decode()
    assert "data-open" in form
    assert "One line only." in form.split("<dialog")[1]
    write(page, replaces="review-my-texts", name="shorter", instructions="Two words.\r\nNo more.")
    assert [skill.name for skill in skills.all_skills()] == ["shorter"]
    assert skills.get_skill("shorter").instructions == "Two words.\nNo more."


def test_a_change_keeps_what_the_page_does_not_show(page, home) -> None:
    add(page, TEXT.encode(), "SKILL.md", left_out='["a.py"]')
    page.post(f"{PAGE}short/switch/")
    write(page, replaces="short", description="New: with a colon")
    skill = skills.get_skill("short")
    assert (skill.description, skill.others, skill.left_out) == ("New: with a colon", {"license": "MIT"}, ("a.py",))
    assert not skill.is_on


def test_a_name_is_used_once(page) -> None:
    write(page)
    assert "already a skill named short" in add(page, TEXT.encode(), "SKILL.md")
    write(page, name="other")
    assert "already a skill named short" in write(page, replaces="other").content.decode()
    assert len(skills.all_skills()) == 2


# --- Refuse ---


@pytest.mark.ac("MLX-174:AC2")
@pytest.mark.parametrize(("text", "reason"), [
    ("One line only.", "must start with its name"),
    ("---\nname: [\n---\nx", "cannot be read"),
    ("---\nname: a\ndescription: use it: now\n---\nx", "put it between quotes"),
    ("---\njust text\n---\nx", "must give a name"),
    ("---\ndescription: a\n---\nx", "name of the skill is not valid"),
    ("---\nname: Not Valid\ndescription: a\n---\nx", "name of the skill is not valid"),
    ("---\nname: ../../up\ndescription: a\n---\nx", "name of the skill is not valid"),
    (f"---\nname: {'a' * 65}\ndescription: a\n---\nx", "name of the skill is not valid"),
    ("---\nname: a\n---\nx", "no description"),
    (f"---\nname: a\ndescription: {'a' * 1025}\n---\nx", "description of the skill is too long"),
    ("---\nname: a\ndescription: a\n---\n \n", "no instructions"),
    (f"---\nname: a\ndescription: a\n---\n{'x' * 204_801}", "instructions are too long"),
    ("x" * 300_000, "too large"),
    (b"\xff\xfe", "not a text file"),
])
def test_a_wrong_skill_is_refused_with_the_reason(page, text, reason) -> None:
    html = add(page, text if isinstance(text, bytes) else text.encode(), "SKILL.md")
    assert reason in html
    assert skills.all_skills() == []


@pytest.mark.ac("MLX-174:AC2")
def test_a_wrong_text_stays_in_the_form(page) -> None:
    response = write(page, description=" ")
    assert response.status_code == 400
    assert "no description" in response.content.decode()
    assert "One line only." in response.content.decode()


@pytest.mark.ac("MLX-174:AC2")
@pytest.mark.parametrize(("content", "reason"), [
    (b"not a zip", "cannot be read"),
    (archive({"README.md": "x"}), "no SKILL.md"),
    (archive({"a/SKILL.md": TEXT, "b/SKILL.md": TEXT}), "several skills"),
])
def test_a_wrong_zip_is_refused(page, content, reason) -> None:
    assert reason in add(page, content)
    assert skills.all_skills() == []


def test_no_file_or_a_large_one_is_refused(page, monkeypatch) -> None:
    assert "Choose the folder" in page.post(f"{PAGE}add/", follow=True).content.decode()
    monkeypatch.setattr("orchestrator.skills_views.MOST_UPLOAD_BYTES", 3)
    assert "too large" in add(page, TEXT.encode(), "SKILL.md")


# --- Stay inside ---


@pytest.mark.ac("MLX-174:AC6")
def test_nothing_of_an_archive_is_written_outside(page, tmp_path, home) -> None:
    add(page, archive({"SKILL.md": TEXT, "../../../out.txt": "x", "/abs.txt": "x", "scripts/run.py": "x"}))
    written = {str(file.relative_to(tmp_path)) for file in tmp_path.rglob("*") if file.is_file()}
    assert {name for name in written if "settings" not in name} == {
        "nadir/data/skills/short/SKILL.md", "nadir/data/skills/short/nadir.json",
    }


@pytest.mark.ac("MLX-174:AC6")
def test_a_link_is_never_followed(page, tmp_path, home) -> None:
    secret = tmp_path / "secret.md"
    secret.write_text(TEXT)
    assert "no SKILL.md" in add(page, archive({"SKILL.md": str(secret)}, links=("SKILL.md",)))
    (home / "linked").mkdir(parents=True)
    (home / "linked" / "SKILL.md").symlink_to(secret)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "SKILL.md").write_text(TEXT)
    (home / "short").symlink_to(outside)
    assert skills.all_skills() == []
    page.post(f"{PAGE}short/remove/")
    assert (outside / "SKILL.md").exists()


@pytest.mark.ac("MLX-174:AC6")
@pytest.mark.parametrize("name", ["..", "../short", "/etc", "", "a/b", "short\n"])
def test_a_name_never_leads_outside(name) -> None:
    with pytest.raises(skills.SkillError):
        skills.get_skill(name)
    with pytest.raises(skills.SkillError):
        skills.remove_skill(name)


def test_a_small_file_that_becomes_huge_is_refused(page) -> None:
    assert "too large" in add(page, archive({"SKILL.md": TEXT + "x" * 5_000_000}))


@pytest.mark.ac("MLX-174:AC7")
def test_scripts_are_named_and_left_out(page, home) -> None:
    html = add(page, archive({"s/SKILL.md": TEXT, "s/scripts/run": "x", "s/a.SH": "x", "s/b.txt": "x", "s/.DS_Store": "x"}))
    assert skills.get_skill("short").scripts == ["a.SH", "scripts/run"]
    assert "Nadir never runs them" in html
    assert ".DS_Store" not in html
    write(page, name="plain")
    assert "Nadir never runs" not in page.get(f"{PAGE}?show=plain").content.decode().split('id="skill-plain"')[1].split('id="skill-')[0]


# --- Read, turn off, remove ---


@pytest.mark.ac("MLX-174:AC3")
def test_a_skill_can_be_read_turned_off_and_removed(page, home) -> None:
    write(page, instructions="<script>alert(1)</script>")
    html = page.get(f"{PAGE}?show=short").content.decode()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert re.search(r'<details class="w-full" open>', html)
    page.post(f"{PAGE}short/switch/")
    assert not skills.get_skill("short").is_on
    assert 'value="short"' not in page.get("/playground/").content.decode()
    page.post(f"{PAGE}short/switch/", {"is_on": "true"})
    assert 'value="short"' in page.get("/playground/").content.decode()
    assert "short is removed." in page.post(f"{PAGE}short/remove/", follow=True).content.decode()
    assert not (home / "short").exists()


def test_a_skill_that_is_gone_is_told(page) -> None:
    for response in (page.get(f"{PAGE}?edit=gone", follow=True), page.post(f"{PAGE}gone/switch/", follow=True)):
        assert "no longer there" in response.content.decode()


@pytest.mark.ac("MLX-174:AC8")
def test_the_skills_are_with_the_data_of_nadir(page, home) -> None:
    assert page.get(PAGE).status_code == 200
    write(page)
    assert (home / "short" / "SKILL.md").is_file()
    (home / "short" / "nadir.json").write_text("damaged")
    (home / "broken").mkdir()
    (home / "broken" / "SKILL.md").write_text("damaged")
    assert [(skill.name, skill.is_on) for skill in skills.all_skills()] == [("short", True)]


def test_a_failed_save_leaves_the_skill_as_it_was(page, home, monkeypatch) -> None:
    write(page)
    monkeypatch.setattr(skills.os, "replace", lambda *_paths: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError, match="full"):
        skills.save_skill(skills.get_skill("short"), replaces="short")
    assert sorted(file.name for file in (home / "short").iterdir()) == ["SKILL.md", "nadir.json"]


def test_only_an_administrator_changes_the_skills(client) -> None:
    client.force_login(get_user_model().objects.create_user("guest"))
    assert client.get(PAGE).status_code == 403
    assert write(client).status_code == 403
    assert "Manage Skills" not in client.get("/playground/").content.decode()


# --- In a conversation ---


HELLO = {"messages": [{"role": "user", "text": "Hello"}]}


@pytest.fixture
def model():
    return make_model("talker")


@pytest.mark.ac("MLX-174:AC4")
def test_the_chosen_skills_join_the_instructions(page, model) -> None:
    write(page)
    write(page, name="polite", instructions="Say please.")
    with one_answer(httpx.Response(503, json={})) as asked:
        send(page, model, **HELLO, system="Be kind.", skills=["short", "polite", "short"])
        send(page, model, **HELLO)
    first, second = (json.loads(request.content)["messages"] for request in asked)
    assert first[0] == {"role": "system", "content": (
        "Be kind.\n\n# Skill: short\n\nAnswers in one line.\n\nOne line only."
        "\n\n# Skill: polite\n\nAnswers in one line.\n\nSay please."
    )}
    assert [message["role"] for message in second] == ["user"]
    script = (STATIC / "playground.js").read_text()
    assert "skills: skills()," in script
    assert "Skills in use: " in script


@pytest.mark.ac("MLX-174:AC4")
@pytest.mark.parametrize(("chosen", "reason"), [
    (["short"], "short is off"), (["gone"], "gone is off, or no longer there"), ("short", "unexpected"), ([1], "unexpected"),
])
def test_a_skill_that_cannot_be_used_is_refused(page, model, chosen, reason) -> None:
    write(page)
    page.post(f"{PAGE}short/switch/")
    status, events = send(page, model, **HELLO, skills=chosen)
    assert status == 400
    assert reason in events[0]["error"]


def tokenizer(folder: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    words.save(str(folder / "tokenizer.json"))


@pytest.mark.ac("MLX-174:AC5")
@pytest.mark.parametrize(("limit", "fits"), [(100_000, True), (1030, False)])
def test_the_page_tells_the_room_that_the_skills_take(page, settings, tmp_path, limit, fits) -> None:
    settings.MODELS_DIR = tmp_path / "models"
    folder = settings.MODELS_DIR / "talker"
    folder.mkdir(parents=True)
    tokenizer(folder)
    shape = {"num_hidden_layers": 2, "num_attention_heads": 2, "hidden_size": 8, "max_position_embeddings": limit}
    (folder / "config.json").write_text(json.dumps(shape))
    write(page)
    size = page.get(f"{PAGE}size/", {"model": make_model("talker").pk, "skill": ["short"]}).json()
    assert size == {"tokens": 10, "is_exact": True, "context": limit, "fits": fits}


@pytest.mark.ac("MLX-174:AC5")
def test_the_room_is_estimated_when_the_model_does_not_say(page, settings, tmp_path, model) -> None:
    settings.MODELS_DIR = tmp_path
    write(page)
    size = page.get(f"{PAGE}size/", {"model": model.pk, "skill": ["short"]}).json()
    assert size == {"tokens": 13, "is_exact": False}


@pytest.mark.parametrize("query", [{"model": "x"}, {"model": "99999"}, {"skill": "gone"}])
def test_a_wrong_question_about_the_room_is_refused(page, model, query) -> None:
    response = page.get(f"{PAGE}size/", {"model": model.pk, **query})
    assert response.status_code == 400
    assert response.json()["error"]
