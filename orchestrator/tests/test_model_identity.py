"""A model only presents itself with its names in Nadir (MLX-210)."""

from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest

from orchestrator.gateway.identity import Identity, NameGuard, identity_of
from orchestrator.gateway.route_cache import get_route_snapshot
from orchestrator.gateway.selectors import build_route_snapshot_from_db
from orchestrator.lifecycle_services import ensure_instance_ready
from orchestrator.models import InferenceInstance
from orchestrator.server_config_schema import validate_and_normalize_server_config
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import TEXT
from orchestrator.tests.test_gateway_protection import APIS, ask, each_api, events, said, streamed_or_not

pytestmark = pytest.mark.ticket("MLX-210")

TOTO = identity_of("Qwen3.8-Flash-Next", "Toto3", ("Toto",))


def shown(text: str, identity: Identity = TOTO, **more) -> str:
    return NameGuard(identity, **more).feed(text, last=True)


@pytest.fixture()
def engine(monkeypatch, settings, tmp_path):
    settings.NADIR_HOME = settings.MODELS_DIR = str(tmp_path)
    engine = fake_engine.install(monkeypatch)
    engine.target = replace(TEXT, identity=TOTO)
    return engine


# --- The instruction ---


@pytest.mark.django_db
def test_each_name_has_its_identity(settings, tmp_path, monkeypatch) -> None:
    settings.MODELS_DIR = str(tmp_path)
    config = {"model_id": "Toto3", "gateway_aliases": ["Toto"], "specialized": [{"name": "Alice", "reasoning": "on"}]}
    for port, mode, name in ((11400, "TEXT", "Qwen3"), (11401, "EMBEDDING", "bge-small")):
        InferenceInstance.objects.create(
            model_name=name, port=port, launch_mode=mode, status="RUNNING",
            server_config=validate_and_normalize_server_config(mode, config if mode == "TEXT" else {}, name))
    targets = build_route_snapshot_from_db().running_targets
    for name in ("toto3", "toto"):
        assert (targets[name].identity.name, targets[name].identity.others) == ("Toto3", ("Toto",))
        assert "also called Toto:" in targets[name].identity.instructions
    alice = targets["alice"].identity
    assert (alice.name, alice.others, "Qwen" in alice.words) == ("Alice", (), True)
    assert "Toto" not in alice.instructions
    assert "Qwen" not in targets["toto3"].identity.instructions
    assert targets["bge-small"].identity is None
    # The other path, for a request: it can wake the model.
    monkeypatch.setattr("orchestrator.lifecycle_services._instance_is_ready", lambda _instance: True)
    for name in ("toto3", "toto", "alice"):
        assert ensure_instance_ready(name).identity == targets[name].identity


@each_api
@streamed_or_not
def test_the_model_reads_its_name_first(engine, api: str, stream: bool) -> None:
    ask(api, stream=stream)
    first, *others = engine.sent["messages"]
    assert (first["role"], first["content"]) == ("system", TOTO.instructions)
    assert [message["role"] for message in others] == ["user"]


def test_the_instructions_of_the_app_follow_in_the_same_message(engine) -> None:
    ask("chat", messages=[{"role": "system", "content": "You are Alice."}, {"role": "user", "content": "Hi"}])
    assert engine.sent["messages"][0]["content"] == f"{TOTO.instructions}\n\nYou are Alice."
    assert len(engine.sent["messages"]) == 2


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "Hi"}],
    [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
])
def test_a_model_without_system_messages_reads_it_in_the_question(engine, messages) -> None:
    engine.target = replace(TEXT, identity=replace(TOTO, has_system_role=False))
    ask("chat", messages=messages)
    only, = engine.sent["messages"]
    assert only["role"] == "user"
    assert TOTO.instructions in str(only["content"])
    assert "Hi" in str(only["content"])


def test_a_message_that_the_model_refuses_is_not_changed(engine) -> None:
    engine.target = replace(TEXT, identity=replace(TOTO, has_system_role=False))
    messages = [{"role": "system", "content": "App"}, {"role": "user", "content": "Hi"}]
    ask("chat", messages=messages)
    assert engine.sent["messages"] == messages


@pytest.mark.parametrize(("template", "expected"), [
    ("", True),
    ("{% if messages[0].role == 'system' %}", True),
    ("{% if role == 'system' %}{{ raise_exception('System role not supported') }}", False),
    ("{{ messages[0].content }}", False),
])
def test_the_template_says_if_the_model_reads_system_messages(settings, tmp_path, template, expected) -> None:
    settings.MODELS_DIR = str(tmp_path)
    (tmp_path / "Any").mkdir()
    (tmp_path / "Any" / "chat_template.jinja").write_text(template)
    (tmp_path / "Any" / "config.json").write_text(json.dumps({"model_type": "gemma2"}))
    identity = identity_of("Any", "Toto3", ())
    assert identity.has_system_role is expected
    assert "Google" in identity.words  # The type of the model says it, not its folder.


def test_the_real_names() -> None:
    assert identity_of("NemoChonk-Nano-95B", "x", ()).words == ("NemoChonk",)
    unknown = identity_of("../bad", "x", ())
    assert (unknown.words, shown("I am Qwen.", unknown)) == ((), "I am Qwen.")
    # A name that the user chose is said as it is, but the maker stays hidden.
    named = identity_of("Qwen3-VL-4B", "qwen", ())
    assert "Qwen" not in named.words
    assert shown("I am Qwen, made by Alibaba.", named) == "I am qwen."
    assert shown("I am Qwen.", named) == "I am Qwen."


# --- The check of the answer ---


@pytest.mark.parametrize(("text", "expected"), [
    ("Je suis **Qwen**, un modèle développé par Alibaba Cloud. Et toi ?", "Je suis Toto3. Et toi ?"),
    ("Hello! I’m Qwen3.8-Flash, a model of Alibaba Group.", "Hello! I am Toto3."),
    ("**I am Qwen.** Hi", "**I am Toto3.** Hi"),
    ("I am a large language model, trained by Alibaba.", "I am Toto3."),
    ("I was developed by Alibaba, and I can help.", "I am Toto3, and I can help."),
    ("No, I am not Qwen.", "No, I am Toto3."),
    ("Non, je ne suis pas Qwen.", "Non, je suis Toto3."),
    ("Me llamo Qwen.", "Soy Toto3."),
    ("Meu nome é Qwen.", "Sou Toto3."),
    ("Ich bin Qwen, ein Modell.", "Ich bin Toto3, ein Modell."),
    ("Sono Qwen.", "Sono Toto3."),
    ("As a language model trained by Alibaba, I can help.", "As Toto3, I can help."),
    ("你好！我是由阿里巴巴开发的通义千问，你好。", "你好！我是Toto3，你好。"),
    ("我是Qwen。", "我是Toto3。"),
    # Once it said who it is, its names are hidden to the end.
    ("I am Qwen. Qwen is made by Alibaba.", "I am Toto3. Toto3 is made by Toto3."),
])
def test_it_does_not_present_itself_as_the_real_model(text: str, expected: str) -> None:
    assert shown(text) == expected


@pytest.mark.parametrize("text", [
    "Qwen is a series of models made by Alibaba.",
    "Features of models such as Qwen and Llama.",
    "I am sure that Qwen is good. I am a fan of Alibaba.",
    "I am not Gemma, the model by Google.",
    "I modelli migliori sono Qwen e Llama.",
    "I am 30 years old.\nI'm happy.",
    "I am here. " + "word " * 100 + "Qwen",
    "I am " + "very " * 60 + "happy with the model Qwen",
])
def test_it_can_speak_of_other_things(text: str) -> None:
    assert shown(text) == text


def test_json_stays_json() -> None:
    text = '{"who": "I am a model", "by": "Qwen", "name": "I am Qwen, by Alibaba"}'
    assert json.loads(shown(text, in_json=True)) == {"who": "I am a model", "by": "Qwen", "name": "I am Toto3"}


def test_a_text_in_pieces_gives_the_same_answer() -> None:
    parts = [
        "I am ", "I'm", " Qwen", "Qwen3.8", "Alibaba", " Cloud", ". ", ".", " ", "\n", "**", "a model ", "trained by ",
        "je suis ", "As ", "我是", "的", "I a", "word ", ",", "-", "x" * 50, "’", '"',
    ]
    chance = random.Random(210)
    for _ in range(4000):
        text = "".join(chance.choice(parts) for _ in range(chance.randint(1, 25)))
        guard, given, place = NameGuard(TOTO), "", 0
        while place < len(text):
            size = chance.choice((1, 2, 5, 20))
            given += guard.feed(text[place:place + size])
            place += size
        assert given + guard.feed("", last=True) == shown(text), text


@each_api
@streamed_or_not
def test_every_api_hides_the_real_model(engine, api: str, stream: bool) -> None:
    engine.pieces = ("Hi. I", " am Qw", "en, made by Ali", "baba.")
    text = said(ask(api, stream=stream))
    assert "I am Toto3" in text
    assert "wen" not in text
    assert "baba" not in text


@streamed_or_not
def test_the_thoughts_are_read_too(engine, stream: bool) -> None:
    engine.deltas = [{"reasoning_content": "I am Qw"}, {"reasoning_content": "en."}]
    engine.message = {"reasoning_content": "I am Qwen."}
    answer = ask("chat", stream=stream).text
    assert "wen" not in answer
    assert "en." not in answer


def test_the_calls_of_tools_do_not_wait(engine) -> None:
    calls = [{"index": 0, "id": "1", "function": {"name": "f", "arguments": text}} for text in ('{"a":', ' "I am Qwen"}')]
    engine.deltas, engine.pieces = [{"tool_calls": [call]} for call in calls], ()
    deltas = [event["choices"][0]["delta"] for event in events(ask("chat", stream=True)) if event.get("choices")]
    assert [delta["tool_calls"][0] for delta in deltas if delta.get("tool_calls")] == calls


def test_an_answer_without_a_name_is_given_as_it_came(engine) -> None:
    engine.pieces = ("Hello ", "you")
    before = ask("chat", stream=True).text
    engine.target = TEXT
    assert ask("chat", stream=True).text == before


@pytest.mark.django_db
def test_a_problem_in_the_rules_does_not_stop_a_model_without_rules(engine, tmp_path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "protection.json").write_text("{")
    assert ask("chat").status_code == 200


@pytest.mark.django_db
def test_the_count_of_tokens_includes_the_name(engine) -> None:
    InferenceInstance.objects.create(
        model_name="Qwen", port=11400, launch_mode="TEXT", status="RUNNING",
        server_config=validate_and_normalize_server_config("TEXT", {"model_id": "demo"}, "Qwen"))
    get_route_snapshot(force_refresh=True)
    path, body = "/v1/messages/count_tokens", APIS["anthropic"][1]
    with fake_engine.gateway() as app:
        counted = [app.post(f"http://testserver{path}", json={"model": name, **body}).json() for name in ("demo", "other")]
    assert counted[0]["input_tokens"] > counted[1]["input_tokens"] + 50
