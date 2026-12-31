"""Replace the real model behind a name, with real small servers in the place of the engines (MLX-223)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from django.urls import reverse
from django.utils import timezone

from orchestrator import model_replacement, replacement_choice, server_manager
from orchestrator.gateway.router import GatewayRouteError
from orchestrator.gateway.selectors import list_running_gateway_models, resolve_gateway_target
from orchestrator.instance_health import why_no_answer
from orchestrator.lifecycle_services import ensure_instance_ready
from orchestrator.models import BenchmarkRun, GroupModel, InferenceInstance, ModelPrice, ModelReplacement, PeopleGroup
from orchestrator.server_manager import restart_instance, stop_instance
from orchestrator.tests.company import free_port

pytestmark = [pytest.mark.ticket("MLX-223"), pytest.mark.django_db(transaction=True)]

SERVER = '''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
folder = Path(sys.argv[sys.argv.index("--model") + 1])
says = (folder / "says").read_text()
if says == "broken":
    sys.exit("ValueError: bad weights")
class Handler(BaseHTTPRequestHandler):
    def answer(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self.answer(200, {"status": "ok"})
    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "model" not in asked:
            self.answer(422, {"detail": "Field required"})
        elif says == "mute":  # As mlx-vlm does: it loads the model at the first question.
            self.answer(400, {"detail": "Failed to load model"})
        else:
            self.answer(200, {"says": says})
    def log_message(self, *_args):
        pass
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
'''
KEPT = {
    "model_id": "acme-large", "gateway_aliases": ["acme-l"], "ops": {"lifecycle_mode": "manual"}, "protection": ["personal"],
    "specialized": [{"name": "acme-lawyer", "system_prompt": "You know the law.", "reasoning": "on"}],
}


@pytest.fixture(autouse=True)
def _small_servers(settings, tmp_path, monkeypatch):
    settings.MODELS_DIR = str(tmp_path / "models")
    script = tmp_path / "server.py"
    script.write_text(SERVER)

    def command(model_path, port, *_args):
        return [sys.executable, str(script), "orchestrator.mlx_launcher", "--port", str(port), "--model", model_path]

    def now(handoff, work, **_options) -> None:
        with handoff.held_by_current_thread():
            work()
        handoff.release()

    def is_alive(pid: int) -> bool:
        """These servers are children of the test: they stay until somebody reads how they ended."""
        try:
            return os.waitpid(pid, os.WNOHANG) == (0, 0)
        except ChildProcessError:
            return False

    monkeypatch.setattr("orchestrator.server_manager._is_process_alive", is_alive)
    monkeypatch.setattr("orchestrator.server_manager.get_free_port", free_port)
    monkeypatch.setattr("orchestrator.server_manager._build_launch_command", command)
    monkeypatch.setattr("orchestrator.server_manager._prepare_model_for_launch", lambda *_args: None)
    monkeypatch.setattr("orchestrator.server_manager._READY_POLL_SECONDS", 0.05)
    monkeypatch.setattr(model_replacement, "run_with_handoff", now)
    monkeypatch.setattr(model_replacement, "eviction_grace_seconds", lambda: 0.05)
    monkeypatch.setattr(model_replacement, "_POLL_SECONDS", 0.02)
    has_room(monkeypatch, True)
    yield
    for instance in InferenceInstance.every.all():
        stop_instance(instance)


def has_room(monkeypatch, there_is: bool) -> None:
    monkeypatch.setattr(model_replacement, "host_available_bytes", lambda: 10**15 if there_is else 0)


@pytest.fixture
def model(settings):
    """A model on the disk."""

    def make(name: str, says: str = "", **config) -> str:
        folder = Path(settings.MODELS_DIR) / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({"model_type": "qwen3", **config}))
        (folder / "model.safetensors").write_bytes(b"x")
        (folder / "says").write_text(says or name)
        return name

    return make


@pytest.fixture
def server(model) -> InferenceInstance:
    """A running model with everything that belongs to its names."""
    model("Former")
    instance = InferenceInstance.objects.create(
        model_name="Former", port=free_port(), status="STOPPED",
        server_config={**KEPT, "max_tokens": 77, "advanced": {"temp": 0.3}},
    )
    return restart_instance(instance)


def ask(name: str = "acme-large") -> str:
    """What the server behind this name says."""
    target = resolve_gateway_target(name)
    return httpx.post(f"http://127.0.0.1:{target.port}/v1/chat/completions", json={"model": name}).json()["says"]


def replace(instance: InferenceInstance, name: str) -> ModelReplacement:
    model_replacement.start_replacement(instance, replacement_choice.choose(instance, name))
    instance.refresh_from_db()
    return model_replacement.last_replacement(instance)


# --- The change ---


@pytest.mark.ac("MLX-223:AC2")
@pytest.mark.ac("MLX-223:AC10")
@pytest.mark.ac("MLX-223:AC11")
def test_the_names_and_all_that_belongs_to_them_stay(server, model, settings) -> None:
    group = PeopleGroup.objects.create(name="Clients")
    GroupModel.objects.create(group=group, name="acme-large")
    ModelPrice.objects.create(name="acme-large", read=2)
    run = BenchmarkRun.objects.create(target_type="INSTANCE", instance=server)
    before, port = {name: server.server_config[name] for name in KEPT}, server.port
    change = replace(server, model("New"))
    assert (change.state, change.problem) == ("DONE", "")
    assert (server.model_name, server.port, server.status) == ("New", port, "RUNNING")
    assert {name: server.server_config[name] for name in KEPT} == before
    assert "max_tokens" not in server.server_config
    assert [ask(name) for name in ("acme-large", "acme-l", "acme-lawyer")] == ["New"] * 3
    assert resolve_gateway_target("acme-large").port == port
    assert GroupModel.objects.count() == ModelPrice.objects.count() == 1
    assert (Path(settings.MODELS_DIR) / "Former").is_dir()
    run.refresh_from_db()
    assert (run.instance, run.model_id) == (None, "Former")
    assert not InferenceInstance.every.filter(stand_in_for__isnull=False).exists()


@pytest.mark.ac("MLX-223:AC5")
@pytest.mark.ac("MLX-223:AC8")
def test_somebody_answers_during_the_whole_change(server, model, monkeypatch) -> None:
    said, waits = [], []

    def asked_around(real):
        def around(*args, **options):
            said.append(ask())
            result = real(*args, **options)
            said.append(ask())
            return result

        return around

    model("New")
    with monkeypatch.context() as during:
        for name in ("_validated_model_path", "_wait_until_healthy", "_stop_instance_locked", "_mark_instance_running"):
            during.setattr(server_manager, name, asked_around(getattr(server_manager, name)))
        during.setattr(model_replacement, "_wait_until_quiet", lambda row: waits.append(row.model_name))
        assert replace(server, "New").state == "DONE"
    assert said[0] == "Former"
    assert said == sorted(said)  # Former, then New, and never back.
    assert waits == ["Former", "New"]  # Each one finishes its requests before it stops.


@pytest.mark.ac("MLX-223:AC8")
def test_the_requests_leave_the_second_server_before_it_stops(server, model, monkeypatch) -> None:
    """Otherwise a busy name would keep it for ever."""
    ports = []
    monkeypatch.setattr(
        model_replacement, "_wait_until_quiet", lambda row: ports.append((row.port, resolve_gateway_target("acme-large").port))
    )
    replace(server, model("New"))
    (former, second), (still_second, usual) = ports
    assert former == usual == server.port
    assert second == still_second != usual


@pytest.mark.ac("MLX-223:AC8")
def test_a_request_in_progress_is_waited_for(server, monkeypatch) -> None:
    """The gateway notes a request in progress again and again."""
    notes = []

    def sleep(_seconds) -> None:
        if len(notes) < 5:
            notes.append(timezone.now())
            InferenceInstance.objects.filter(pk=server.pk).update(last_used_at=notes[-1])
        time.sleep(0.02)

    monkeypatch.setattr(model_replacement, "time", SimpleNamespace(sleep=sleep, monotonic=time.monotonic))
    model_replacement._wait_until_quiet(server)
    assert len(notes) == 5
    assert (timezone.now() - notes[-1]).total_seconds() >= 0.05


@pytest.mark.ac("MLX-223:AC5")
def test_without_room_the_names_stop_for_a_moment(server, model, monkeypatch) -> None:
    has_room(monkeypatch, False)
    monkeypatch.setattr(model_replacement, "launch_stand_in", lambda *_args: pytest.fail("two models at once"))
    assert replace(server, model("New")).state == "DONE"
    assert ask() == "New"


@pytest.mark.ac("MLX-223:AC5")
def test_the_room_for_two_models(server, model, monkeypatch) -> None:
    sizes = {"Former": 10, "New": 30}
    monkeypatch.setattr(model_replacement, "estimate_instance_footprint_bytes", lambda name, *_args, **_options: sizes[name])
    choice = replacement_choice.choose(server, model("New"))
    for free, is_enough in ((29, False), (49, False), (50, True)):
        monkeypatch.setattr(model_replacement, "host_available_bytes", lambda free=free: free)
        assert model_replacement.keeps_answering(server, choice) is is_enough


@pytest.mark.ac("MLX-223:AC6")
@pytest.mark.parametrize("room", [True, False])
@pytest.mark.parametrize("says", ["broken", "mute"])
def test_the_former_model_comes_back(server, model, monkeypatch, client, admin_user, says, room) -> None:
    has_room(monkeypatch, room)
    before = server.server_config
    change = replace(server, model("New", says))
    assert change.state == "FAILED"
    assert ("did not answer: {\"detail\": \"Failed to load model\"}" if says == "mute" else "failed") in change.problem
    assert (server.model_name, server.server_config, server.status) == ("Former", before, "RUNNING")
    assert ask() == "Former"
    assert not InferenceInstance.every.filter(stand_in_for__isnull=False).exists()
    client.force_login(admin_user)
    assert "is back with all its settings" in client.get(reverse("replace_model", args=[server.pk])).content.decode()
    assert "could not be replaced by New" in client.get(reverse("servers")).content.decode()


@pytest.mark.ac("MLX-223:AC6")
@pytest.mark.parametrize("says", ["", "broken"])
def test_a_model_that_is_off_stays_off(server, model, says) -> None:
    stop_instance(server, desired_state="stopped")
    replace(server, model("New", says))
    assert (server.model_name, server.status, server.desired_state) == ("Former" if says else "New", "STOPPED", "stopped")


@pytest.mark.ac("MLX-223:AC7")
def test_the_way_back_brings_the_former_settings_and_the_names_of_today(server, model) -> None:
    done = replace(server, model("New"))
    server.server_config = {**server.server_config, "gateway_aliases": ["acme-xl"]}
    server.save()
    model_replacement.start_replacement(server, replacement_choice.go_back(server, done))
    server.refresh_from_db()
    assert (server.model_name, ask("acme-xl")) == ("Former", "Former")
    assert server.server_config["max_tokens"] == 77
    assert server.server_config["advanced"]["temp"] == 0.3
    assert server.server_config["gateway_aliases"] == ["acme-xl"]


@pytest.mark.ac("MLX-223:AC7")
def test_no_way_back_without_the_files(server, model, settings) -> None:
    done = replace(server, model("New"))
    (Path(settings.MODELS_DIR) / "Former" / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="no longer there"):
        replacement_choice.go_back(server, done)


# --- What the clients see ---


@pytest.mark.ac("MLX-223:AC9")
def test_the_clients_never_see_the_real_model(server, model, monkeypatch) -> None:
    lists = [json.dumps(list_running_gateway_models())]
    monkeypatch.setattr(
        model_replacement, "_wait_until_quiet", lambda _row: lists.append(json.dumps(list_running_gateway_models()))
    )
    replace(server, model("Secret-Qwen"))
    lists.append(json.dumps(list_running_gateway_models()))
    for text in lists:
        assert "Former" not in text and "Secret" not in text
        assert text.count('"id"') == 3
    identity = resolve_gateway_target("acme-large").identity
    assert identity.name == "acme-large"
    assert "Qwen" in identity.real


@pytest.mark.ac("MLX-223:AC9")
def test_a_request_that_waited_gets_the_new_model(server, model, monkeypatch) -> None:
    """A sleeping model wakes up with the settings of now, not with those read before the change."""
    config = {**server.server_config, "ops": {"lifecycle_mode": "on_demand"}}
    InferenceInstance.objects.filter(pk=server.pk).update(server_config=config)
    stop_instance(server, desired_state="stopped")
    model("New")
    real = InferenceInstance.refresh_from_db
    reads = []

    def change_after_first_read(self, *args, **options):
        real(self, *args, **options)
        reads.append(1)
        if len(reads) == 1:
            InferenceInstance.objects.filter(pk=self.pk).update(model_name="New")

    monkeypatch.setattr(InferenceInstance, "refresh_from_db", change_after_first_read)
    target = ensure_instance_ready("acme-large")
    assert httpx.post(f"http://127.0.0.1:{target.port}/", json={"model": "m"}).json()["says"] == "New"


# --- The choice ---


@pytest.mark.ac("MLX-223:AC4")
def test_only_the_models_of_the_same_kind(server, model, monkeypatch) -> None:
    model("Chat")
    model("Voice")
    model("Both")
    both = {"supports_multimodal": True, "supports_embedding": True}
    kinds = {"Chat": {"supports_multimodal": True}, "Both": both, "Voice": {"supports_tts": True}, "Former": {"supports_text": True}}
    monkeypatch.setattr(replacement_choice, "get_model_capabilities", kinds.__getitem__)
    assert sorted(replacement_choice.possible_models(server)) == ["Both", "Chat"]
    assert replacement_choice.choose(server, "Both").mode == "MULTIMODAL"
    with pytest.raises(ValueError, match="same kind"):
        replacement_choice.choose(server, "Voice")


@pytest.mark.ac("MLX-223:AC4")
@pytest.mark.parametrize(("mode", "own", "expected"), [
    ("EMBEDDING", {}, "must be indexed again"), ("TTS", {"voice_id": "nobody"}, "does not have the voice “nobody”"),
])
def test_what_to_know_about_the_other_kinds(model, monkeypatch, mode, own, expected) -> None:
    model("Other")
    capability = {"EMBEDDING": "supports_embedding", "TTS": "supports_tts"}[mode]
    monkeypatch.setattr(replacement_choice, "get_model_capabilities", lambda _name: {capability: True})
    instance = InferenceInstance(model_name="Before", port=11479, launch_mode=mode, server_config={"model_id": "v", **own})
    told = replacement_choice.warnings(instance, replacement_choice.choose(instance, "Other"))
    assert any(expected in text for text in told)


@pytest.mark.ac("MLX-223:AC3")
def test_what_the_new_model_can_no_longer_do(server, model, settings) -> None:
    template = "{% if tools %}{{ tools }}{% endif %}{% if enable_thinking %}<think>{% endif %}"
    (Path(settings.MODELS_DIR) / "Former" / "chat_template.jinja").write_text(template)
    model("New", max_position_embeddings=32768)
    (Path(settings.MODELS_DIR) / "New" / "chat_template.jinja").write_text("{{ messages }}")
    rows = {row["label"]: row for row in replacement_choice.differences(server, replacement_choice.choose(server, "New"))}
    assert rows["Uses tools"]["is_lost"] and rows["Can think before it answers"]["is_lost"]
    assert (rows["Reads images"]["after"], rows["Reads images"]["is_lost"]) == ("No", False)
    assert (rows["Longest answer (tokens)"]["before"], rows["Longest answer (tokens)"]["after"]) == ("77", "—")


@pytest.mark.ac("MLX-223:AC3")
def test_the_levels_of_the_specialized_models_and_the_code(server, model, monkeypatch) -> None:
    choice = replacement_choice.choose(server, model("New"))
    monkeypatch.setattr(replacement_choice, "reasoning_levels", lambda _name: ("low", "high"))
    monkeypatch.setattr(replacement_choice, "needs_model_code", lambda _name: True)
    levels, code = replacement_choice.warnings(server, choice)
    assert "acme-lawyer" in levels
    assert "Python code" in code


# --- The page ---


@pytest.mark.ac("MLX-223:AC1")
@pytest.mark.ac("MLX-223:AC3")
@pytest.mark.ac("MLX-223:AC10")
def test_from_the_page(server, model, client, admin_user) -> None:
    client.force_login(admin_user)
    address = reverse("replace_model", args=[server.pk])
    assert address in client.get(reverse("servers")).content.decode()
    assert "No other downloaded model" in client.get(address).content.decode()
    model("New")
    html = client.get(address, {"model": "New"}).content.decode()
    for text in ("The name acme-large, and acme-l", "acme-lawyer", "Longest answer", "your apps notice nothing", "check that they are still right"):
        assert text in html
    assert client.post(address, {"model": "New"}).status_code == 302
    html = client.get(address).content.decode()
    assert "Past changes" in html
    assert "Go back to Former…" in html
    assert "Go back to Former?" in client.get(address, {"back": 1}).content.decode().replace("\n", " ")
    client.post(address, {"back": 1})
    server.refresh_from_db()
    assert server.model_name == "Former"


@pytest.mark.ac("MLX-223:AC1")
def test_what_the_page_refuses(server, client, admin_user) -> None:
    address = reverse("replace_model", args=[server.pk])
    assert client.post(address, {"model": "New"}).status_code == 302
    client.force_login(admin_user)
    assert "same kind" in client.post(address, {"model": "Nothing"}).content.decode()
    assert "did not replace another one" in client.post(address, {"back": "1"}).content.decode()
    assert not ModelReplacement.objects.exists()


def test_a_second_server_that_does_not_stop_changes_nothing(server, model, monkeypatch) -> None:
    states = []

    def refuse(_row) -> None:
        states.append(model_replacement.last_replacement(server).state)
        raise RuntimeError("it stays")

    monkeypatch.setattr(model_replacement, "delete_instance", refuse)
    assert replace(server, model("New")).state == "DONE"
    assert states == ["WORKING"]  # The page does not offer another change before the end.


def test_only_one_change_at_a_time(server, model, monkeypatch) -> None:
    from orchestrator.instance_locks import InstanceSlotBusy, SlotLockHandoff

    choice = replacement_choice.choose(server, model("New"))
    monkeypatch.setattr(model_replacement, "USER_ACTION_SLOT_WAIT_SECONDS", 0)
    other = SlotLockHandoff(server.port)
    with pytest.raises(InstanceSlotBusy):
        model_replacement.start_replacement(server, choice)
    other.release()
    monkeypatch.setattr(ModelReplacement.objects, "create", lambda **_options: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        model_replacement.start_replacement(server, choice)
    SlotLockHandoff(server.port).release()


# --- After an interruption ---


@pytest.mark.ac("MLX-223:AC6")
@pytest.mark.parametrize(("now", "state"), [("Former", "FAILED"), ("New", "DONE")])
def test_a_change_cut_by_the_end_of_nadir(server, now, state) -> None:
    InferenceInstance.objects.filter(pk=server.pk).update(model_name=now)
    InferenceInstance.every.create(model_name="New", port=11477, status="STOPPED", stand_in_for=server)
    change = ModelReplacement.objects.create(instance=server, new_model="New", former_model="Former")
    model_replacement.end_interrupted_replacements()
    change.refresh_from_db()
    assert change.state == state
    assert InferenceInstance.every.count() == 1


def test_a_stand_in_is_hidden_until_it_answers(server) -> None:
    config = {"model_id": "acme-large"}
    stand_in = InferenceInstance.every.create(
        model_name="New", port=11477, status="LOADING", stand_in_for=server, server_config=config)
    assert InferenceInstance.objects.count() == InferenceInstance.answering().count() == 1
    InferenceInstance.every.filter(pk=stand_in.pk).update(status="RUNNING")
    assert InferenceInstance.answering().count() == 2
    with pytest.raises(GatewayRouteError):
        resolve_gateway_target("New")



@pytest.mark.ac("MLX-223:AC5")
def test_a_model_that_cannot_be_asked_or_reached(server) -> None:
    port = free_port()  # Not the one of the running server.
    assert port != server.port
    assert why_no_answer(InferenceInstance(port=port, launch_mode="TTS")) == ""
    assert "did not answer (ConnectError)" in why_no_answer(InferenceInstance(port=port, model_name="New", server_config={}))
