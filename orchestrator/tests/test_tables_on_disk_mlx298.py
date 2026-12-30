"""MLX-298: the large tables of a model stay on the disk when the memory is short, or when the user chooses it."""

import json
import struct
import types

import numpy as np
import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from orchestrator import disk_tables, instance_changes, instance_eviction, memory_choice, server_manager, tables_on_disk
from orchestrator.disk_tables import Tables, tables_of
from orchestrator.instance_eviction import NotEnoughMemory, ensure_headroom_for_load
from orchestrator.memory_choice import AUTOMATIC, ECONOMY, PERFORMANCE, memory_choice as choice_of, with_memory_choice
from orchestrator.memory_pressure import estimate_instance_footprint
from orchestrator.models import InferenceInstance

pytestmark = [pytest.mark.ticket("MLX-298"), pytest.mark.django_db]

GB = 1024**3
ROWS, DIMS, PARTS = 40, 160, 3
_BYTES = {"U32": 4, "BF16": 2, "F16": 2, "U8": 1}
_WORDS = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shards."


def write_model(folder, tensors, *, index=True):
    """A model whose files have these tensors: name -> (type, array)."""
    folder.mkdir(parents=True, exist_ok=True)
    header, data = {}, b""
    for name, (dtype, values) in tensors.items():
        raw = values.tobytes()
        header[name] = {"dtype": dtype, "shape": list(values.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps({"__metadata__": {}, **header}).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)
    if index:
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")}))
    return folder


def words(scales="BF16"):
    """A table in three parts, compressed in 4 bits, and one more tensor that is not a table."""
    random = np.random.default_rng(1)
    found = {"model.norm.weight": ("BF16", np.zeros(8, "<u2"))}
    for part in range(PARTS):
        found[f"{_WORDS}{part}.weight"] = ("U32", random.integers(0, 2**32, (ROWS, DIMS // 8), dtype="<u4"))
        for kind in ("scales", "biases"):  # Between 1 and 2 in bfloat16.
            found[f"{_WORDS}{part}.{kind}"] = (scales, random.integers(0x3F80, 0x4000, (ROWS, DIMS // 32), dtype="<u2"))
    return found


WORDS_SIZE = PARTS * ROWS * (DIMS // 2 + 2 * 2 * DIMS // 32)


# --- Where the tables are ---


@pytest.mark.ac("MLX-298:AC1")
@pytest.mark.parametrize("index", [True, False])
def test_the_tables_are_found_without_a_copy_of_the_model(tmp_path, index):
    assert tables_of(write_model(tmp_path / "m", words(), index=index)) == Tables(can_move=WORDS_SIZE)


@pytest.mark.ac("MLX-298:AC5")
def test_what_the_engine_never_loads_is_not_a_choice(tmp_path):
    plain = np.zeros((4, 8), "<u2")
    assert tables_of(write_model(tmp_path / "q", {f"{_WORDS}0.weight": ("BF16", plain)})) == Tables(always_on_disk=64)
    deepseek = {"model.layers.1.engram.embed.weight": ("U32", np.zeros((4, 8), "<u4"))}
    assert tables_of(write_model(tmp_path / "d", deepseek)) == Tables(always_on_disk=128)
    assert tables_of(write_model(tmp_path / "other", words(scales="U8"))) == Tables()


def test_a_folder_that_cannot_be_read_has_no_table(tmp_path):
    assert tables_of(tmp_path / "none") == Tables()
    (tmp_path / "model.safetensors").write_bytes(b"broken")
    assert tables_of(tmp_path) == Tables()


# --- Their lines ---


@pytest.fixture
def lines(tmp_path):
    folder = write_model(tmp_path / "m", words())
    found = disk_tables.tensors_of(folder)
    return tables_on_disk.LinesOnDisk(
        [tuple(found[f"{_WORDS}{part}.{kind}"] for kind in ("weight", "scales", "biases")) for part in range(PARTS)], DIMS)


@pytest.mark.ac("MLX-298:AC2")
def test_the_lines_are_those_of_the_file(lines):
    wanted = [0, 39, 40, 41, 80, 119, *range(50, 75)]
    tensors = words()
    for read, kind in zip(lines._read(wanted), ("weight", "scales", "biases"), strict=True):
        whole = np.concatenate([tensors[f"{_WORDS}{part}.{kind}"][1] for part in range(PARTS)])
        assert bytes(read) == whole[wanted].tobytes()


def test_a_line_outside_the_table_is_refused(lines):
    for wrong in (-1, PARTS * ROWS):
        with pytest.raises(IndexError):
            lines(np.array([[0, wrong]]))


def test_a_file_that_lost_its_end_is_an_error(lines, tmp_path):
    file = tmp_path / "m" / "model.safetensors"
    file.write_bytes(file.read_bytes()[:600])
    with pytest.raises(OSError, match="shorter than expected"):
        lines._read([119])


@pytest.mark.ac("MLX-298:AC2")
def test_the_numbers_are_those_of_the_table_in_memory(lines):
    mx = pytest.importorskip("mlx.core")
    if not isinstance(mx.array, type):
        pytest.skip("mlx is replaced")
    tensors = words()
    weight, scales, biases = (
        mx.array(np.concatenate([tensors[f"{_WORDS}{part}.{kind}"][1] for part in range(PARTS)])) for kind in ("weight", "scales", "biases"))
    whole = mx.dequantize(weight, scales.view(mx.bfloat16), biases.view(mx.bfloat16), group_size=32, bits=4)
    asked = mx.array([[5, 119, 5], [77, 0, 40]])
    found = lines(asked)
    assert found.shape == (2, 3, DIMS) and mx.array_equal(found, whole[asked])


# --- In the engine ---


@pytest.fixture
def loader(tmp_path, monkeypatch):
    """What mlx-vlm gives when it loads a model with these tables in its layer 1."""
    folder = write_model(tmp_path / "m", words())
    runtime = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards."
    table = types.SimpleNamespace(shards=[None] * PARTS, dims=DIMS)
    words_of = types.SimpleNamespace(ngram_embedding=table)
    layers = [types.SimpleNamespace(), types.SimpleNamespace(ple=types.SimpleNamespace(ple_embedding=words_of))]
    engine = types.SimpleNamespace(
        words=words_of, table=table, calls=[],
        model=types.SimpleNamespace(config=types.SimpleNamespace(model_path=str(folder)), language_model=types.SimpleNamespace(layers=layers)),
        weights={name.replace(_WORDS, runtime): name for name in words()},
        sources={f"{runtime}{part}.weight": (f"{_WORDS}{part}.weight", 0) for part in range(PARTS)},
    )
    engine.storage = types.SimpleNamespace(offload_ngram_embeddings=lambda *given: engine.calls.append(given))
    monkeypatch.setattr(tables_on_disk.importlib, "import_module", lambda _name: engine.storage)
    return engine


@pytest.mark.ac("MLX-298:AC1")
def test_in_economy_the_tables_are_not_loaded(loader, monkeypatch):
    monkeypatch.setenv(disk_tables.ENV, "1")
    tables_on_disk.install_in_mlx_vlm()
    loader.storage.offload_ngram_embeddings(loader.model, loader.weights, loader.sources)
    assert len(loader.calls) == 1 and list(loader.weights) == ["model.norm.weight"]
    assert isinstance(loader.words.ngram_embedding, tables_on_disk.LinesOnDisk)


@pytest.mark.ac("MLX-298:AC4")
def test_in_performance_the_engine_is_not_changed(loader, monkeypatch):
    monkeypatch.setenv(disk_tables.ENV, "0")
    ordinary = loader.storage.offload_ngram_embeddings
    tables_on_disk.install_in_mlx_vlm()
    assert loader.storage.offload_ngram_embeddings is ordinary and loader.words.ngram_embedding is loader.table


# --- The start of a model ---


class Mac:
    """The sizes in GB of a Mac and its models. ``big``: 100, and 70 with its tables on the disk."""

    free, room, stops = 200, None, ()
    sizes = {"big": 100, "asleep": 40, "busy": 60, "huge": 300}

    def footprint(self, name, config=None, *, launch_mode=None):
        return self.sizes[name] * GB - memory_choice.bytes_on_disk(name, config, launch_mode)


@pytest.fixture
def mac(monkeypatch):
    fake = Mac()
    fake.stops = []
    fake.naps = []

    def stop(victim):
        fake.stops.append(victim.model_name)
        fake.free += fake.sizes[victim.model_name]
        InferenceInstance.objects.filter(pk=victim.pk).update(status="STOPPED")
        return victim

    tables = lambda name, _mode: Tables(can_move=30 * GB if name == "big" else 0)  # noqa: E731
    monkeypatch.setattr(memory_choice, "model_tables", tables)
    monkeypatch.setattr(instance_eviction, "model_tables", tables)
    monkeypatch.setattr(instance_eviction, "estimate_instance_footprint_bytes", fake.footprint)
    monkeypatch.setattr(instance_eviction, "get_model_folder_size_bytes", lambda name: fake.sizes[name] * GB)
    monkeypatch.setattr(instance_eviction, "host_available_bytes", lambda: fake.free * GB)
    monkeypatch.setattr(instance_eviction, "memory_reserve_bytes", lambda: 0)
    monkeypatch.setattr(instance_eviction, "gpu_room_bytes", lambda **_except: fake.room and fake.room * GB)
    monkeypatch.setattr(instance_eviction, "_stop_planned_victim", stop)
    monkeypatch.setattr(instance_eviction.time, "sleep", fake.naps.append)
    monkeypatch.setenv("NADIR_LRU_EVICTION_ENABLED", "true")
    return fake


def server(name="big", *, choice=None, status="LOADING", lifecycle="always_on", port=11401):
    config = {"ops": {"lifecycle_mode": lifecycle}}
    return InferenceInstance.objects.create(
        model_name=name, port=port, status=status, launch_mode="MULTIMODAL",
        server_config=with_memory_choice(config, choice) if choice else config)


@pytest.mark.ac("MLX-298:AC8")
@pytest.mark.ac("MLX-298:AC4")
def test_step_1_everything_is_in_memory_when_there_is_room(mac):
    row = server()
    assert ensure_headroom_for_load(row) == 0
    row.refresh_from_db()
    assert row.economy == {} and mac.stops == []


@pytest.mark.ac("MLX-298:AC8")
def test_step_2_the_models_that_nobody_uses_stop_first(mac):
    server("asleep", status="RUNNING", lifecycle="on_demand", port=11402)
    server("busy", status="RUNNING", port=11403)
    InferenceInstance.objects.update(last_used_at="2026-01-01T00:00:00Z")
    mac.free = 65
    row = server()
    assert ensure_headroom_for_load(row) == 1
    assert row.economy == {} and mac.stops == ["asleep"]


@pytest.mark.ac("MLX-298:AC8")
def test_step_3_then_the_model_starts_in_economy(mac):
    mac.free = 80
    row = server()
    ensure_headroom_for_load(row)
    row.refresh_from_db()
    assert row.economy == {"missing": 20 * GB}


@pytest.mark.ac("MLX-298:AC8")
def test_step_3_counts_the_memory_that_macos_lets_the_models_use(mac):
    mac.room = 90
    row = server()
    ensure_headroom_for_load(row)
    assert row.economy == {"missing": 10 * GB}


@pytest.mark.ac("MLX-298:AC8")
@pytest.mark.ac("MLX-298:AC10")
def test_step_4_the_model_does_not_start_and_nadir_names_those_to_turn_off(mac):
    server("busy", status="RUNNING", port=11403)
    mac.free = 30
    with pytest.raises(NotEnoughMemory, match=r"big needs 70 GB, and 30 GB is free\. Turn off busy first\."):
        ensure_headroom_for_load(server())


@pytest.mark.ac("MLX-298:AC10")
def test_the_refusal_says_when_turning_off_the_others_is_not_enough(mac):
    mac.free = 30
    with pytest.raises(NotEnoughMemory, match="Close other apps, or choose a smaller model"):
        ensure_headroom_for_load(row := server("huge"))
    row.delete()
    server("busy", status="RUNNING", port=11403)
    with pytest.raises(NotEnoughMemory, match="Even without busy, it would not fit"):
        ensure_headroom_for_load(server("huge", port=11404))


@pytest.mark.ac("MLX-298:AC8")
def test_the_two_other_choices_are_followed(mac):
    row = server(choice=ECONOMY)
    ensure_headroom_for_load(row)
    assert row.economy == {"missing": 0}
    mac.free = 80
    with pytest.raises(NotEnoughMemory, match="Or choose Economy for it"):
        ensure_headroom_for_load(server(choice=PERFORMANCE, port=11404))


def test_nadir_waits_for_the_memory_of_a_model_that_has_just_stopped(mac, monkeypatch):
    mac.free = 40
    monkeypatch.setattr(instance_eviction.time, "sleep", lambda _seconds: setattr(mac, "free", 200))
    row = server()
    ensure_headroom_for_load(row)
    assert row.economy == {}


def test_a_model_shared_by_several_macs_is_not_refused(mac):
    mac.free = 1
    row = server("huge")
    row.shared = {"parts": [2, 2]}
    assert ensure_headroom_for_load(row) == 0


def test_a_mac_that_does_not_say_what_is_free_refuses_nothing(mac, monkeypatch):
    monkeypatch.setattr(instance_eviction, "host_available_bytes", lambda: None)
    monkeypatch.setattr(instance_eviction, "get_model_folder_size_bytes", lambda _name: 300 * GB)
    row = server()
    assert ensure_headroom_for_load(row) == 0 and row.economy == {}


@pytest.mark.ac("MLX-298:AC10")
def test_the_reason_is_in_the_log_and_not_in_the_message_to_the_apps(tmp_path, monkeypatch):
    def refuse(_row):
        raise NotEnoughMemory("Not enough memory: big needs 70 GB. Turn off secret first.")

    monkeypatch.setattr(instance_eviction, "ensure_headroom_for_load", refuse)
    with open(tmp_path / "log", "a", encoding="utf-8") as log, pytest.raises(RuntimeError) as failure:
        server_manager._spawn_instance_process(server(), None, log)
    assert str(failure.value) == "Server failed to start: Not enough memory."
    reason = server_manager.explain(tmp_path / "log")
    assert reason.kind == "memory" and "Turn off secret first." in reason.line


@pytest.mark.parametrize(("economy", "told"), [({}, "0"), ({"missing": 0}, "1")])
def test_the_engine_is_told_where_the_tables_are(monkeypatch, economy, told):
    started = {}
    monkeypatch.setattr(server_manager, "_build_launch_command", lambda *_given: ["engine"])
    monkeypatch.setattr(server_manager.subprocess, "Popen", lambda _command, **options: started.update(options))
    row = server()
    row.economy = economy
    plan = server_manager.InstanceLaunchPlan(row.pk, row.port, "/m", "MULTIMODAL", requested_model_name="big")
    server_manager._spawn_alone(row, plan, None)
    assert started["env"][disk_tables.ENV] == told


# --- What Nadir counts ---


@pytest.mark.ac("MLX-298:AC5")
def test_the_memory_of_the_mode_is_counted(monkeypatch):
    monkeypatch.setattr("orchestrator.memory_pressure.get_model_folder_size_bytes", lambda _name: 100 * GB)
    monkeypatch.setattr(memory_choice, "tables_of", lambda _folder: Tables(can_move=30 * GB))

    def weights(config, mode="MULTIMODAL"):
        return round(estimate_instance_footprint("big", config, launch_mode=mode).weights_bytes / 1.15 / GB)

    assert (weights({}), weights(with_memory_choice({}, PERFORMANCE)), weights({}, "TEXT")) == (70, 100, 100)
    row = server(status="RUNNING")
    assert weights(memory_choice.as_it_runs(row)) == 100
    row.economy = {"missing": GB}
    assert weights(memory_choice.as_it_runs(row)) == 70
    row.status, row.economy = "STOPPED", {}
    assert weights(memory_choice.as_it_runs(row)) == 70


# --- The page ---


@pytest.fixture
def page(client, tmp_path, settings, monkeypatch):
    settings.MODELS_DIR = tmp_path
    write_model(tmp_path / "big", words())
    write_model(tmp_path / "other", {"model.norm.weight": ("BF16", np.zeros(8, "<u2"))})
    monkeypatch.setattr("orchestrator.views.refresh_instance_health", lambda _row: None)
    client.force_login(get_user_model().objects.create_superuser("boss"))
    return client


@pytest.mark.ac("MLX-298:AC7")
def test_the_page_offers_the_three_choices_only_for_these_models(page):
    server("other", status="STOPPED", port=11402)
    assert "It runs in Economy" not in page.get(reverse("servers")).content.decode()
    assert 'name="memory"' not in page.get(reverse("servers")).content.decode()
    server(status="STOPPED")
    shown = page.get(reverse("servers")).content.decode()
    assert shown.count('name="memory"') == 3 and 'value="automatic" checked' in shown
    assert shown.count("Needs about") == 2 and "more slowly" in shown


@pytest.mark.ac("MLX-298:AC9")
def test_the_page_says_when_the_rule_chose_economy(page):
    row = server(status="RUNNING")
    row.economy = {"missing": 12 * GB}
    row.save()
    assert "It runs in Economy now: 12.0 GB of memory was missing" in page.get(reverse("servers")).content.decode()
    InferenceInstance.objects.update(economy={"missing": 0})
    assert "It runs in Economy" not in page.get(reverse("servers")).content.decode()


@pytest.mark.ac("MLX-298:AC7")
@pytest.mark.parametrize(("status", "restarts"), [("STOPPED", False), ("RUNNING", True)])
def test_a_change_restarts_only_a_model_that_runs(page, monkeypatch, status, restarts):
    asked = []
    monkeypatch.setattr(instance_changes, "change_options", lambda _row, **options: asked.append(options))
    page.post(reverse("memory", args=[server(status=status).pk]), {"memory": ECONOMY})
    assert choice_of(asked[0]["server_config"]) == ECONOMY and asked[0]["restart"] is restarts
    page.post(reverse("memory", args=[InferenceInstance.objects.get().pk]), {"memory": "unknown"})
    assert len(asked) == 1


def test_the_other_options_keep_the_choice():
    before = with_memory_choice({}, ECONOMY)
    assert choice_of(memory_choice.keep_memory_choice({"ops": {}}, before)) == ECONOMY
    assert memory_choice.keep_memory_choice({"ops": {}}, {}) == {"ops": {}}
    assert choice_of(memory_choice.keep_memory_choice(with_memory_choice({}, PERFORMANCE), before)) == PERFORMANCE
    assert choice_of({"ops": {"memory": "wrong"}}) == AUTOMATIC
