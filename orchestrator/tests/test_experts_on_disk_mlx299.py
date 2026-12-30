"""MLX-299: a model larger than the memory leaves a part of its experts on the disk, and only as many as needed."""

import json
import os
import sys
import types

import numpy as np
import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from orchestrator import (
    disk_tables,
    engine_fused,
    experts_on_disk,
    fused_expert_blocks,
    memory_choice,
    model_rows,
    server_manager,
)
from orchestrator.disk_tables import Tables, experts_of, tables_of
from orchestrator.instance_eviction import NotEnoughMemory, ensure_headroom_for_load
from orchestrator.memory_choice import ECONOMY, PERFORMANCE, bytes_on_disk, with_memory_choice
from orchestrator.models import InferenceInstance
from orchestrator.tests import numpy_engine
from orchestrator.tests.test_gpu_memory import _model
from orchestrator.tests.test_tables_on_disk_mlx298 import GB, mac, server, write_model  # noqa: F401

pytestmark = [pytest.mark.ticket("MLX-299"), pytest.mark.django_db]

EXPERTS, WIDTH, INNER = 8, 6, 4
_BLOCK = "language_model.model.layers.{}.mlp.switch_mlp.{}_proj.weight"
needs_gpu = pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("NADIR_CI_STUB_MLX", "").strip().lower() in ("1", "true", "yes", "on"),
    reason="needs the GPU of a Mac",
)


def experts(layers=2, dtype="F16"):
    """The experts of a small model, as they are in its files."""
    random = np.random.default_rng(3)
    shapes = {"gate": (EXPERTS, INNER, WIDTH), "up": (EXPERTS, INNER, WIDTH), "down": (EXPERTS, WIDTH, INNER)}
    return {
        _BLOCK.format(layer, part): (dtype, random.normal(size=shape).astype(np.float16))
        for layer in range(layers) for part, shape in shapes.items()
    }


SIZE = 2 * 3 * EXPERTS * INNER * WIDTH * 2


# --- Where the experts are ---


@pytest.mark.ac("MLX-299:AC4")
def test_half_of_the_experts_can_stay_on_the_disk_without_a_copy(tmp_path):
    drafter = {"mtp.layers.0.mlp.switch_mlp.up_proj.weight": ("F16", np.zeros((8, 2), "<f2"))}
    folder = write_model(tmp_path / "m", experts() | drafter)
    assert tables_of(folder) == Tables(experts=SIZE // 2)
    assert sorted(experts_of(folder)) == [0, 1]


def test_experts_in_another_form_stay_in_memory(tmp_path):
    odd = experts()
    del odd[_BLOCK.format(1, "up")]
    assert tables_of(write_model(tmp_path / "odd", odd)) == Tables()
    folder = write_model(tmp_path / "own", experts())
    (folder / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    assert tables_of(folder) == Tables()


# --- In the engine, with numpy in place of mlx ---


class Block(numpy_engine.Layer):
    """The experts of a layer, as mlx-vlm computes them."""

    def __call__(self, x, chosen):
        gate, up, down = (self[f"{part}_proj"]["weight"].astype(np.float64)[chosen] for part in ("gate", "up", "down"))
        inner = np.einsum("...ij,...j->...i", gate, x[..., None, :]) * np.einsum("...ij,...j->...i", up, x[..., None, :])
        return np.einsum("...ij,...j->...i", down, inner)

    def _combine(self, y, shares):
        return (y * shares[..., None]).sum(-2)


def block_of(tensors, layer):
    weights = {part: tensors[_BLOCK.format(layer, part)][1] for part in ("gate", "up", "down")}
    return Block({f"{part}_proj": numpy_engine.Layer(weight=weight) for part, weight in weights.items()})


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """A model of two layers: each one with its usual block, and the same with half of the experts on the disk."""
    numpy_engine.install(monkeypatch, experts_on_disk)
    tensors = experts()
    folder = write_model(tmp_path / "m", tensors)
    owners = [numpy_engine.Layer(switch_mlp=block_of(tensors, layer)) for layer in range(2)]
    drafter = numpy_engine.Layer(switch_mlp=None)
    modules = [(f"language_model.model.layers.{layer}.mlp", owner) for layer, owner in enumerate(owners)]
    model = types.SimpleNamespace(named_modules=lambda: [("", {}), *modules, ("mtp.layers.0.mlp", drafter)])
    usual = [block_of(tensors, layer) for layer in range(2)]
    return types.SimpleNamespace(folder=folder, model=model, owners=owners, usual=usual)


def ask(*experts_of_words):
    chosen = np.array([experts_of_words])
    return np.random.default_rng(len(experts_of_words)).normal(size=(1, len(experts_of_words), WIDTH)), chosen


@pytest.mark.ac("MLX-299:AC2")
def test_the_answers_are_those_of_the_model_all_in_memory(engine):
    experts_on_disk.leave_on_disk(engine.model, engine.folder, SIZE // 2)
    long_text = ask(*([a, (a + 3) % 8] for a in range(8)))
    texts = [ask([0, 1]), ask([5, 0]), ask([7, 6]), ask([1, 2]), long_text, ask([3, 4], [0, 3])]
    for layer, owner in enumerate(engine.owners):
        for x, chosen in texts:
            assert np.allclose(owner.switch_mlp(x, chosen), engine.usual[layer](x, chosen))
    x, chosen = texts[0]
    shares = np.array([[[0.25, 0.75]]])
    assert np.allclose(owner.switch_mlp(x, chosen, shares), engine.usual[1]._combine(engine.usual[1](x, chosen), shares))


@pytest.mark.ac("MLX-299:AC3")
def test_a_long_text_takes_no_more_memory(engine):
    experts_on_disk.leave_on_disk(engine.model, engine.folder, SIZE // 2)
    block = engine.owners[0].switch_mlp
    room = block.kept.gate_proj.weight
    block(*ask(*([a, (a + 1) % 8] for a in range(8))))
    assert block.kept.gate_proj.weight is room and room.shape == (EXPERTS // 2, INNER, WIDTH)


@pytest.fixture
def reads(engine, monkeypatch):
    """The experts read from the disk, call after call."""
    experts_on_disk.leave_on_disk(engine.model, engine.folder, SIZE // 2)
    seen, block = [], engine.owners[0].switch_mlp
    read = block._disk.read

    def read_and_note(wanted):
        seen.append(sorted({expert for _tensor, expert, _memory in wanted}))
        read(wanted)

    monkeypatch.setattr(block._disk, "read", read_and_note)
    return block, seen


@pytest.mark.ac("MLX-299:AC6")
def test_only_the_missing_experts_are_read_and_the_oldest_one_leaves(reads):
    block, seen = reads
    for chosen in ([0, 1], [2, 3], [1, 0], [4, 0], [2, 3]):
        block(*ask(chosen))
    assert seen == [[0, 1], [2, 3], [4], [2]] or seen == [[0, 1], [2, 3], [4], [3]]


@pytest.mark.ac("MLX-299:AC6")
def test_after_a_long_text_the_usual_experts_are_still_there(reads):
    block, seen = reads
    block(*ask([0, 1], [2, 3]))
    block(*ask(*([a, a] for a in range(8))))
    seen.clear()
    block(*ask([0, 1], [2, 3]))
    assert sum(map(len, seen)) <= 1


def test_a_file_that_lost_its_end_is_an_error(engine):
    experts_on_disk.leave_on_disk(engine.model, engine.folder, SIZE // 2)
    file = engine.folder / "model.safetensors"
    os.truncate(file, file.stat().st_size - SIZE // 2)
    with pytest.raises(OSError, match="shorter than expected"):
        engine.owners[1].switch_mlp(*ask([0, 7]))


def test_a_model_that_changes_its_experts_when_it_loads_does_not_start(engine):
    engine.owners[0].switch_mlp.gate_proj["weight"] = np.zeros((EXPERTS, INNER, WIDTH), np.float32)
    with pytest.raises(ValueError, match="cannot stay on the disk"):
        experts_on_disk.leave_on_disk(engine.model, engine.folder, SIZE // 2)


@pytest.mark.ac("MLX-299:AC5")
@pytest.mark.parametrize("told", [None, "0", str(SIZE // 2)])
def test_the_engine_changes_only_when_experts_stay_on_the_disk(engine, monkeypatch, told):
    monkeypatch.delenv(disk_tables.EXPERTS_ENV, raising=False)
    if told is not None:
        monkeypatch.setenv(disk_tables.EXPERTS_ENV, told)
    loaded = []
    utils = types.SimpleNamespace(evaluate_model=lambda model, *_more, **_named: loaded.append(model))
    ordinary = utils.evaluate_model
    monkeypatch.setattr(experts_on_disk.importlib, "import_module", lambda _name: utils)
    experts_on_disk.install_in_mlx_vlm(engine.folder)
    utils.evaluate_model(engine.model, None)
    assert loaded == [engine.model]
    is_on_disk = told not in (None, "0")
    assert (utils.evaluate_model is not ordinary) is is_on_disk
    assert isinstance(engine.owners[0].switch_mlp, experts_on_disk.ExpertsOnDisk) is is_on_disk


@pytest.mark.ac("MLX-299:AC2")
def test_the_check_of_several_tokens_goes_through_the_block_too(engine):
    """Qwen4 writes each token this way: it opened the block itself, and no answer came."""
    experts_on_disk.leave_on_disk(engine.model, engine.folder, SIZE // 2)

    class Verifier:
        def _switch_glu(self, switch_mlp, x, indices):
            return switch_mlp(x, indices)

    def refuse(*_given):
        raise AssertionError("the fast programs do not know the places")

    engine_fused._fuse_checked_experts(Verifier, refuse)
    x, chosen = ask([5, 0], [1, 2])
    assert np.allclose(Verifier()._switch_glu(engine.owners[0].switch_mlp, x, chosen), engine.usual[0](x, chosen))


@pytest.mark.ac("MLX-299:AC5")
def test_the_fast_programs_leave_these_blocks_to_the_engine():
    assert fused_expert_blocks.fused(numpy_engine.Layer(gate=None), np.zeros((1, 1, WIDTH))) is None


@needs_gpu
@pytest.mark.ac("MLX-299:AC2")
@pytest.mark.parametrize("family", ["qwen3_5_moe", "glm4_moe", "deepseek_v3", "minimax_m3_vl"])
def test_each_family_gets_the_numbers_of_its_engine(tmp_path, family):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_vlm.models.switch_layers import SwitchGLU

    from orchestrator.tests.tiny_models import tiny_model

    mx.random.seed(299)
    model = tiny_model("mlx_vlm", family)
    owner = next(owner for _, owner in model.named_modules() if isinstance(owner.get("switch_mlp"), SwitchGLU))
    usual = owner.switch_mlp
    asked = []
    for words in (1, 3, 60):
        x = mx.random.normal((1, words, usual.gate_proj.input_dims)).astype(mx.bfloat16)
        chosen = mx.argsort(mx.random.normal((1, words, 8)), axis=-1)[..., :2]
        asked.append((x, chosen, usual(x, chosen)))
    mx.eval(asked)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters())))
    experts_on_disk.leave_on_disk(model, tmp_path, tables_of(tmp_path).experts)
    assert owner.switch_mlp.kept is usual and usual.gate_proj.weight.shape[0] == 4
    for x, chosen, answer in asked:
        # A long text is computed in several times: 16-bit numbers are rounded to 0.4 %, more than once.
        limit = 0 if x.shape[1] < 60 else 0.015
        found = owner.switch_mlp(x, chosen)
        assert (mx.abs(found - answer).max() <= limit * mx.abs(answer).max()).item(), x.shape


# --- The start of a model: "big" takes 100 GB. 30 GB of tables and 20 GB of experts can stay on the disk ---


@pytest.fixture
def places(mac, monkeypatch):  # noqa: F811
    def set_(tables=30, experts=20):
        found = lambda name, _mode: Tables(tables * GB, 0, experts * GB) if name == "big" else Tables()  # noqa: E731
        monkeypatch.setattr(memory_choice, "model_tables", found)
        monkeypatch.setattr("orchestrator.instance_eviction.model_tables", found)
        return mac

    return set_


@pytest.mark.ac("MLX-299:AC7")
@pytest.mark.parametrize(("free", "economy"), [
    (100, {}), (75, {"missing": 25 * GB}), (70, {"missing": 30 * GB}),
    (62, {"missing": 38 * GB, "experts": 8 * GB}), (50, {"missing": 50 * GB, "experts": 20 * GB}),
])
def test_the_tables_first_then_only_the_experts_needed(places, free, economy):
    places().free = free
    row = server()
    ensure_headroom_for_load(row)
    row.refresh_from_db()
    assert row.economy == economy


@pytest.mark.ac("MLX-299:AC7")
def test_it_is_refused_only_after_both(places):
    places().free = 49
    with pytest.raises(NotEnoughMemory, match="big needs 50 GB, and 49 GB is free"):
        ensure_headroom_for_load(server())


@pytest.mark.ac("MLX-299:AC7")
def test_the_two_other_choices_are_followed(places):
    fake = places()
    fake.free = 65
    row = server(choice=ECONOMY)
    ensure_headroom_for_load(row)
    assert row.economy == {"missing": 0, "experts": 5 * GB}
    with pytest.raises(NotEnoughMemory, match="Or choose Economy for it"):
        ensure_headroom_for_load(server(choice=PERFORMANCE, port=11404))


@pytest.mark.ac("MLX-299:AC7")
def test_in_economy_the_other_models_are_not_stopped_for_the_experts(places):
    server("asleep", status="RUNNING", lifecycle="on_demand", port=11402)
    InferenceInstance.objects.update(last_used_at="2026-01-01T00:00:00Z")
    fake = places(tables=0)
    fake.free = 85
    economy, automatic = server(choice=ECONOMY), server(port=11404)
    ensure_headroom_for_load(economy)
    assert economy.economy == {"missing": 0, "experts": 15 * GB} and fake.stops == []
    ensure_headroom_for_load(automatic)
    assert automatic.economy == {} and fake.stops == ["asleep"]


def test_a_model_shared_by_several_macs_keeps_its_experts_in_memory(places):
    places(tables=0).free = 1
    row = server()
    row.shared = {"parts": [2, 2]}
    ensure_headroom_for_load(row)
    assert row.economy == {}


@pytest.mark.ac("MLX-299:AC3")
def test_what_is_counted_is_what_is_in_memory(places):
    places()
    row = server(status="RUNNING")
    row.economy = {"missing": 38 * GB, "experts": 8 * GB}
    assert bytes_on_disk("big", memory_choice.as_it_runs(row), "MULTIMODAL") == 38 * GB
    assert bytes_on_disk("big", {}, "MULTIMODAL") == 50 * GB
    assert bytes_on_disk("big", with_memory_choice({}, PERFORMANCE), "MULTIMODAL") == 0


@pytest.mark.parametrize(("economy", "told"), [({}, "0"), ({"missing": 5}, "0"), ({"missing": 5, "experts": 7}, "7")])
def test_the_engine_is_told_how_much_stays_on_the_disk(monkeypatch, economy, told):
    started = {}
    monkeypatch.setattr(server_manager, "_build_launch_command", lambda *_given: ["engine"])
    monkeypatch.setattr(server_manager.subprocess, "Popen", lambda _command, **options: started.update(options))
    row = server()
    row.economy = economy
    plan = server_manager.InstanceLaunchPlan(row.pk, row.port, "/m", "MULTIMODAL", requested_model_name="big")
    server_manager._spawn_alone(row, plan, None)
    assert started["env"][disk_tables.EXPERTS_ENV] == told


@pytest.mark.ac("MLX-299:AC8")
@pytest.mark.parametrize(("experts", "is_fast"), [(0, True), (7, False)])
def test_fast_generation_is_off_with_experts_on_the_disk(monkeypatch, experts, is_fast):
    asked = {}
    monkeypatch.setattr(server_manager, "_build_launch_command", lambda _path, _port, _mode, config, _name: asked.update(config))
    monkeypatch.setattr(server_manager.subprocess, "Popen", lambda _command, **_options: None)
    row = server()
    row.server_config = {"advanced": {"draft_kind": "mtp", "draft_model": "/m", "temp": 1}}
    row.economy = {"missing": 9, "experts": experts}
    plan = server_manager.InstanceLaunchPlan(row.pk, row.port, "/m", "MULTIMODAL", requested_model_name="big")
    server_manager._spawn_alone(row, plan, None)
    assert ("draft_kind" in asked["advanced"]) is is_fast and asked["advanced"]["temp"] == 1
    assert row.server_config["advanced"]["draft_kind"] == "mtp"


# --- The page ---


@pytest.fixture
def page(client, tmp_path, settings, monkeypatch):
    """A Mac where models can use 200 GB, and "big", that takes 160."""
    settings.MODELS_DIR = tmp_path
    write_model(tmp_path / "big", experts())

    def sizes(_name, config=None, **_mode):
        return (160 if memory_choice.memory_choice(config) == PERFORMANCE else 100) * GB

    monkeypatch.setattr(model_rows, "estimate_instance_footprint_bytes", sizes)
    monkeypatch.setattr("orchestrator.gpu_memory.estimate_instance_footprint_bytes", sizes)
    monkeypatch.setattr(model_rows, "gpu_limit_bytes", lambda: 200 * GB)
    monkeypatch.setattr(model_rows, "host_available_bytes", lambda: 120 * GB)
    monkeypatch.setattr("orchestrator.views.list_installed_models", lambda: [_model("big")])
    monkeypatch.setattr("orchestrator.views.refresh_instance_health", lambda _row: None)
    client.force_login(get_user_model().objects.create_superuser("boss"))
    return lambda: client.get(reverse("servers")).content.decode()


@pytest.mark.ac("MLX-299:AC4")
def test_the_page_says_before_the_start_that_it_will_be_slower(page, monkeypatch):
    server(status="STOPPED")
    shown = page()
    assert "It needs about 160 GB, and 120 GB is free now." in shown and "several times more slowly" in shown
    assert "Needs at least 100 GB" in shown
    monkeypatch.setattr(model_rows, "host_available_bytes", lambda: 170 * GB)
    assert "several times more slowly" not in page()


@pytest.mark.ac("MLX-299:AC4")
def test_in_performance_the_page_does_not_speak_of_the_disk(page):
    server(status="STOPPED", choice=PERFORMANCE)
    assert "several times more slowly" not in page()


def test_the_choice_is_not_shown_for_a_model_that_takes_little_room(page, monkeypatch):
    row = server(status="STOPPED")
    monkeypatch.setattr(model_rows, "gpu_limit_bytes", lambda: 400 * GB)
    assert 'name="memory"' not in page()
    row.server_config = with_memory_choice({}, ECONOMY)
    row.save()
    assert page().count('name="memory"') == 3


@pytest.mark.ac("MLX-299:AC4")
def test_the_page_says_how_much_is_read_from_the_disk(page):
    row = server(status="RUNNING")
    row.economy = {"missing": 45 * GB, "experts": 45 * GB}
    row.save()
    assert "45 GB of it is read from the disk when a word needs it" in page()
