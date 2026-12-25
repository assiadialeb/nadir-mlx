"""An assistant manages the specialized models, without reading their instructions (MLX-198)."""

from __future__ import annotations

import json

import pytest
from asgiref.sync import async_to_sync

from orchestrator import playground_tools
from orchestrator.mcp import options
from orchestrator.mcp.server import mcp
from orchestrator.models import InferenceInstance
from orchestrator.server_config_schema import validate_and_normalize_server_config

pytestmark = [pytest.mark.ticket("MLX-198"), pytest.mark.django_db]

SECRET = "Only talk about books."
SET, REMOVE, LIST = "nadir_specialized_set", "nadir_specialized_remove", "nadir_specialized_list"


@pytest.fixture(autouse=True)
def allowed(monkeypatch, settings, tmp_path) -> None:
    settings.MODELS_DIR = str(tmp_path)
    monkeypatch.setenv(options.CAN_CHANGE_ENV, "true")


@pytest.fixture
def server() -> InferenceInstance:
    return make_server("TEXT", 11400, [{"name": "shop", "system_prompt": SECRET, "temperature": 0}])


def make_server(mode: str, port: int, specialized: list[dict]) -> InferenceInstance:
    config = validate_and_normalize_server_config(mode, {"model_id": f"m{port}", "specialized": specialized}, "Qwen")
    return InferenceInstance.objects.create(
        model_name="Qwen", port=port, status="RUNNING", launch_mode=mode, server_config=config)


def call(tool: str, server: InferenceInstance, **arguments) -> dict:
    content, _structured = async_to_sync(mcp.call_tool)(tool, {"instance_id": server.pk, **arguments})
    assert SECRET not in content[0].text  # AC2, for every answer of these tests.
    return json.loads(content[0].text)


def stored(server: InferenceInstance) -> list[dict]:
    server.refresh_from_db()
    return server.server_config.get("specialized", [])


@pytest.mark.ac("MLX-198:AC1")
@pytest.mark.ac("MLX-198:AC2")
def test_the_list_gives_the_settings_and_not_the_instructions(server) -> None:
    call(SET, server, name="quick", reasoning="off", max_tokens=50)
    data = call(LIST, server)["data"]
    assert data["specialized_models"] == [
        {"name": "shop", "skills": [], "has_instructions": True, "max_tokens": None, "reasoning": None, "temperature": 0},
        {"name": "quick", "skills": [], "has_instructions": False, "max_tokens": 50, "reasoning": "off", "temperature": None},
    ]
    assert data["reasoning_choices"] == ["off", "on"]
    assert data["changes_allowed"] is True


@pytest.mark.ac("MLX-198:AC2")
def test_the_other_tools_do_not_give_them_either(server) -> None:
    for tool in ("nadir_instance_get", "nadir_options_get"):
        assert call(tool, server)["error"] is None
    call("nadir_options_set", server, changes={"max_tokens": 9})
    assert stored(server)[0]["system_prompt"] == SECRET


@pytest.mark.ac("MLX-198:AC3")
def test_create_then_change_without_a_restart(server) -> None:
    assert call(SET, server, name="code", instructions="Write Python.", temperature=0.2)["error"] is None
    assert stored(server)[1] == {"name": "code", "system_prompt": "Write Python.", "temperature": 0.2}
    # What is not given stays, and the case of the name does not matter.
    call(SET, server, name="CODE", temperature=0.5)
    assert stored(server)[1] == {"name": "code", "system_prompt": "Write Python.", "temperature": 0.5}
    call(SET, server, name="code", instructions="Write Rust.", empty=["temperature"])
    assert stored(server)[1] == {"name": "code", "system_prompt": "Write Rust."}
    assert stored(server)[0]["system_prompt"] == SECRET
    assert server.status == "RUNNING"


@pytest.mark.ac("MLX-198:AC3")
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"name": "m11400", "instructions": "x"}, "already used"),
        ({"name": "taken", "instructions": "x"}, "already used"),
        ({"name": "two words", "instructions": "x"}, "may only contain"),
        ({"name": "empty"}, "write its instructions"),
        ({"name": "shop", "temperature": 9}, "temperature must be"),
        ({"name": "shop", "reasoning": "max"}, "choose from off, on"),
        ({"name": "shop", "empty": ["name"]}, "cannot be emptied"),
        ({"name": "shop", "empty": ["instructions", "temperature"]}, "write its instructions"),
    ],
)
def test_a_refused_change_changes_nothing(server, change, reason) -> None:
    make_server("TEXT", 11401, [{"name": "taken", "temperature": 1}])
    before = stored(server)
    assert reason in call(SET, server, **change)["error"]
    assert stored(server) == before


@pytest.mark.ac("MLX-198:AC3")
def test_a_model_that_does_not_chat_is_refused() -> None:
    server = make_server("EMBEDDING", 11402, [])
    assert "chats" in call(SET, server, name="a", instructions="x")["error"]


@pytest.mark.ac("MLX-198:AC4")
def test_remove_by_name(server) -> None:
    assert "no specialized model named 'other'" in call(REMOVE, server, name="other")["error"]
    assert call(REMOVE, server, name="Shop")["data"]["specialized_models"] == []
    assert stored(server) == []


@pytest.mark.ac("MLX-198:AC5")
def test_changes_need_the_permission(server, monkeypatch) -> None:
    monkeypatch.delenv(options.CAN_CHANGE_ENV)
    before = stored(server)
    assert "turned off" in call(SET, server, name="a", instructions="x")["error"]
    assert "turned off" in call(REMOVE, server, name="shop")["error"]
    assert stored(server) == before
    assert call(LIST, server)["data"]["changes_allowed"] is False
    names = set(playground_tools.usable_tools(["nadir"]))
    assert LIST in names
    assert not {SET, REMOVE} & names
    # The model can then tell the user where to allow it.
    assert "Let it change their options" in playground_tools.tools_notice(server, ["nadir"])


@pytest.mark.ac("MLX-198:AC5")
def test_the_playground_asks_first(server) -> None:
    usable = playground_tools.usable_tools(["nadir"])
    arguments = json.dumps({"instance_id": server.pk, "name": "shop"})

    def shown(name: str) -> dict:
        return playground_tools.describe_call({"id": "1", "function": {"name": name, "arguments": arguments}}, usable)

    for name in (SET, REMOVE):
        assert shown(name)["asks"] is True
        assert "former instructions are lost" in shown(name)["warning"]
    assert shown(LIST)["asks"] is False
    assert "Let it change" not in playground_tools.tools_notice(server, ["nadir"])
