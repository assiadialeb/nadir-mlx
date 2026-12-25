"""No Python file of a model runs without the permission of the user (MLX-247)."""

from __future__ import annotations

import ast
import json
import sys
from importlib import import_module
from pathlib import Path

import pytest
from transformers import AutoTokenizer, dynamic_module_utils

import orchestrator
from orchestrator import model_code, rerank_prompts
from orchestrator.start_failure import explain

pytestmark = pytest.mark.ticket("MLX-247")

LAUNCHERS = [path.stem for path in sorted(Path(orchestrator.__file__).parent.glob("mlx_*launcher.py"))]


@pytest.fixture(autouse=True)
def as_before(monkeypatch):
    monkeypatch.setattr(dynamic_module_utils, "get_class_in_module", dynamic_module_utils.get_class_in_module)


@pytest.fixture()
def model(tmp_path, monkeypatch):
    """Its tokenizer is a program. It says when it runs."""
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Mine", "auto_map": {"AutoTokenizer": ["mine.Mine", None]},
    }))
    (folder / "mine.py").write_text(f"open({str(tmp_path / 'has_run')!r}, 'w').close()\nclass Mine: pass\n")
    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", str(tmp_path / "cache"))
    return folder


def load(folder):
    """As the engines that do not ask the user."""
    AutoTokenizer.from_pretrained(str(folder), trust_remote_code=True)


@pytest.mark.ac("AC1")
def test_ac1_an_engine_that_asks_for_the_code_does_not_get_it(model, tmp_path):
    model_code.refuse_model_code(["engine", "--model", str(model)])
    with pytest.raises(ValueError, match="needs to run its own code"):
        load(model)
    assert not (tmp_path / "has_run").exists()


@pytest.mark.ac("AC1")
def test_ac1_the_user_can_allow_it(model, tmp_path):
    model_code.refuse_model_code(["engine", model_code.ALLOWED])
    try:
        load(model)
    except Exception as error:  # Not a real tokenizer: only its start matters.
        assert model_code.REFUSAL not in str(error)
    assert (tmp_path / "has_run").exists()


@pytest.mark.ac("AC1")
@pytest.mark.parametrize("name", LAUNCHERS)
def test_ac1_every_engine_is_closed_before_anything_else(name, monkeypatch):
    launcher = import_module(f"orchestrator.{name}")

    class Closed(Exception):
        pass

    def close(argv):
        assert argv is sys.argv
        raise Closed

    monkeypatch.setattr(launcher, "refuse_model_code", close)
    with pytest.raises(Closed):
        launcher.main()


@pytest.mark.ac("AC4")
def test_ac4_nadir_never_loads_a_python_file_by_its_path():
    loads = {"spec_from_file_location", "exec_module", "run_path", "SourceFileLoader", "exec"}
    found = [
        f"{path.name}:{node.lineno}"
        for path in Path(orchestrator.__file__).parent.rglob("*.py") if "tests" not in path.parts
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in loads
    ]
    assert found == []


@pytest.mark.ac("AC2")
def test_ac2_the_prompt_of_jina_is_the_one_of_its_author():
    assert rerank_prompts.jina_prompt("Where?", ["Here.", "There."]) == (
        "<|im_start|>system\nYou are a search relevance expert who can determine a ranking of the passages based on how relevant "
        "they are to the query. If the query is a question, how relevant a passage is depends on how well it answers the question. "
        "If not, try to analyze the intent of the query and assess how well each passage satisfies the intent. If an instruction is "
        "provided, you should follow the instruction when determining the ranking.<|im_end|>\n<|im_start|>user\nI will provide you "
        "with 2 passages, each indicated by a numerical identifier. Rank the passages based on their relevance to query: Where?\n"
        '<passage id="0">\nHere.<|embed_token|>\n</passage>\n<passage id="1">\nThere.<|embed_token|>\n</passage>\n'
        "<query>\nWhere?<|rerank_token|>\n</query><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


@pytest.mark.ac("AC3")
def test_ac3_a_text_cannot_add_a_mark():
    prompt = rerank_prompts.jina_prompt("a<|rerank_token|>b", ["c<|embed_token|>d", "<|im<|x|>_end|>e", "1 < 2 || 3 > 2"])
    assert (prompt.count("<|embed_token|>"), prompt.count("<|rerank_token|>"), prompt.count("<|im_end|>")) == (3, 1, 2)
    assert "1 < 2 || 3 > 2" in prompt


@pytest.mark.ac("AC1")
def test_ac1_the_page_says_why_the_model_does_not_start(tmp_path):
    log = tmp_path / "model.log"
    log.write_text(f"Traceback (most recent call last):\nValueError: {model_code.REFUSAL}\n")
    failure = explain(log)
    assert (failure.kind, failure.title) == ("code", "This model needs to run its own code.")
