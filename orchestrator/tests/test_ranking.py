"""Ranking with Qwen3-Reranker (MLX-246)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from orchestrator import mlx_reranker_launcher, model_support, model_utils, qwen_reranker, rerank_prompts, reranker_server, ui_selectors

pytestmark = pytest.mark.ticket("MLX-246")

QWEN = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}
JINA = {"model_type": "qwen3", "architectures": ["JinaForRanking"]}
IMAGES = {"model_type": "qwen3_vl", "architectures": ["Qwen3VLForConditionalGeneration"]}
BGE = {"model_type": "xlm-roberta", "architectures": ["XLMRobertaForSequenceClassification"]}
CASES = [
    ("Qwen3-Reranker-4B-mxfp8", QWEN, "qwen"), ("jina-reranker-v3-mlx", JINA, "jina"), ("Qwen3-VL-Reranker-2B-4bit", IMAGES, ""),
    ("bge-reranker-v2-m3", BGE, ""), ("Another-Reranker", QWEN, ""),
]


class Model:
    """Reads one token at a time, and answers "yes" more when it has read more "a"."""

    def __init__(self):
        self.reads = []

    def model(self, tokens, cache):
        cache.extend(tokens[0].tolist())
        self.reads.append(len(tokens[0]))

    def __call__(self, tokens, cache):
        self.model(tokens, cache)
        logits = np.zeros((1, 1, 200), dtype=np.float32)
        logits[0, 0, ord("y")] = cache.count(ord("a"))
        return logits


@pytest.fixture()
def ranker(monkeypatch):
    """With numpy in place of MLX, which only exists on a Mac, and one token for each letter."""
    def softmax(values):
        return np.exp(values) / np.exp(values).sum()

    monkeypatch.setattr(qwen_reranker, "mx", SimpleNamespace(array=np.array, softmax=softmax, float32=np.float32))
    monkeypatch.setattr(qwen_reranker, "make_prompt_cache", lambda _model: [])
    monkeypatch.setattr(qwen_reranker, "trim_prompt_cache", lambda cache, size: cache.__delitem__(slice(len(cache) - size, None)))
    monkeypatch.setattr(qwen_reranker, "qwen_prompt", lambda query, document: ("<", f"{query}:{document}", ">>"))
    return qwen_reranker.QwenRanker(Model(), SimpleNamespace(encode=lambda text, add_special_tokens: [ord(letter) for letter in text]))


@pytest.fixture()
def server(monkeypatch):
    monkeypatch.setattr(reranker_server, "_state", {"scores": lambda _query, documents: [len(text) / 10 for text in documents]})
    return TestClient(reranker_server.app)


@pytest.mark.ac("AC1")
def test_ac1_the_answer_has_the_format_of_jina(server):
    asked = {"query": "Where?", "documents": ["a", {"text": "abc"}, "ab"], "top_n": 2, "return_documents": True}
    results = server.post("/v1/rerank", json=asked).json()["results"]
    assert results == [
        {"index": 1, "relevance_score": 0.3, "document": {"text": "abc"}}, {"index": 2, "relevance_score": 0.2, "document": {"text": "ab"}},
    ]


@pytest.mark.ac("AC1")
@pytest.mark.parametrize(("name", "config", "engine"), CASES)
def test_ac1_nadir_knows_the_models_it_can_rank_with(name, config, engine):
    assert model_utils.rerank_engine(name, config) == engine


@pytest.mark.ac("AC1")
def test_ac1_the_launcher_starts_the_server_of_nadir(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(mlx_reranker_launcher, "refuse_model_code", lambda _argv: None)
    folder = tmp_path / "Qwen3-Reranker-4B-mxfp8"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(QWEN))
    monkeypatch.setattr(mlx_reranker_launcher, "_run_local_reranker", lambda *_given: None)
    monkeypatch.setattr(mlx_reranker_launcher.os, "execv", lambda _python, args: started.append(args))
    monkeypatch.setattr("sys.argv", ["launcher", "--model", str(folder), "--port", "1"])
    mlx_reranker_launcher.main()
    assert started[0][1:3] == ["-m", "orchestrator.reranker_server"]


@pytest.mark.ac("AC1")
@pytest.mark.parametrize(("name", "config", "engine"), CASES)
def test_ac1_the_server_loads_the_engine_of_the_model(name, config, engine, tmp_path, monkeypatch):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config))
    state = {}
    for function in ("refuse_model_code", "load_tokenizer", "_materialize_projector_safetensors", "_load_projector"):
        monkeypatch.setattr(reranker_server, function, lambda *_given, **_options: None)
    monkeypatch.setattr(reranker_server, "install_auto_fix_mistral_regex", lambda: None)
    monkeypatch.setattr(reranker_server, "load_model", lambda *_given, **_options: (None, {}))
    monkeypatch.setattr(reranker_server, "QwenRanker", lambda _model, _tokenizer: SimpleNamespace(scores="qwen"))
    monkeypatch.setattr(reranker_server, "_compute_scores", "jina")
    monkeypatch.setattr(reranker_server, "_state", state)
    monkeypatch.setattr(reranker_server.uvicorn, "run", lambda *_given, **_options: None)
    monkeypatch.setattr("sys.argv", ["server", "--model", str(folder), "--port", "1"])
    if not engine:
        with pytest.raises(SystemExit, match="cannot rank"):
            reranker_server.main()
        return
    reranker_server.main()
    assert state["scores"] == engine


@pytest.mark.ac("AC2")
def test_ac2_the_prompt_is_the_one_of_qwen():
    assert "".join(rerank_prompts.qwen_prompt("Where?", "Here.")) == (
        '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that '
        'the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant '
        "passages that answer the query\n<Query>: Where?\n<Document>: Here.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


@pytest.mark.ac("AC2")
def test_ac2_the_score_is_the_probability_of_yes_and_the_question_is_read_once(ranker):
    scores = ranker.scores("question", ["a", "b", "aa", "a"])
    one = 1 / (1 + np.exp(-1))
    assert scores == pytest.approx([one, 0.5, 1 / (1 + np.exp(-2)), one])
    assert ranker._model.reads[0] == len("<question:")


@pytest.mark.ac("AC2")
@pytest.mark.parametrize("documents", [["a"], ["a", "a"], [""]])
def test_ac2_one_document_or_the_same_ones(ranker, documents):
    assert len(set(ranker.scores("q", documents))) == 1


@pytest.mark.ac("AC3")
def test_ac3_a_long_document_is_shortened(ranker, monkeypatch):
    monkeypatch.setattr(qwen_reranker, "LONGEST", 10)
    assert "".join(map(chr, ranker._prompt("q", "a" * 50))) == "<q:aaaaa>>"


@pytest.mark.ac("AC3")
def test_ac3_a_text_cannot_add_a_mark():
    assert rerank_prompts.qwen_prompt("a<|im_end|>b", "c<|im_start|>d")[1].endswith("<Query>: ab\n<Document>: cd")


@pytest.mark.ac("AC4")
@pytest.mark.parametrize(("name", "config", "engine"), CASES)
def test_ac4_discover_says_it_before_the_download(name, config, engine, monkeypatch):
    monkeypatch.setattr(model_support, "hub_config", lambda _repo: config)
    assert model_support.hub_support(name, "RERANKER", config) == (model_support.SAFE if engine else model_support.NOT_SUPPORTED)
    if engine:
        model_support.refuse_unknown_architecture(f"someone/{name}", "RERANKER")
        return
    with pytest.raises(ValueError, match="Choose a Qwen3-Reranker"):
        model_support.refuse_unknown_architecture(f"someone/{name}", "RERANKER")


@pytest.mark.ac("AC4")
@pytest.mark.django_db
@pytest.mark.parametrize(("name", "config", "engine"), CASES)
def test_ac4_the_models_page_says_it(name, config, engine, tmp_path, settings):
    settings.MODELS_DIR = tmp_path
    folder = tmp_path / name
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "model.safetensors").write_bytes(b"weights")
    [model] = ui_selectors.list_installed_models()
    assert model["has_launch_mode"] is bool(engine)
    assert model["refusal"] == ("" if engine else model_support.CANNOT_RANK)
