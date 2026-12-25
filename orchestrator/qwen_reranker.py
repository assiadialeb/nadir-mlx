"""Ranking with Qwen3-Reranker: the score is the probability that the model answers "yes" (MLX-246)."""

from __future__ import annotations

from os.path import commonprefix
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from orchestrator.rerank_prompts import qwen_prompt

LONGEST = 8192  # The most tokens that Qwen gives to the model for one document.


class QwenRanker:
    def __init__(self, model: Any, tokenizer: Any) -> None:
        self._model, self._tokenizer = model, tokenizer
        self._answers = mx.array([self._tokens("no")[0], self._tokens("yes")[0]])

    def scores(self, query: str, documents: list[str]) -> list[float]:
        prompts = [self._prompt(query, document) for document in documents]
        # The question is the same for all the documents: it is read once.
        shared = min(len(commonprefix(prompts)), min(map(len, prompts)) - 2)
        cache = make_prompt_cache(self._model)
        self._model.model(mx.array([prompts[0][:shared]]), cache)
        return [self._score(prompt[shared:], cache) for prompt in prompts]

    def _score(self, tokens: list[int], cache: list[Any]) -> float:
        # Only the last token needs the whole vocabulary: a long document would fill the memory.
        self._model.model(mx.array([tokens[:-1]]), cache)
        logits = self._model(mx.array([tokens[-1:]]), cache)[0, -1]
        score = mx.softmax(logits[self._answers].astype(mx.float32))[1].item()
        trim_prompt_cache(cache, len(tokens))
        return score

    def _prompt(self, query: str, document: str) -> list[int]:
        start, asked, end = map(self._tokens, qwen_prompt(query, document))
        return start + asked[: LONGEST - len(start) - len(end)] + end

    def _tokens(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False)
