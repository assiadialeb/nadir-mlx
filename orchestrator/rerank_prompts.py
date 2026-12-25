"""What a ranking model reads: the question and the documents, in the words of its author."""

from __future__ import annotations

import re

QUERY_MARK = "<|rerank_token|>"
DOCUMENT_MARK = "<|embed_token|>"
_MARK = re.compile(r"<\|[^<>|]*\|>")

_JINA_SYSTEM = (
    "You are a search relevance expert who can determine a ranking of the passages based on how relevant they are to the query. "
    "If the query is a question, how relevant a passage is depends on how well it answers the question. "
    "If not, try to analyze the intent of the query and assess how well each passage satisfies the intent. "
    "If an instruction is provided, you should follow the instruction when determining the ranking."
)


def without_marks(text: str) -> str:
    """A text cannot close its document, nor open another one. Again until nothing is found: a mark can hide another one."""
    while True:
        text, found = _MARK.subn("", text)
        if not found:
            return text


def jina_prompt(query: str, documents: list[str]) -> str:
    """One text for all the documents: the model leaves the score of each one at its mark."""
    query = without_marks(query)
    passages = "\n".join(
        f'<passage id="{number}">\n{without_marks(document)}{DOCUMENT_MARK}\n</passage>' for number, document in enumerate(documents)
    )
    return (
        f"<|im_start|>system\n{_JINA_SYSTEM}<|im_end|>\n<|im_start|>user\n"
        f"I will provide you with {len(documents)} passages, each indicated by a numerical identifier. "
        f"Rank the passages based on their relevance to query: {query}\n"
        f"{passages}\n<query>\n{query}{QUERY_MARK}\n</query>"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
