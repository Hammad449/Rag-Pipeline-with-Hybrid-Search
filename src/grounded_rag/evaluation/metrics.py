"""Retrieval metrics.

A retrieved chunk is relevant if it contains one of the question's gold
evidence strings (ignoring case and whitespace).
"""

from __future__ import annotations

import re

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", text).casefold().strip()


def is_relevant(chunk_text: str, evidence: list[str]) -> bool:
    t = normalize(chunk_text)
    return any(normalize(e) in t for e in evidence)


def first_relevant_rank(retrieved_texts: list[str], evidence: list[str]) -> int | None:
    for rank, text in enumerate(retrieved_texts, start=1):
        if is_relevant(text, evidence):
            return rank
    return None


def recall_at_k(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(rank: int | None, k: int) -> float:
    return 1.0 / rank if rank is not None and rank <= k else 0.0