"""Step 2.3: retrieval metrics.

A retrieved chunk is *relevant* if it contains one of the question's gold
evidence strings, ignoring case and whitespace. We match on evidence text,
not chunk ids, so the benchmark still works after you change the chunker.

- recall@k: 1 if a relevant chunk is in the top k, else 0 (averaged = hit rate)
- reciprocal rank@k: 1 / rank of the first relevant chunk, 0 if not in top k.
  Averaged over questions this is MRR. It rewards putting the answer FIRST.

Run `pytest -q tests/test_retrieval.py -k metrics` to check your work.
"""

from __future__ import annotations

import re

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Collapse all whitespace runs to one space, casefold, strip."""
    raise NotImplementedError


def is_relevant(chunk_text: str, evidence: list[str]) -> bool:
    """True if any normalized evidence string is inside the normalized chunk text."""
    raise NotImplementedError


def first_relevant_rank(retrieved_texts: list[str], evidence: list[str]) -> int | None:
    """1-based rank of the first relevant text, or None if there isn't one."""
    raise NotImplementedError


def recall_at_k(rank: int | None, k: int) -> float:
    raise NotImplementedError


def reciprocal_rank(rank: int | None, k: int) -> float:
    raise NotImplementedError
