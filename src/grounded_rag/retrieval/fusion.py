"""Step 2.2: Reciprocal Rank Fusion (RRF).

BM25 scores (0..30ish) and cosine similarities (0..1) aren't on the same
scale, so we can't add them. RRF only uses each item's *rank*:

    rrf(item) = sum over lists of  weight / (k + rank_in_that_list)      (rank starts at 1)

An item ranked high by both searches wins; an item ranked #1 by only one
search still does well. k = 60 comes from the original RRF paper.

Run `pytest -q tests/test_retrieval.py -k rrf` to check your work.
"""

from __future__ import annotations


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60,
                           weights: list[float] | None = None) -> list[tuple[int, float]]:
    """rankings: e.g. [[bm25 ids best-first], [vector ids best-first]]
    Return (id, fused score) pairs sorted best first.
    Hint: a dict id -> score, `enumerate(ranking, start=1)`, then sorted(..., key=...).
    """
    raise NotImplementedError
