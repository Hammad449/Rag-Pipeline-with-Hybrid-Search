"""Step 2.1: BM25 keyword search, written from scratch.

BM25 scores a chunk for a query by adding up, for each query word:

    idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_len))

- idf: rare words ("RSU") matter more than common ones ("team").
    idf(word) = log(1 + (N - n + 0.5) / (n + 0.5)),  N = number of chunks, n = chunks containing word
- tf: how many times the word appears in this chunk (diminishing returns via k1).
- length normalization (b): a word in a short chunk is stronger evidence than in a long one.

Run `pytest -q tests/test_retrieval.py -k bm25` to check your work.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset("""
a an and are as at be by can do does for from has have how i if in is it its my of on or
our should so that the their them then there these they this to was we what when where
which who why will with you your
""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase, split into words with TOKEN_RE, drop STOPWORDS.

    "How do I submit THE receipts?" -> ["submit", "receipts"]
    """
    raise NotImplementedError


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, texts: list[str]) -> "BM25":
        """Build the index. Set these attributes, then `return self`:

        self.n_docs   number of texts
        self.doc_len  np.array of token counts per text (float32)
        self.avg_len  mean of doc_len
        self.postings dict: word -> list of (text index, term frequency)   <- an "inverted index"
        self.idf      dict: word -> idf (formula at the top of the file)

        Hint: Counter(tokenize(text)) gives {word: count} for one text.
        """
        raise NotImplementedError

    def scores(self, query: str) -> np.ndarray:
        """Return one BM25 score per text (np.zeros(self.n_docs) to start).

        For each UNIQUE query word, loop over its postings and add the formula's
        value to scores[i]. Texts without any query word stay at 0.
        Why the inverted index? We only touch texts that contain the word,
        not all 5,550 chunks.
        """
        raise NotImplementedError

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Top-k (index, score) pairs, best first, leaving out scores of 0.

        Hint: np.argsort(-scores) sorts indices from highest to lowest score.
        """
        raise NotImplementedError
