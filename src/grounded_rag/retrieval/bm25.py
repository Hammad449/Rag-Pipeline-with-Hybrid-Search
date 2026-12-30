"""BM25 keyword search, written from scratch.

score(chunk, query) = sum over query words of
    idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_len))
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
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, texts: list[str]) -> "BM25":
        self.n_docs = len(texts)
        self.doc_len = np.zeros(self.n_docs, dtype=np.float32)
        # inverted index: word -> list of (text index, how many times it appears there)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            self.doc_len[i] = sum(counts.values())
            for word, tf in counts.items():
                self.postings[word].append((i, tf))
        self.avg_len = float(self.doc_len.mean()) if self.n_docs else 0.0
        # rare words get a high idf, common words a low one
        self.idf = {
            w: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for w, p in self.postings.items()
        }
        return self

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        # length normalization for every text at once (NumPy does the whole array)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avg_len)
        for word in set(tokenize(query)):
            for i, tf in self.postings.get(word, ()):
                scores[i] += self.idf[word] * tf * (self.k1 + 1) / (tf + norm[i])
        return scores

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]