"""Vector (semantic) search with a free local embedding model.

An embedding model turns text into a list of numbers (a vector) such that
texts with similar meaning get similar vectors, even with different words:
"parental leave" lands near "time off after having a baby".

We use fastembed (ONNX, no PyTorch) so it runs on a laptop CPU and on free
hosting. Vectors are L2-normalized, so cosine similarity is a dot product,
and with ~5k chunks a plain NumPy matrix is fast enough: no vector DB needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge models were trained to expect this instruction in front of short queries.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, query_prefix: str = BGE_QUERY_PREFIX):
        from fastembed import TextEmbedding  # imported lazily: slow to load

        self.model_name = model_name
        self.query_prefix = query_prefix
        self.model = TextEmbedding(model_name)

    def embed_passages(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return np.asarray(list(self.model.embed(texts, batch_size=batch_size)), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return np.asarray(next(iter(self.model.embed([self.query_prefix + query]))), dtype=np.float32)


class VectorIndex:
    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors  # shape (n_chunks, dim), rows L2-normalized

    def search(self, query_vec: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        sims = self.vectors @ query_vec
        top = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        top = top[np.argsort(-sims[top])]
        return [(int(i), float(sims[i])) for i in top]

    def save(self, path: Path) -> None:
        np.save(path, self.vectors)

    @classmethod
    def load(cls, path: Path) -> "VectorIndex":
        return cls(np.load(path))
