"""One object that runs keyword, vector or hybrid search over the chunks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..schema import Chunk
from .bm25 import BM25
from .fusion import reciprocal_rank_fusion
from .vector import Embedder, VectorIndex

MODES = ("bm25", "vector", "hybrid")


def load_chunks(path: Path) -> list[Chunk]:
    with Path(path).open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def index_text(chunk: Chunk) -> str:
    """What we search over: breadcrumb + text, so "Benefits > Netherlands" helps match."""
    return f"{chunk.context_header()}\n{chunk.text}"


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Retriever:
    def __init__(self, chunks: list[Chunk], vectors: VectorIndex | None = None,
                 embedder: Embedder | None = None, rrf_k: int = 60, candidates: int = 50):
        self.chunks = chunks
        self.bm25 = BM25().fit([index_text(c) for c in chunks])
        self.vectors = vectors
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.candidates = candidates  # how deep each list goes before fusion

    @classmethod
    def from_dir(cls, index_dir: Path, chunks_path: Path, **kwargs) -> "Retriever":
        index_dir = Path(index_dir)
        chunks = load_chunks(chunks_path)
        meta = json.loads((index_dir / "meta.json").read_text())
        ids = (index_dir / "chunk_ids.txt").read_text(encoding="utf-8").splitlines()
        if ids != [c.chunk_id for c in chunks]:
            raise RuntimeError("Index is out of date with chunks.jsonl: run scripts/build_index.py")
        embedder = Embedder(meta["model"], meta["query_prefix"])
        return cls(chunks, VectorIndex.load(index_dir / "embeddings.npy"), embedder, **kwargs)

    def _bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        return self.bm25.search(query, k)

    def _vector(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.vectors is None or self.embedder is None:
            raise RuntimeError("Vector index not loaded")
        return self.vectors.search(self.embedder.embed_query(query), k)

    def search(self, query: str, k: int = 10, mode: str = "hybrid") -> list[Hit]:
        if mode == "bm25":
            results = self._bm25(query, k)
        elif mode == "vector":
            results = self._vector(query, k)
        elif mode == "hybrid":
            kw = [i for i, _ in self._bm25(query, self.candidates)]
            vec = [i for i, _ in self._vector(query, self.candidates)]
            results = reciprocal_rank_fusion([kw, vec], k=self.rrf_k)[:k]
        else:
            raise ValueError(f"mode must be one of {MODES}")
        return [Hit(self.chunks[i], s, r) for r, (i, s) in enumerate(results, start=1)]
