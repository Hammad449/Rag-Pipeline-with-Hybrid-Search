"""Step 2: embed every chunk once and save the vectors.

Usage:
    python scripts/build_index.py
Takes a few minutes on a laptop CPU the first time (the model is ~130 MB).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from grounded_rag.retrieval.retriever import index_text, load_chunks
from grounded_rag.retrieval.vector import BGE_QUERY_PREFIX, DEFAULT_MODEL, Embedder, VectorIndex

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, default=ROOT / "data" / "processed" / "chunks.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "index")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--query-prefix", default=BGE_QUERY_PREFIX)
    args = ap.parse_args()

    chunks = load_chunks(args.chunks)
    print(f"Embedding {len(chunks)} chunks with {args.model} ...")
    t0 = time.time()
    embedder = Embedder(args.model, args.query_prefix)
    vectors = embedder.embed_passages([index_text(c) for c in chunks])
    print(f"Done in {time.time() - t0:.0f}s, shape {vectors.shape}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    VectorIndex(vectors).save(args.out_dir / "embeddings.npy")
    (args.out_dir / "chunk_ids.txt").write_text("\n".join(c.chunk_id for c in chunks), encoding="utf-8")
    (args.out_dir / "meta.json").write_text(json.dumps(
        {"model": args.model, "query_prefix": args.query_prefix, "n_chunks": len(chunks)}, indent=2))
    print(f"Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
