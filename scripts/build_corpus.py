"""Step 1: download the handbook, clean it, chunk it, save JSONL.

Usage:
    python scripts/build_corpus.py            # writes data/processed/{docs,chunks}.jsonl
    python scripts/build_corpus.py --target-words 150
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from grounded_rag.chunking import ChunkConfig, chunk_document
from grounded_rag.ingest import fetch_handbook, load_documents

ROOT = Path(__file__).resolve().parents[1]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw" / "handbook")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--target-words", type=int, default=ChunkConfig.target_words)
    ap.add_argument("--max-words", type=int, default=ChunkConfig.max_words)
    ap.add_argument("--min-words", type=int, default=ChunkConfig.min_words)
    ap.add_argument("--overlap-paragraphs", type=int, default=ChunkConfig.overlap_paragraphs)
    args = ap.parse_args()

    cfg = ChunkConfig(args.target_words, args.max_words, args.min_words, args.overlap_paragraphs)
    print("Fetching handbook (pinned commit)...")
    repo = fetch_handbook(args.raw_dir)
    docs = load_documents(repo)
    chunks = [c for d in docs for c in chunk_document(d, cfg)]

    write_jsonl(args.out_dir / "docs.jsonl", (d.to_dict() for d in docs))
    write_jsonl(args.out_dir / "chunks.jsonl", (c.to_dict() for c in chunks))

    sizes = [c.n_words for c in chunks]
    print(f"Documents: {len(docs)}")
    print(f"Chunks:    {len(chunks)}  (config: {cfg})")
    print(f"Words/chunk: median {statistics.median(sizes):.0f}, "
          f"p10 {statistics.quantiles(sizes, n=10)[0]:.0f}, "
          f"p90 {statistics.quantiles(sizes, n=10)[-1]:.0f}, max {max(sizes)}")
    print(f"Wrote {args.out_dir}/docs.jsonl and chunks.jsonl")


if __name__ == "__main__":
    main()
