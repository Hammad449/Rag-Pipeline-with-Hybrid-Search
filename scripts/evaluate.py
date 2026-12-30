"""Step 2: score keyword, vector and hybrid retrieval on the benchmark.

Usage:
    python scripts/evaluate.py                       # all three modes
    python scripts/evaluate.py --note "chunk 150 words"   # label this experiment
Every run appends rows to results/experiments.csv so you can track improvement.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from grounded_rag.evaluation.metrics import first_relevant_rank, recall_at_k, reciprocal_rank
from grounded_rag.retrieval.retriever import MODES, Retriever

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 5, 10)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, cwd=ROOT).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=ROOT / "data" / "eval" / "questions.jsonl")
    ap.add_argument("--chunks", type=Path, default=ROOT / "data" / "processed" / "chunks.jsonl")
    ap.add_argument("--index-dir", type=Path, default=ROOT / "data" / "index")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "experiments.csv")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--note", default="")
    ap.add_argument("--show-misses", action="store_true", help="print questions hybrid got wrong")
    args = ap.parse_args()

    questions = [q for q in map(json.loads, args.questions.open(encoding="utf-8")) if q["answerable"]]
    retriever = Retriever.from_dir(args.index_dir, args.chunks, rrf_k=args.rrf_k)
    n_chunks = len(retriever.chunks)

    rows = []
    for mode in args.modes:
        ranks = []
        for q in questions:
            hits = retriever.search(q["question"], k=max(KS), mode=mode)
            rank = first_relevant_rank([h.chunk.text for h in hits], q["evidence"])
            ranks.append(rank)
            if args.show_misses and mode == "hybrid" and (rank is None or rank > 5):
                print(f"  miss {q['id']} (rank {rank}): {q['question']}")
        row = {"mode": mode, **{f"recall@{k}": sum(recall_at_k(r, k) for r in ranks) / len(ranks) for k in KS},
               "mrr@10": sum(reciprocal_rank(r, 10) for r in ranks) / len(ranks)}
        rows.append(row)

    print(f"\n{len(questions)} questions, {n_chunks} chunks\n")
    print(f"{'mode':<8} " + " ".join(f"{c:>10}" for c in ["recall@1", "recall@5", "recall@10", "mrr@10"]))
    for r in rows:
        print(f"{r['mode']:<8} " + " ".join(f"{r[c]:>10.3f}" for c in ["recall@1", "recall@5", "recall@10", "mrr@10"]))

    args.results.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.results.exists()
    meta = json.loads((args.index_dir / "meta.json").read_text())
    with args.results.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["timestamp", "commit", "note", "mode", "n_questions", "n_chunks", "embed_model",
                        "rrf_k", "recall@1", "recall@5", "recall@10", "mrr@10"])
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        for r in rows:
            w.writerow([ts, git_commit(), args.note, r["mode"], len(questions), n_chunks, meta["model"],
                        args.rrf_k, *(f"{r[c]:.3f}" for c in ["recall@1", "recall@5", "recall@10", "mrr@10"])])
    print(f"\nAppended to {args.results}")


if __name__ == "__main__":
    main()
