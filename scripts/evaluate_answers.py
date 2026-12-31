"""Step 3: score the full RAG loop on the benchmark.

Usage:
    python scripts/evaluate_answers.py --note "baseline"
    python scripts/evaluate_answers.py --limit 10      # quick check on the first 10 answerable + all unanswerable

Metrics:
    answer_rate          answerable questions we answered (not refused)
    correct_source_rate  answerable questions answered with a VERIFIED quote from a chunk holding the gold evidence
    citation_validity    share of all citations whose quote really is in the cited source
    refusal_accuracy     unanswerable questions we correctly refused
Responses are cached in data/cache/llm.jsonl, so re-runs with the same prompts are free.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from grounded_rag.evaluation.metrics import is_relevant
from grounded_rag.generation.answer import answer_question
from grounded_rag.generation.llm import LLMClient, LLMConfig
from grounded_rag.retrieval.retriever import Retriever

ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT)
    return r.stdout.strip() or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=ROOT / "data" / "eval" / "questions.jsonl")
    ap.add_argument("--k", type=int, default=5, help="chunks given to the LLM")
    ap.add_argument("--mode", default="hybrid", choices=["bm25", "vector", "hybrid"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--note", default="")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "answer_experiments.csv")
    args = ap.parse_args()

    qs = [json.loads(line) for line in args.questions.open(encoding="utf-8")]
    answerable = [q for q in qs if q["answerable"]]
    unanswerable = [q for q in qs if not q["answerable"]]
    if args.limit:
        answerable = answerable[:args.limit]

    retriever = Retriever.from_dir(ROOT / "data" / "index", ROOT / "data" / "processed" / "chunks.jsonl")
    llm = LLMClient(LLMConfig.from_env())

    details, n_cit, n_ok = [], 0, 0
    answered = correct_src = refused_ok = blocked = 0
    for i, q in enumerate(answerable + unanswerable, start=1):
        ans = answer_question(q["question"], retriever, llm, k=args.k, mode=args.mode)
        n_cit += len(ans.citations)
        n_ok += len(ans.verified_citations)
        blocked += ans.blocked_unsupported
        good_src = any(is_relevant(c.chunk.text, q["evidence"]) for c in ans.verified_citations)
        if q["answerable"]:
            answered += ans.answerable
            correct_src += ans.answerable and good_src
        else:
            refused_ok += not ans.answerable
        status = "answered" if ans.answerable else ("blocked" if ans.blocked_unsupported else "refused")
        print(f"[{i:>2}/{len(answerable) + len(unanswerable)}] {q['id']} {status:<8} "
              f"{len(ans.verified_citations)}/{len(ans.citations)} quotes ok  {q['question'][:60]}")
        details.append({"id": q["id"], "question": q["question"], "answer": ans.text, "status": status,
                        "correct_source": bool(good_src),
                        "citations": [{"source": c.source, "quote": c.quote, "verified": c.verified,
                                       "url": c.url} for c in ans.citations]})

    m = {
        "answer_rate": answered / len(answerable),
        "correct_source_rate": correct_src / len(answerable),
        "citation_validity": n_ok / n_cit if n_cit else 0.0,
        "refusal_accuracy": refused_ok / len(unanswerable) if unanswerable else 0.0,
    }
    print(f"\n{len(answerable)} answerable + {len(unanswerable)} unanswerable questions, model {llm.model}, k={args.k}\n")
    for name, v in m.items():
        print(f"  {name:<20} {v:.3f}")
    print(f"  {'blocked_unsupported':<20} {blocked}")

    args.results.parent.mkdir(parents=True, exist_ok=True)
    (args.results.parent / "answers_latest.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in details) + "\n", encoding="utf-8")
    new = not args.results.exists()
    with args.results.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "commit", "note", "model", "mode", "k", "n_answerable", "n_unanswerable",
                        *m.keys(), "blocked_unsupported"])
        w.writerow([datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), git_commit(), args.note, llm.model,
                    args.mode, args.k, len(answerable), len(unanswerable), *(f"{v:.3f}" for v in m.values()), blocked])
    print(f"\nAppended to {args.results}; per-question details in results/answers_latest.jsonl")


if __name__ == "__main__":
    main()
