"""Ask one question from the command line.

Usage:
    python scripts/ask.py "How long is parental leave in the Netherlands?"
"""

from __future__ import annotations

import sys
from pathlib import Path

from grounded_rag.generation.answer import answer_question
from grounded_rag.generation.llm import LLMClient, LLMConfig
from grounded_rag.retrieval.retriever import Retriever

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    question = " ".join(sys.argv[1:])
    retriever = Retriever.from_dir(ROOT / "data" / "index", ROOT / "data" / "processed" / "chunks.jsonl")
    ans = answer_question(question, retriever, LLMClient(LLMConfig.from_env()))

    print(f"\nQ: {question}\n\nA: {ans.text}\n")
    for c in ans.citations:
        mark = "OK " if c.verified else "BAD"
        where = " > ".join([c.chunk.title, *c.chunk.heading_path]) if c.chunk else "(unknown source)"
        print(f"  [{mark}] {c.source}: \"{c.quote}\"\n        {where}\n        {c.url}")
    if ans.blocked_unsupported:
        print("\n  (The model answered, but none of its quotes could be verified, so the answer was blocked.)")


if __name__ == "__main__":
    main()
