"""The prompt: give the model numbered sources and demand cited, quoted answers.

We ask for JSON so code can check the answer instead of trusting it:
every claim must point at a source id AND copy an exact quote from it.
"""

from __future__ import annotations

import json
import re

from ..schema import Chunk

SYSTEM_PROMPT = """You answer questions about GitLab's company handbook using ONLY the numbered sources provided.

Rules:
1. Use only facts stated in the sources. Never use outside knowledge.
2. After every sentence of your answer, cite its source like [S2]. Use several ids if needed, like [S1][S3].
3. For every source you cite, copy one short quote (a phrase or sentence, max 40 words) EXACTLY as written in that source. Do not paraphrase or fix typos in quotes.
4. If the sources do not contain the answer, set "answerable" to false and leave "answer" empty. Do not guess.
5. Keep the answer short: 1-4 sentences.

Reply with ONLY a JSON object, no other text:
{"answerable": true, "answer": "... [S1] ...", "citations": [{"source": "S1", "quote": "exact words from S1"}]}"""


def format_sources(chunks: list[Chunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[S{i}] {c.context_header()}\n{c.text}")
    return "\n\n---\n\n".join(parts)


def build_user_prompt(question: str, chunks: list[Chunk]) -> str:
    return f"Sources:\n\n{format_sources(chunks)}\n\n===\n\nQuestion: {question}"


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_response(text: str) -> dict:
    """Parse the model's JSON leniently (models sometimes add ```json fences or chatter).

    Always returns {"answerable": bool, "answer": str, "citations": [{"source", "quote"}]}.
    """
    cleaned = _FENCE_RE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    data = {}
    if start != -1 and end > start:
        try:
            data = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            data = {}
    citations = [
        {"source": str(c.get("source", "")).strip("[] "), "quote": str(c.get("quote", ""))}
        for c in data.get("citations", []) if isinstance(c, dict)
    ]
    answer = str(data.get("answer") or "").strip()
    return {
        "answerable": bool(data.get("answerable", bool(answer))) and bool(answer),
        "answer": answer,
        "citations": citations,
    }
