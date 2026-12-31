"""Retrieve -> prompt -> LLM -> verify. The whole RAG loop in one function."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..retrieval.retriever import Hit, Retriever
from .prompt import SYSTEM_PROMPT, build_user_prompt, parse_response
from .verify import Citation, cited_source_ids, verify_citations

REFUSAL = "I couldn't find an answer to that in the handbook."


@dataclass
class Answer:
    question: str
    text: str
    answerable: bool              # what we show: False means we refused
    citations: list[Citation] = field(default_factory=list)
    sources: list[Hit] = field(default_factory=list)
    model_said_answerable: bool = False
    blocked_unsupported: bool = False  # model answered, but no citation could be verified

    @property
    def verified_citations(self) -> list[Citation]:
        return [c for c in self.citations if c.verified]


def answer_question(question: str, retriever: Retriever, llm, k: int = 5,
                    mode: str = "hybrid", strict: bool = True) -> Answer:
    hits = retriever.search(question, k=k, mode=mode)
    chunks = [h.chunk for h in hits]
    raw = llm.complete(SYSTEM_PROMPT, build_user_prompt(question, chunks))
    parsed = parse_response(raw)
    citations = verify_citations(parsed["citations"], chunks)

    # Also check sources cited inline ([S3]) that came with no quote at all.
    quoted = {c.source for c in citations}
    for sid in cited_source_ids(parsed["answer"]):
        if sid not in quoted:
            citations.append(Citation(sid, "", None, False))

    ans = Answer(question, parsed["answer"], parsed["answerable"], citations, hits,
                 model_said_answerable=parsed["answerable"])
    if not ans.answerable:
        ans.text = REFUSAL
    elif strict and not ans.verified_citations:
        # The guarantee: we never show an answer we can't back with a real quote.
        ans.answerable, ans.blocked_unsupported, ans.text = False, True, REFUSAL
    return ans
