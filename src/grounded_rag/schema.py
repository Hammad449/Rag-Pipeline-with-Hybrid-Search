"""Core data types shared by every stage of the pipeline.

The key idea for verifiable citations: a Chunk never stores "its own" copy of
text that could drift. Its text is always ``document.text[char_start:char_end]``,
so any quote the LLM makes from a chunk can be checked against the exact
source document, and the source URL + heading anchor lets a human jump to it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Document:
    doc_id: str  # stable id, e.g. "handbook/total-rewards/incentives"
    title: str
    url: str  # public page URL
    source_path: str  # path inside the source repo
    text: str  # cleaned markdown text (front matter and shortcodes removed)
    description: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Chunk:
    chunk_id: str  # f"{doc_id}#{index}"
    doc_id: str
    index: int  # position within the document
    text: str  # == document.text[char_start:char_end]
    char_start: int
    char_end: int
    title: str  # document title
    heading_path: list[str] = field(default_factory=list)  # e.g. ["Incentives", "Criteria"]
    url: str = ""  # deep link: page URL + "#heading-anchor"

    @property
    def n_words(self) -> int:
        return len(self.text.split())

    def context_header(self) -> str:
        """Short breadcrumb used when embedding or showing the chunk."""
        return " > ".join([self.title, *self.heading_path])

    def to_dict(self) -> dict:
        return asdict(self)
