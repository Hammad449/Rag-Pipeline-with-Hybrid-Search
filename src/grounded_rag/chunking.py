"""Step 1.4: heading-aware chunking. This is the most important file in step 1.

Read STEP1.md for the walkthrough. Run `pytest -q` to check your work.

THE RULE that makes citations verifiable:
    chunk.text == document.text[chunk.char_start:chunk.char_end]
Never build chunk text by joining strings. Work with character positions
(spans) the whole way through and slice the document at the very end.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import Chunk, Document


@dataclass
class ChunkConfig:
    target_words: int = 250  # aim for chunks about this big when splitting a long section
    max_words: int = 400     # never produce a chunk bigger than this
    min_words: int = 40      # merge pieces smaller than this into the next one
    overlap_paragraphs: int = 0  # repeat N trailing paragraphs at the start of the next chunk


@dataclass
class Section:
    start: int               # char offset where the section (its heading line) starts
    end: int                 # char offset where the next section starts
    heading_path: list[str]  # e.g. ["Benefits", "Health Insurance"]
    anchor: str              # e.g. "health" -> used for the URL "#health"


def slugify(heading: str) -> str:
    """Turn heading text into the id Hugo gives it in the page's HTML.

    "Calculation of Interim Bonus" -> "calculation-of-interim-bonus"
    "What's new? (2024)"           -> "whats-new-2024"
    Rule: lowercase, drop every char that isn't a letter/digit/space/-/_,
    then spaces become hyphens.
    """
    raise NotImplementedError


def split_sections(text: str) -> list[Section]:
    """Cut the document at markdown headings (# to ######).

    - Walk the text line by line, tracking your char position.
    - Lines inside ``` code fences are NOT headings (a bash comment starts with #!).
    - Keep a stack of (level, heading) to build heading_path: a "##" pops
      everything at level >= 2 before being pushed.
    - Heading may end with an explicit id: "## Links {#links}" -> text "Links", anchor "links".
      Otherwise anchor = slugify(text). Strip * _ ` from the heading text.
    - Duplicate anchors get "-1", "-2" ... like Hugo does.
    - Text before the first heading is a section with heading_path [] and anchor "".
    """
    raise NotImplementedError


def chunk_document(doc: Document, cfg: ChunkConfig | None = None) -> list[Chunk]:
    """Turn one Document into Chunks.

    1. sections = split_sections(doc.text)
    2. A section with <= max_words words is one piece.
       A longer one: split into paragraphs (blank-line separated) and pack
       them greedily until adding the next one would pass target_words.
       A single paragraph over max_words: split it at sentence ends.
    3. Trim whitespace off each piece's span edges.
    4. Merge pieces under min_words into the following piece, but only if
       the result stays <= max_words.
    5. Build Chunk objects: chunk_id f"{doc.doc_id}#{i}", url doc.url + "#anchor"
       (no "#" when anchor is empty), text = doc.text[start:end].
    """
    raise NotImplementedError
