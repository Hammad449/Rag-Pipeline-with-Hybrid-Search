from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import Chunk, Document

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
EXPLICIT_ID_RE = re.compile(r"\s*\{#([^}]+)\}\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
PARAGRAPH_GAP_RE = re.compile(r"\n\s*\n")
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[*-])")


@dataclass
class ChunkConfig:
    target_words: int = 250
    max_words: int = 400
    min_words: int = 40
    overlap_paragraphs: int = 0


@dataclass
class Section:
    start: int
    end: int
    heading_path: list[str]
    anchor: str


def slugify(heading: str) -> str:
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def heading_parts(raw: str) -> tuple[str, str]:
    m = EXPLICIT_ID_RE.search(raw)
    text = EXPLICIT_ID_RE.sub("", raw)
    text = re.sub(r"[*_`]", "", text).strip()
    return text, (m.group(1) if m else slugify(text))


def split_sections(text: str) -> list[Section]:
    sections = []
    stack = []
    seen = {}
    cur_start, cur_path, cur_anchor = 0, [], ""
    in_fence = False
    pos = 0
    for line in text.splitlines(keepends=True):
        if FENCE_RE.match(line):
            in_fence = not in_fence
        m = None if in_fence else HEADING_RE.match(line.rstrip("\n"))
        if m:
            if pos > cur_start:
                sections.append(Section(cur_start, pos, cur_path, cur_anchor))
            level = len(m.group(1))
            heading, anchor = heading_parts(m.group(2))
            n = seen.get(anchor, 0)
            seen[anchor] = n + 1
            if n:
                anchor = f"{anchor}-{n}"
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            cur_start, cur_path, cur_anchor = pos, [h for _, h in stack], anchor
        pos += len(line)
    if pos > cur_start:
        sections.append(Section(cur_start, pos, cur_path, cur_anchor))
    return sections


# ---- chunk_document and its helpers --------------------------------------

def words(text: str, start: int, end: int) -> int:
    return len(text[start:end].split())


def trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def paragraph_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans, para_start = [], start
    for gap in PARAGRAPH_GAP_RE.finditer(text, start, end):
        spans.append((para_start, gap.start()))
        para_start = gap.end()
    spans.append((para_start, end))
    return [(s, e) for s, e in spans if text[s:e].strip()]


LINE_END_RE = re.compile(r"\n")


def split_long_paragraph(text: str, start: int, end: int, limit: int) -> list[tuple[int, int]]:
    """Cut one huge paragraph at sentence or line ends, about `limit` words per piece."""
    cuts = {m.end() for m in SENTENCE_END_RE.finditer(text, start, end)}
    cuts |= {m.end() for m in LINE_END_RE.finditer(text, start, end)}
    pieces, piece_start = [], start
    for cut in sorted(cuts) + [end]:
        if words(text, piece_start, cut) >= limit:
            pieces.append((piece_start, cut))
            piece_start = cut
    if piece_start < end:
        pieces.append((piece_start, end))
    return pieces


def pack_section(text: str, sec: Section, cfg: ChunkConfig) -> list[tuple[int, int]]:
    """Split one section into spans of about target_words, at paragraph boundaries."""
    if words(text, sec.start, sec.end) <= cfg.max_words:
        return [(sec.start, sec.end)]          # small enough: one piece

    units = []                                  # paragraphs, with huge ones pre-split
    for s, e in paragraph_spans(text, sec.start, sec.end):
        if words(text, s, e) > cfg.max_words:
            units.extend(split_long_paragraph(text, s, e, cfg.target_words))
        else:
            units.append((s, e))

    pieces, group = [], []
    for unit in units:
        if group and words(text, group[0][0], unit[1]) > cfg.target_words:
            pieces.append((group[0][0], group[-1][1]))
            group = group[-cfg.overlap_paragraphs:] if cfg.overlap_paragraphs else []
        group.append(unit)
    if group:
        pieces.append((group[0][0], group[-1][1]))
    return pieces


def chunk_document(doc: Document, cfg: ChunkConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkConfig()
    text = doc.text

    # 1-3. sections -> pieces, with whitespace trimmed off the edges
    pieces = []
    for sec in split_sections(text):
        for s, e in pack_section(text, sec, cfg):
            s, e = trim(text, s, e)
            if e > s:
                pieces.append((s, e, sec))

    # 4. merge tiny pieces into the next one (if the result still fits)
    merged = []
    carry = None                                # a tiny piece waiting to be merged
    for s, e, sec in pieces:
        if carry:
            cs, ce, csec = carry
            carry = None
            if words(text, cs, e) <= cfg.max_words:
                s, sec = cs, csec               # extend this piece back to cover the tiny one
            else:
                merged.append((cs, ce, csec))   # can't merge: keep it on its own
        if words(text, s, e) < cfg.min_words:
            carry = (s, e, sec)
        else:
            merged.append((s, e, sec))
    if carry:                                   # tiny piece at the very end
        cs, ce, csec = carry
        if merged and words(text, merged[-1][0], ce) <= cfg.max_words:
            ps, _, psec = merged.pop()
            merged.append((ps, ce, psec))
        else:
            merged.append(carry)

    # 5. build Chunk objects; text is ALWAYS a slice of the document
    chunks = []
    for i, (s, e, sec) in enumerate(merged):
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}#{i}",
            doc_id=doc.doc_id,
            index=i,
            text=text[s:e],
            char_start=s,
            char_end=e,
            title=doc.title,
            heading_path=sec.heading_path,
            url=doc.url + (f"#{sec.anchor}" if sec.anchor else ""),
        ))
    return chunks
