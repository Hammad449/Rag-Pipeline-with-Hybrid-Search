"""Step 3.1: citation verification. Never trust the model's citations: check them.

A citation is VERIFIED when its quote really appears in the source it points
to (ignoring case, whitespace, markdown symbols and curly quotes). If the
model invents a quote, or cites the wrong source, verification fails.

Run `pytest -q tests/test_generation.py` to check your work.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import quote as url_quote

from ..schema import Chunk

_WS = re.compile(r"\s+")
_MARKDOWN = re.compile(r"[*_`#>]")
_CITE_RE = re.compile(r"\[S(\d+)\]")
_SMART = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


@dataclass
class Citation:
    source: str           # "S2"
    quote: str
    chunk: Chunk | None   # None if the model cited a source id that doesn't exist
    verified: bool
    url: str = ""


def normalize_for_match(text: str) -> str:
    """Make text comparable: text.translate(_SMART), remove _MARKDOWN chars,
    collapse whitespace to single spaces, casefold, strip."""
    raise NotImplementedError


def quote_in_text(quote: str, text: str) -> bool:
    """True if normalized quote is inside normalized text.
    Also require the normalized quote to be at least 8 characters:
    a quote like "1." or "the" proves nothing."""
    raise NotImplementedError


def cited_source_ids(answer: str) -> list[str]:
    """['S2', 'S1'] from 'A [S2]. B [S1][S2].' : unique, in first-seen order.
    Hint: _CITE_RE.findall(answer) gives ['2', '1', '2']."""
    raise NotImplementedError


def text_fragment_url(url: str, quote: str) -> str:
    """Link that scrolls to and highlights `quote` on the page (given: just read it).

    Uses a URL text fragment: page#anchor:~:text=start,end
    """
    words = _MARKDOWN.sub("", quote.translate(_SMART)).split()
    enc = lambda ws: url_quote(" ".join(ws), safe="")
    directive = enc(words) if len(words) <= 10 else f"{enc(words[:5])},{enc(words[-5:])}"
    base, _, anchor = url.partition("#")
    return f"{base}#{anchor}:~:text={directive}" if anchor else f"{base}#:~:text={directive}"


def verify_citations(raw: list[dict], sources: list[Chunk]) -> list[Citation]:
    """raw: [{"source": "S2", "quote": "..."}] from the model. sources: the chunks we sent, S1 = sources[0].

    For each raw citation build a Citation:
    - chunk: sources[n - 1] for "S<n>" if that index exists, else None (the model made it up)
    - verified: chunk is not None and quote_in_text(quote, chunk.text)
    - url: text_fragment_url(chunk.url, quote) if verified, else ""
    """
    raise NotImplementedError
