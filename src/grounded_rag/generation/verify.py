"""Citation verification: never trust the model's citations, check them.

A citation is VERIFIED when its quote really appears in the source it points
to (ignoring case, whitespace, markdown symbols and curly quotes).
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
    text = text.translate(_SMART)
    text = _MARKDOWN.sub("", text)
    return _WS.sub(" ", text).casefold().strip()


def quote_in_text(quote: str, text: str) -> bool:
    q = normalize_for_match(quote)
    return len(q) >= 8 and q in normalize_for_match(text)


def cited_source_ids(answer: str) -> list[str]:
    seen: list[str] = []
    for n in _CITE_RE.findall(answer):
        if f"S{n}" not in seen:
            seen.append(f"S{n}")
    return seen


def text_fragment_url(url: str, quote: str) -> str:
    words = _MARKDOWN.sub("", quote.translate(_SMART)).split()
    enc = lambda ws: url_quote(" ".join(ws), safe="")
    directive = enc(words) if len(words) <= 10 else f"{enc(words[:5])},{enc(words[-5:])}"
    base, _, anchor = url.partition("#")
    return f"{base}#{anchor}:~:text={directive}" if anchor else f"{base}#:~:text={directive}"


def verify_citations(raw: list[dict], sources: list[Chunk]) -> list[Citation]:
    out = []
    for c in raw:
        sid = c["source"]
        idx = int(sid[1:]) - 1 if re.fullmatch(r"S\d+", sid) else -1
        chunk = sources[idx] if 0 <= idx < len(sources) else None
        ok = chunk is not None and quote_in_text(c["quote"], chunk.text)
        url = text_fragment_url(chunk.url, c["quote"]) if ok else ""
        out.append(Citation(sid, c["quote"], chunk, ok, url))
    return out