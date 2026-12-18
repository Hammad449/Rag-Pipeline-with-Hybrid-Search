from grounded_rag.chunking import ChunkConfig, chunk_document, slugify, split_sections
from grounded_rag.ingest import clean_markdown, path_to_url, split_front_matter
from grounded_rag.schema import Document

SAMPLE = """# Benefits

Intro paragraph about benefits that is short.

## Health Insurance {#health}

""" + ("We cover medical, dental and vision for every team member. " * 40) + """

```bash
# not a heading, this is a code comment
echo hi
```

## Paid Time Off

""" + "\n\n".join(f"Paragraph {i}. " + "Take time off when you need it. " * 15 for i in range(6)) + "\n"


def make_doc(text: str = SAMPLE) -> Document:
    return Document(doc_id="handbook/benefits", title="Benefits",
                    url="https://handbook.gitlab.com/handbook/benefits/",
                    source_path="content/handbook/benefits.md", text=text)


def test_chunk_text_is_exact_span_of_document():
    doc = make_doc()
    for c in chunk_document(doc):
        assert doc.text[c.char_start:c.char_end] == c.text


def test_chunks_respect_max_words_and_cover_all_words():
    doc = make_doc()
    cfg = ChunkConfig(target_words=120, max_words=200, min_words=20)
    chunks = chunk_document(doc, cfg)
    assert all(c.n_words <= cfg.max_words for c in chunks)
    assert sum(c.n_words for c in chunks) == len(doc.text.split())  # no overlap -> no word lost or duplicated


def test_overlap_repeats_paragraphs():
    doc = make_doc()
    base = chunk_document(doc, ChunkConfig(target_words=120, max_words=200, min_words=20))
    over = chunk_document(doc, ChunkConfig(target_words=120, max_words=200, min_words=20, overlap_paragraphs=1))
    assert sum(c.n_words for c in over) > sum(c.n_words for c in base)


def test_headings_inside_code_blocks_are_ignored():
    paths = [s.heading_path for s in split_sections(SAMPLE)]
    assert ["Benefits", "not a heading, this is a code comment"] not in paths
    assert ["Benefits", "Paid Time Off"] in paths


def test_heading_path_and_anchor_deep_links():
    chunks = chunk_document(make_doc(), ChunkConfig(target_words=120, max_words=200, min_words=20))
    health = [c for c in chunks if c.heading_path == ["Benefits", "Health Insurance"]]
    assert health and all(c.url.endswith("/benefits/#health") for c in health)
    pto = [c for c in chunks if c.heading_path[-1:] == ["Paid Time Off"]]
    assert pto and pto[0].url.endswith("#paid-time-off")


def test_slugify_matches_hugo_style():
    assert slugify("Calculation of Interim Bonus") == "calculation-of-interim-bonus"
    assert slugify("What's new? (2024)") == "whats-new-2024"


def test_clean_markdown_strips_site_markup():
    raw = '---\ntitle: "Hi"\n---\n{{% alert note %}}See [docs](/x/) <b>now</b>{{% /alert %}}\n<!-- hidden -->\n'
    meta, body = split_front_matter(raw)
    assert meta["title"] == "Hi"
    assert clean_markdown(body).strip() == "See docs now"


def test_path_to_url():
    assert path_to_url("content/handbook/finance/_index.md") == "https://handbook.gitlab.com/handbook/finance/"
    assert path_to_url("content/handbook/finance/expenses.md") == "https://handbook.gitlab.com/handbook/finance/expenses/"
