# RAG Pipeline with Hybrid Search

Ask questions about a real company's internal docs and get answers that are **grounded** in those docs,
with **citations you can verify**: every quote links to the exact section it came from.

Built from scratch as a learning project, using only free tools. The corpus is the public
[GitLab Handbook](https://handbook.gitlab.com), pinned to one commit so results are reproducible.

## How it works (planned)

1. **Ingest and chunk:** download handbook pages, strip site markup, split them at headings into ~250-word chunks.
   Each chunk stores its exact character span, heading path and a deep link.
2. **Hybrid retrieval:** BM25 keyword search plus local embedding search, merged with reciprocal rank fusion.
3. **Grounded generation:** a free LLM answers only from the retrieved chunks and cites them. Code checks every
   quote against the source and refuses when the docs don't cover the question.
4. **Evaluation and shipping:** a benchmark of questions with known source passages tracks recall@k, MRR,
   citation accuracy and refusal accuracy for every change. The app is deployed on Streamlit Community Cloud.

## Progress

- [ ] Step 1: ingest and chunk (see [STEP1.md](STEP1.md))
- [ ] Step 2: hybrid search and retrieval benchmark (see [STEP2.md](STEP2.md))
- [ ] Step 3: grounded answers with verified citations
- [ ] Step 4: ship it and track results over time

## Results

_Benchmark results will go here, one row per experiment._

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q
python scripts/build_corpus.py
python scripts/build_index.py
python scripts/evaluate.py
```

## License

Code: MIT. Handbook content © GitLab, used under its own license and not redistributed here;
it is downloaded at build time.
