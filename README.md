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

- [x] Step 1: ingest and chunk (see [STEP1.md](STEP1.md))
- [x] Step 2: hybrid search and retrieval benchmark (see [STEP2.md](STEP2.md))
- [ ] Step 3: grounded answers with verified citations (see [STEP3.md](STEP3.md))
- [ ] Step 4: ship it and track results over time

## Results

Retrieval on 48 benchmark questions over 5,550 chunks (full history in [results/experiments.csv](results/experiments.csv)):

| mode | recall@1 | recall@5 | recall@10 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.688 | 0.854 | 0.896 | 0.753 |
| vector (bge-small) | 0.708 | 0.854 | 0.875 | 0.773 |
| **hybrid (RRF)** | **0.729** | 0.854 | **0.917** | **0.785** |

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
