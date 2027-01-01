# RAG Pipeline with Hybrid Search

Ask questions about a real company's internal docs and get answers that are **grounded** in those docs,
with **citations you can verify**: every quote is checked against its source, and links to the handbook page
with the quote highlighted.

**Live demo:** [rag-pipeline-with-hybrid-search.streamlit.app](https://rag-pipeline-with-hybrid-search.streamlit.app/) (free hosting: if it is asleep, click the button to wake it, ~1 min)

Built from scratch as a learning project, using only free tools. The corpus is the public
[GitLab Handbook](https://handbook.gitlab.com) (541 pages, 5,550 chunks), pinned to one commit so results are reproducible.

## How it works

```
question ─► hybrid search ─► top 8 chunks [S1..S8] ─► LLM answers ONLY from them, with exact quotes
                                                    ─► every quote verified against its source
                                                    ─► no verified quote? ─► "I couldn't find that"
```

1. **Ingest and chunk:** strip site markup, split pages at headings into ~250-word chunks. Each chunk is an exact
   character span of its page, with its heading path and a deep link.
2. **Hybrid retrieval:** BM25 written from scratch + local `bge-small` embeddings (fastembed, no GPU),
   merged with reciprocal rank fusion.
3. **Grounded generation:** Gemini (free tier) must cite `[S#]` and copy an exact quote per source. Code verifies
   each quote and blocks any answer it can't back up. Each verified citation gets a `#:~:text=` link that highlights it.
4. **Evaluation:** a fixed benchmark (48 questions with gold evidence + 5 unanswerable) scores every change.

## Results

![Retrieval quality: hybrid beats keyword-only and vector-only](results/retrieval_comparison.png)

**Retrieval** (full history in [results/experiments.csv](results/experiments.csv)):

| mode | recall@1 | recall@5 | recall@10 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.688 | 0.854 | 0.896 | 0.753 |
| vector (bge-small) | 0.708 | 0.854 | 0.875 | 0.773 |
| **hybrid (RRF)** | **0.729** | 0.854 | **0.917** | **0.785** |

**Answers** with `gemini-flash-lite-latest` (full history in [results/answer_experiments.csv](results/answer_experiments.csv)):

| chunks given (k) | correct source | citation validity | refusal accuracy | answer rate |
|---|---|---|---|---|
| 5 | 0.833 | 0.947 | 1.000 | 0.958 |
| **8** | **0.875** | **0.986** | 1.000 | 0.958 |

- **correct source:** answered with a verified quote from the passage that holds the answer.
- **citation validity:** quotes that really exist in the source they cite.
- **refusal accuracy:** questions the handbook can't answer that were correctly refused.

**Known limits:** each question has one gold passage, so an answer citing a *different* page that also answers it
counts as a miss. Questions were written from sampled chunks, so they're easier than real user questions.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q
python scripts/build_corpus.py      # download + chunk the handbook
python scripts/build_index.py       # embed the chunks
python scripts/evaluate.py          # retrieval benchmark
cp .env.example .env                # add a free Gemini key
python scripts/evaluate_answers.py  # answer benchmark
streamlit run streamlit_app.py      # the app
```

## License

Code: MIT. The bundled index (`data/processed/`, `data/index/`) is derived from the GitLab Handbook,
© GitLab B.V., published under the MIT license; see [data/HANDBOOK_LICENSE.txt](data/HANDBOOK_LICENSE.txt).
