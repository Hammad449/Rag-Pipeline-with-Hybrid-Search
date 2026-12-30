# Step 2: Hybrid search and a benchmark

**Goal:** given a question, find the chunks that answer it, then *measure* how well that works.
You'll build two kinds of search, combine them, and score all three on 48 real questions.

**Done when:** `pytest -q` shows all tests passing and `python scripts/evaluate.py` prints a results table.

---

## 0. Setup

Finish step 1 first: `pytest -q tests/test_chunking.py` should show 8 passed, and `data/processed/chunks.jsonl` should exist.

```powershell
git pull                      # gets this step's files
pip install -e ".[dev]"       # adds numpy and fastembed
```

## The big idea

| | Keyword search (BM25) | Vector search (embeddings) |
|---|---|---|
| Matches | the same words | the same *meaning* |
| Good at | names, codes, exact terms: "SSHReceivePack", "Meritz" | paraphrases: "time off after a baby" ≈ "parental leave" |
| Bad at | different words for the same thing | rare exact terms and IDs |

**Hybrid search** runs both and merges the two lists with **Reciprocal Rank Fusion**, so each one covers the other's blind spots.

## What's given vs. what you write

**Given (plumbing):** `retrieval/vector.py` (embedding model + NumPy search), `retrieval/retriever.py` (runs the three modes),
`scripts/build_index.py`, `scripts/evaluate.py`, and the benchmark `data/eval/questions.jsonl`.

**You write (the core ideas):** in this order:

1. `retrieval/bm25.py`: `tokenize`, then `BM25.fit`, `scores`, `search` → `pytest -q tests/test_retrieval.py -k bm25`
2. `retrieval/fusion.py`: `reciprocal_rank_fusion` → `pytest -q tests/test_retrieval.py -k rrf`
3. `evaluation/metrics.py`: five tiny functions → `pytest -q tests/test_retrieval.py -k metrics`

<details><summary>Hint: BM25.fit loop</summary>

```python
for i, text in enumerate(texts):
    counts = Counter(tokenize(text))
    self.doc_len[i] = sum(counts.values())
    for word, tf in counts.items():
        self.postings[word].append((i, tf))
```
`self.postings = defaultdict(list)` before the loop, so new words start as an empty list.
</details>

<details><summary>Hint: BM25.scores</summary>

Compute the length-normalization part for all texts at once with NumPy:
`norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avg_len)`.
Then for each word: `scores[i] += self.idf[word] * tf * (self.k1 + 1) / (tf + norm[i])`.
</details>

## Run it on the real handbook

```powershell
python scripts/build_index.py     # embeds 5,550 chunks once: a few minutes, downloads a ~130 MB model
python scripts/evaluate.py --note "baseline" --show-misses
```

You should get something close to this (from my reference run):

| mode | recall@1 | recall@5 | recall@10 | MRR@10 |
|---|---|---|---|---|
| bm25 | 0.688 | 0.854 | 0.896 | 0.753 |
| vector | 0.708 | 0.854 | 0.875 | 0.773 |
| **hybrid** | **0.729** | 0.854 | **0.917** | **0.785** |

Hybrid wins on 3 of 4 metrics. **Commit `results/experiments.csv`**: it's your portfolio evidence.

## How to read the numbers

- **recall@5 = 0.854** → for 85% of questions, the right passage is in the top 5 results (what the LLM will read in step 3).
- **MRR@10 = 0.785** → on average the right passage sits near rank 1. 1.0 would mean always first.
- `--show-misses` lists the questions hybrid gets wrong. Read them: *why* did it miss? That's where improvements come from.

## Experiments to try (each one = a new row in experiments.csv)

1. `python scripts/evaluate.py --rrf-k 10 --note "rrf k=10"`: does trusting the top ranks more help?
2. Re-chunk with `python scripts/build_corpus.py --target-words 150`, rebuild the index, evaluate. Smaller chunks: better or worse?
3. `python scripts/build_index.py --query-prefix ""`: does bge's query instruction actually help?
4. Change `BM25(k1=..., b=...)`: what happens with `b=0` (no length normalization)?

## Check your understanding

1. Why can't we just add the BM25 score and the cosine similarity together?
2. Why does the benchmark match on evidence *text* rather than chunk IDs?
3. Name one question type where BM25 should beat vector search, and one where vector should win. Find an example in `--show-misses`.
4. Recall@5 is the same for all three modes. Why might hybrid still be the better choice?
5. 48 questions written from sampled chunks: what are the limits of this benchmark?
