# Step 3: Grounded answers with verified citations

**Goal:** turn search results into a short answer that cites its sources, and **prove** every citation is real.
If the handbook doesn't cover a question, the app says so instead of guessing.

**Done when:** `pytest -q` passes (27 tests), `python scripts/ask.py "..."` answers with ✓ citations,
and `python scripts/evaluate_answers.py` writes a row to `results/answer_experiments.csv`.

---

## 0. Setup

```powershell
git pull --no-rebase --no-edit
pip install -e ".[dev]"            # adds openai (the client library) and python-dotenv
copy .env.example .env
```

Open `.env` in PyCharm and paste your Gemini key after `LLM_API_KEY=`. **Never commit `.env` or paste the key anywhere**:
it's already in `.gitignore`. Then check which models your key can use:

```powershell
python scripts/list_models.py
```

If `gemini-3.8-flash` isn't in the list, set `LLM_MODEL=` in `.env` to a "flash" model that is.
Flash-Lite models usually have the highest free daily limits.

## How it works

```
question ──► hybrid search (step 2) ──► top 5 chunks labeled [S1]..[S5]
         ──► LLM: "answer ONLY from these, cite [S#], copy an exact quote per source, reply in JSON"
         ──► verify: is each quote really inside the chunk it cites?
         ──► no verified quote? ──► block the answer and say "I couldn't find that"
```

That last line is the **grounding guarantee**: the app never shows an answer it can't back with a real,
clickable quote. Each verified citation links to the handbook page with the quote **highlighted**
(a URL "text fragment", `#:~:text=...`).

## What's given vs. what you write

**Given:** `llm.py` (API client with a cache and rate limiting), `prompt.py` (the prompt + JSON parsing),
`answer.py` (the full loop), and the scripts. **Read `prompt.py`**: the system prompt is the most important text in the project.

**You write:** `generation/verify.py`, four small functions, in this order:
`normalize_for_match` → `quote_in_text` → `cited_source_ids` → `verify_citations`.
Check them with `pytest -q tests/test_generation.py`.

<details><summary>Hint: verify_citations</summary>

`"S3"[1:]` is `"3"`. Turn it into a list index with `int(...) - 1`, and check it's between 0 and `len(sources) - 1`.
Use `re.fullmatch(r"S\d+", sid)` first so a source like `"source one"` doesn't crash `int()`.
</details>

## Try it

```powershell
python scripts/ask.py "How long do I have to exercise vested stock options after leaving?"
python scripts/ask.py "Can I bring my dog to the office?"
```

The first should answer with `[OK]` citations; click a link and the quote is highlighted on the real page.
The second should refuse.

## Measure it

Start small to save your free quota, then run everything:

```powershell
python scripts/evaluate_answers.py --limit 10 --note "smoke test"
python scripts/evaluate_answers.py --note "baseline"
```

Every response is cached in `data/cache/llm.jsonl`, so re-running the same questions with the same prompt costs nothing.
If you hit a rate-limit error, wait a minute and re-run: it picks up where the cache left off.

| metric | meaning | what good looks like |
|---|---|---|
| `answer_rate` | answerable questions it answered | high, but not at the cost of the others |
| `correct_source_rate` | answered **and** cited a verified quote from the passage holding the real answer | your headline number |
| `citation_validity` | citations whose quote really is in the cited source | close to 1.0 |
| `refusal_accuracy` | unanswerable questions it correctly refused | 1.0 |
| `blocked_unsupported` | answers blocked because no quote could be verified | low |

`results/answers_latest.jsonl` has every question, answer and citation: read the failures.
Commit `results/answer_experiments.csv` and `results/answers_latest.jsonl`.

## Experiments to try

1. `--k 3` vs `--k 8`: does giving the model more chunks help, or just confuse it?
2. `--mode bm25` vs `--mode hybrid`: does better retrieval (step 2) show up in answer quality?
3. Edit `SYSTEM_PROMPT` (e.g. allow longer quotes, or ask for one quote per sentence) and re-run. A prompt change = new cache keys = a fresh run.
4. Try a different model in `.env` and compare rows.

## Check your understanding

1. Why do we make the model copy exact quotes instead of just citing `[S2]`?
2. What does `strict=True` in `answer_question` protect against? What's the cost?
3. A quote is verified, but the answer sentence says something the quote doesn't. Does our check catch that? How could you?
4. Why cache LLM responses? What would go wrong if the prompt changed but the cache key didn't?
5. Why is `correct_source_rate` a better headline than `answer_rate`?
