# Step 1: Load the documents and chunk them

**Goal:** turn ~540 real GitLab Handbook pages into ~5,500 searchable passages ("chunks").
Every chunk knows exactly where it came from, so later citations can be checked.

**Done when:** `pytest -q` shows 8 passed and `python scripts/build_corpus.py` writes
`data/processed/chunks.jsonl`.

---

## 0. Setup (Windows, PowerShell)

1. Install Python 3.11+ from python.org (tick "Add to PATH") and Git from git-scm.com.
2. Clone your empty `grounded-rag` repo and copy this starter kit's files into it.
3. In the repo folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q          # everything fails with NotImplementedError. That's the starting line.
```

**Using PyCharm:** clone via *File > Project from Version Control*, create the venv under *Settings > Project > Python Interpreter > Add Interpreter > Add Local Interpreter > Virtualenv* (location `.venv`), run the `pip install` line in PyCharm's Terminal, right-click `src` > *Mark Directory as > Sources Root*, and set *Settings > Tools > Python Integrated Tools > Default test runner* to pytest. Then right-click `tests` > *Run 'pytest in tests'*.

Commit now: `git add . ; git commit -m "Step 1 starter"`. Commit again after each part below.

## What's already done for you

- `schema.py`: the `Document` and `Chunk` data types. **Read it first**; its docstring explains the core idea.
- `tests/test_chunking.py`: the acceptance tests. Read them: they're the spec.
- `scripts/build_corpus.py`: runs your code end to end and prints stats.

## 1. `ingest.py`: download and clean (easier, ~1 hour)

Do the functions in this order and run `pytest -q -k "clean or url"` as you go:

1. `path_to_url`: pure string work. Warm-up.
2. `split_front_matter`: regex + `yaml.safe_load`.
3. `clean_markdown`: one regex per kind of markup.
4. `load_documents`: loop over `Path(...).rglob("*.md")`.
5. `fetch_handbook`: five `git` commands via `subprocess.run`.

<details><summary>Hint: clean_markdown order</summary>

Remove comments and shortcodes first (they can contain links and tags), images before links
(an image `![a](b)` contains something that looks like a link `[a](b)`), and collapse blank
lines last, since every removal can leave empty lines behind.
</details>

<details><summary>Hint: the front-matter regex</summary>

`re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)`. `\A` = start of string, `.*?` = as little
as possible, `DOTALL` lets `.` match newlines.
</details>

## 2. `chunking.py`: the core (harder, 2–4 hours)

This is the part worth explaining in interviews. Order:

1. `slugify` → `pytest -q -k slugify`
2. `split_sections` → `pytest -q -k "code_blocks or heading_path"`
3. `chunk_document` → `pytest -q` (all)

**The one rule:** work with `(start, end)` character positions everywhere and only slice
`doc.text[start:end]` at the end. If you ever write `" ".join(...)` to build chunk text, citations
can no longer be verified against the source.

<details><summary>Hint: tracking positions in split_sections</summary>

`for line in text.splitlines(keepends=True):` and keep `pos += len(line)` at the bottom of the loop.
`keepends=True` is what makes `pos` exact. When you hit a heading, the previous section ends at `pos`.
</details>

<details><summary>Hint: paragraph spans</summary>

`re.finditer(r"\n\s*\n", text[start:end])` gives you the blank-line gaps. Paragraph `i` runs
from the end of gap `i-1` to the start of gap `i`. Remember to add `start` back to offsets
you got from a slice.
</details>

<details><summary>Hint: greedy packing</summary>

Keep a `group` of paragraph spans. Before adding the next one, check whether
`words(group[0].start → next.end) > target_words`. If so, emit `(group[0].start, group[-1].end)` and
start a new group (keep the last N paragraphs if `overlap_paragraphs = N`).
</details>

## 3. Run it on the real handbook

```powershell
python scripts/build_corpus.py
```

The first run downloads ~8 MB. You should see roughly **541 documents, ~5,500 chunks, median ~100 words,
max ≤ 400**. Small differences are fine. Then open `data/processed/chunks.jsonl`, pick 3 random chunks,
open their `url` in a browser and check that the link lands on the right heading. That check is
your first real taste of "verifiable citations".

`data/` is in `.gitignore`: the corpus is rebuilt from the pinned commit, not committed.

## Check your understanding (good interview prep)

1. Why is the corpus pinned to one git commit?
2. Why split at headings before splitting by size?
3. What breaks if `chunk.text` isn't an exact slice of `doc.text`?
4. Median chunk is ~100 words but target is 250. Why? Is that bad? (We'll *measure* this in step 2.)
5. `overlap_paragraphs` defaults to 0. What might overlap help with, and what does it cost?

## Stuck?

Paste your code or the failing test output in the thread and I'll review it. Ask for a hint before a fix.
There's a reference solution in `reference/step1-solution/`, but try not to look until your tests pass.
