# Step 4: Ship it

**Goal:** a public web app anyone can use (free, on Streamlit Community Cloud), plus a README that shows your results.

**Done when:** your live URL is in the README and a stranger can ask a question and click a highlighted citation.

---

## 0. Get the code

```powershell
git pull --no-rebase --no-edit
pip install -e ".[dev]"            # adds streamlit, pandas, matplotlib
```

New files: `streamlit_app.py` (the app), `requirements.txt` (what the cloud installs), `scripts/plot_results.py`
(the README chart) and `data/HANDBOOK_LICENSE.txt` (credit for the handbook content).

## 1. Run the app on your computer

```powershell
streamlit run streamlit_app.py
```

A browser tab opens. Try the example questions, click a citation link (the quote is highlighted on the real
handbook page), and open the **Results** page. It uses your `.env` key locally. Press Ctrl+C in the terminal to stop.

## 2. Commit the search index

The live app can't rebuild the index on every start (embedding 5,550 chunks takes minutes), so we ship it
with the code: about 16 MB. `.gitignore` now allows these two folders:

```powershell
git add data/processed/chunks.jsonl data/index
git add .
git status                          # .env and data/cache must NOT be listed
git commit -m "Add Streamlit app and bundled search index"
git push
```

If you ever re-chunk or re-embed, commit the new files again so the live app matches your results.

## 3. Deploy (free)

1. Go to [share.streamlit.io](https://share.streamlit.io) and **sign in with GitHub**.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Repository: `Hammad449/Rag-Pipeline-with-Hybrid-Search`, branch: `main`, main file: `streamlit_app.py`.
4. Open **Advanced settings**:
   - Python version: **3.12**
   - Secrets: paste this, with your real key between the quotes:
     ```toml
     LLM_API_KEY = "your-gemini-key"
     LLM_MODEL = "gemini-flash-lite-latest"
     ```
     Secrets are stored privately by Streamlit, never in your repo.
5. Click **Deploy**. The first build takes a few minutes; the first question after a start takes ~1 minute
   longer while the embedding model downloads.

Free apps sleep after 12 hours without visitors; anyone who opens the link can wake it up with one click.

## 4. Polish the README (this is what recruiters see)

1. Replace the `Live demo` line at the top of `README.md` with your URL.
2. On GitHub, click the gear next to **About** and paste the URL there too.
3. Optional: add a screenshot of an answer with verified citations to the README.
4. If you run new experiments, regenerate the chart with `python scripts/plot_results.py` and update the tables.

## Protecting your free quota

The app allows 20 questions per visitor session and reuses cached answers for repeated questions.
If your Gemini quota runs out, visitors see a "try again later" message instead of an error.

## Check your understanding

1. Why do we commit the index instead of building it when the app starts?
2. Why does the API key go in Streamlit secrets instead of the repo or `requirements.txt`?
3. What does `@st.cache_resource` do for `load_retriever()`, and what would happen without it?
4. The live app sleeps after 12 hours. What does the first visitor after that experience, and why?
5. If someone asks how you know the app works, what numbers do you show, and what are their limits?
