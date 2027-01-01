"""Ask the GitLab Handbook: a grounded RAG demo with verified citations.

Run locally:   streamlit run streamlit_app.py
Deploy:        Streamlit Community Cloud, with LLM_API_KEY and LLM_MODEL in the app's secrets
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # so `grounded_rag` imports without installing the package

from grounded_rag.generation.answer import Answer, answer_question  # noqa: E402
from grounded_rag.generation.llm import LLMClient, LLMConfig  # noqa: E402
from grounded_rag.retrieval.retriever import Retriever  # noqa: E402

REPO_URL = "https://github.com/Hammad449/Rag-Pipeline-with-Hybrid-Search"
MAX_QUESTIONS_PER_SESSION = 20  # protects the free API quota on the public demo
EXAMPLES = [
    "How long do I have to exercise vested stock options after leaving?",
    "Can I take my work laptop on a trip to Cuba?",
    "How is the holiday bonus calculated in France?",
    "What are GitLab's password standards based on?",
    "Can I bring my dog to the office?",
]

st.set_page_config(page_title="Ask the GitLab Handbook", page_icon=":mag:", layout="centered")


# ---------- loading (cached: runs once per server, not once per question) ----------

def _load_secrets_into_env() -> None:
    """On Streamlit Cloud the key lives in st.secrets; locally it lives in .env."""
    try:
        for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "LLM_RPM"):
            if name in st.secrets and not os.getenv(name):
                os.environ[name] = str(st.secrets[name])
    except Exception:  # no secrets file locally: fine, .env is used instead
        pass


@st.cache_resource(show_spinner="Loading the search index and embedding model (first start takes a minute)...")
def load_retriever() -> Retriever:
    return Retriever.from_dir(ROOT / "data" / "index", ROOT / "data" / "processed" / "chunks.jsonl")


@st.cache_resource
def load_llm() -> LLMClient:
    _load_secrets_into_env()
    return LLMClient(LLMConfig.from_env())


# ---------- rendering ----------

def link_citations(answer: Answer) -> str:
    """Turn [S2] in the answer into a link to the highlighted quote, when verified."""
    urls = {c.source: c.url for c in answer.verified_citations}
    return re.sub(r"\[(S\d+)\]",
                  lambda m: f"[[{m.group(1)}]]({urls[m.group(1)]})" if m.group(1) in urls else m.group(0),
                  answer.text)


def render_answer(answer: Answer) -> None:
    if not answer.answerable:
        st.info(answer.text, icon=":material/search_off:")
        if answer.blocked_unsupported:
            st.caption("The model drafted an answer, but none of its quotes matched the sources, "
                       "so it was blocked instead of shown.")
    else:
        st.markdown(link_citations(answer))

    if answer.citations:
        st.subheader("Citations", divider="gray")
        for c in answer.citations:
            with st.container(border=True):
                if c.verified:
                    st.markdown(f":green-badge[:material/check: Verified] **{c.source}** · "
                                f"{' › '.join([c.chunk.title, *c.chunk.heading_path])}")
                    st.markdown(f"> {c.quote}")
                    st.markdown(f"[Open in the handbook with this quote highlighted ↗]({c.url})")
                else:
                    st.markdown(f":red-badge[:material/close: Not verified] **{c.source}**")
                    st.caption(f"Quote not found in that source: “{c.quote}”" if c.quote
                               else "Cited without a quote, so it can't be checked.")

    with st.expander(f"What the search found ({len(answer.sources)} chunks)"):
        for h in answer.sources:
            st.markdown(f"**{h.rank}.** [{' › '.join([h.chunk.title, *h.chunk.heading_path])}]({h.chunk.url})")
            st.caption(h.chunk.text[:300].replace("\n", " ") + ("…" if len(h.chunk.text) > 300 else ""))


def ask_page() -> None:
    st.title("Ask the GitLab Handbook")
    st.write("Answers come **only** from GitLab's public handbook. Every quote is checked against "
             "the source before it's shown, and if nothing supports an answer, the app says so.")

    with st.sidebar:
        st.header("Settings")
        mode = st.radio("Search mode", ["hybrid", "bm25", "vector"], index=0,
                        help="Hybrid merges keyword (BM25) and meaning-based (vector) search.")
        k = st.slider("Chunks given to the model", 3, 10, 8)

    picked = st.pills("Try an example", EXAMPLES, selection_mode="single")
    with st.form("ask", border=False):
        question = st.text_input("Your question", value=picked or "",
                                 placeholder="e.g. How much parental leave do I get in the Netherlands?")
        submitted = st.form_submit_button("Ask", type="primary")

    if not (submitted and question.strip()):
        return
    used = st.session_state.get("questions_asked", 0)
    if used >= MAX_QUESTIONS_PER_SESSION:
        st.warning("You've reached this demo's question limit for now. It runs on a free API quota. "
                   "Clone the repo to run it with your own key.")
        return
    st.session_state["questions_asked"] = used + 1

    try:
        retriever, llm = load_retriever(), load_llm()
    except RuntimeError as e:
        st.error(f"Setup problem: {e}")
        return
    with st.spinner("Searching the handbook and checking citations..."):
        try:
            answer = answer_question(question.strip(), retriever, llm, k=k, mode=mode)
        except Exception as e:  # rate limits, network errors
            if "429" in str(e) or "RateLimit" in type(e).__name__:
                st.warning("The free API quota is used up for the moment. Please try again in a few minutes.")
            else:
                st.error(f"Something went wrong talking to the model: {type(e).__name__}")
            return
    render_answer(answer)


def results_page() -> None:
    st.title("How well does it work?")
    st.write("Every number comes from a fixed benchmark: 48 questions with known answer passages, "
             "plus 5 the handbook can't answer. Each experiment adds a row, so improvements are measured, not guessed.")

    st.subheader("Retrieval: keyword vs. vector vs. hybrid")
    chart = ROOT / "results" / "retrieval_comparison.png"
    if chart.exists():
        st.image(str(chart))
    ret = ROOT / "results" / "experiments.csv"
    if ret.exists():
        df = pd.read_csv(ret)
        st.dataframe(df[["timestamp", "note", "mode", "recall@1", "recall@5", "recall@10", "mrr@10"]],
                     hide_index=True, width="stretch")
    st.caption("recall@k: share of questions whose answer passage is in the top k results. "
               "MRR: rewards ranking the answer first (1.0 = always first).")

    st.subheader("Answers: are they grounded?")
    ans = ROOT / "results" / "answer_experiments.csv"
    if ans.exists():
        df = pd.read_csv(ans)
        st.dataframe(df[["timestamp", "note", "model", "k", "correct_source_rate", "citation_validity",
                         "refusal_accuracy", "answer_rate"]], hide_index=True, width="stretch")
    st.caption("correct_source_rate: answered with a verified quote from the right passage. "
               "citation_validity: quotes that really exist in the cited source. "
               "refusal_accuracy: unanswerable questions correctly refused.")

    st.markdown(f"Code, benchmark and full write-up: [GitHub]({REPO_URL})")


st.navigation([st.Page(ask_page, title="Ask", icon=":material/chat:", default=True),
               st.Page(results_page, title="Results", icon=":material/bar_chart:")]).run()

st.sidebar.caption(f"Built from scratch: BM25 + bge-small embeddings + reciprocal rank fusion, "
                   f"answers by Gemini with verified quotes. [Source code]({REPO_URL}). "
                   "Content: GitLab Handbook © GitLab B.V.")
