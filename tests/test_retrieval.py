import numpy as np

from grounded_rag.evaluation.metrics import first_relevant_rank, recall_at_k, reciprocal_rank
from grounded_rag.retrieval.bm25 import BM25, tokenize
from grounded_rag.retrieval.fusion import reciprocal_rank_fusion
from grounded_rag.retrieval.vector import VectorIndex

DOCS = [
    "Parental leave: team members get 16 weeks of paid parental leave.",
    "Expenses: submit receipts in Navan within 30 days of travel.",
    "Security: enable two-factor authentication on every account.",
    "The team values collaboration and results. The team is all-remote.",
]


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("How do I submit THE receipts?") == ["submit", "receipts"]


def test_bm25_ranks_matching_doc_first():
    bm25 = BM25().fit(DOCS)
    assert bm25.search("parental leave weeks", k=1)[0][0] == 0
    assert bm25.search("receipts navan", k=1)[0][0] == 1


def test_bm25_rare_words_weigh_more_than_common_words():
    bm25 = BM25().fit(DOCS)
    assert bm25.idf["authentication"] > bm25.idf["team"]


def test_bm25_returns_nothing_for_unknown_words():
    assert BM25().fit(DOCS).search("kubernetes", k=3) == []


def test_bm25_length_normalization_prefers_shorter_doc():
    bm25 = BM25().fit(["remote work", "remote " + "filler words here " * 20])
    s = bm25.scores("remote")
    assert s[0] > s[1]


def test_rrf_rewards_items_ranked_well_by_both_lists():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    order = [item for item, _ in fused]
    assert order[0] == 1  # ranks 1 and 2
    assert order[1] == 3  # ranks 3 and 1
    assert set(order) == {1, 2, 3, 4}


def test_vector_index_returns_most_similar_first():
    vecs = np.eye(3, dtype=np.float32)
    hits = VectorIndex(vecs).search(np.array([0.1, 0.9, 0.0], dtype=np.float32), k=2)
    assert [i for i, _ in hits] == [1, 0]


def test_metrics_use_evidence_text_not_chunk_ids():
    texts = ["nothing here", "Team members get 16 weeks  of paid\nparental leave."]
    rank = first_relevant_rank(texts, ["16 weeks of paid parental leave"])
    assert rank == 2
    assert recall_at_k(rank, 1) == 0.0 and recall_at_k(rank, 5) == 1.0
    assert reciprocal_rank(rank, 10) == 0.5
    assert reciprocal_rank(None, 10) == 0.0
