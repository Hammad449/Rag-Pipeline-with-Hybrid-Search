import json

from grounded_rag.generation.answer import REFUSAL, answer_question
from grounded_rag.generation.prompt import build_user_prompt, parse_response
from grounded_rag.generation.verify import (cited_source_ids, quote_in_text, text_fragment_url,
                                            verify_citations)
from grounded_rag.retrieval.retriever import Retriever
from grounded_rag.schema import Chunk


def chunk(i, text, heading="Leave"):
    return Chunk(chunk_id=f"d#{i}", doc_id="d", index=i, text=text, char_start=0, char_end=len(text),
                 title="Benefits", heading_path=[heading], url=f"https://h.example/benefits/#{heading.lower().replace(' ', '-')}")


CHUNKS = [
    chunk(0, "Team members in the Netherlands get **16 weeks** of paid parental leave.", "Parental Leave"),
    chunk(1, "Submit expense reports in Navan within 30 days of travel.", "Expenses"),
    chunk(2, "Two-factor authentication is required on every account.", "Security"),
]


class FakeLLM:
    model = "fake"

    def __init__(self, reply: dict | str):
        self.reply = reply if isinstance(reply, str) else json.dumps(reply)
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.reply


def test_prompt_numbers_sources_with_breadcrumbs():
    p = build_user_prompt("How long is leave?", CHUNKS[:2])
    assert "[S1] Benefits > Parental Leave" in p and "[S2] Benefits > Expenses" in p
    assert p.rstrip().endswith("Question: How long is leave?")


def test_parse_response_handles_code_fences_and_chatter():
    raw = 'Sure!\n```json\n{"answerable": true, "answer": "16 weeks [S1].", "citations": [{"source": "[S1]", "quote": "16 weeks"}]}\n```'
    out = parse_response(raw)
    assert out["answerable"] and out["answer"] == "16 weeks [S1]."
    assert out["citations"] == [{"source": "S1", "quote": "16 weeks"}]


def test_parse_response_garbage_means_not_answerable():
    assert parse_response("I think the answer is 42") == {"answerable": False, "answer": "", "citations": []}


def test_quote_matching_ignores_case_whitespace_markdown_and_curly_quotes():
    assert quote_in_text("16 WEEKS of paid\n parental leave", CHUNKS[0].text)
    assert quote_in_text("team members\u2019", "Team members' benefits")
    assert not quote_in_text("20 weeks of paid parental leave", CHUNKS[0].text)
    assert not quote_in_text("the", CHUNKS[0].text)  # too short to prove anything


def test_verify_citations_checks_the_cited_source_not_any_source():
    cits = verify_citations([
        {"source": "S1", "quote": "16 weeks of paid parental leave"},   # right source
        {"source": "S2", "quote": "16 weeks of paid parental leave"},   # real quote, wrong source
        {"source": "S9", "quote": "16 weeks of paid parental leave"},   # source doesn't exist
    ], CHUNKS)
    assert [c.verified for c in cits] == [True, False, False]
    assert cits[0].url.startswith("https://h.example/benefits/#parental-leave:~:text=16%20weeks")
    assert cits[2].chunk is None


def test_cited_source_ids_unique_in_order():
    assert cited_source_ids("A [S2]. B [S1][S2].") == ["S2", "S1"]


def test_text_fragment_url_short_and_long_quotes():
    assert text_fragment_url("https://x.com/p/#sec", "16 weeks") == "https://x.com/p/#sec:~:text=16%20weeks"
    long = "one two three four five six seven eight nine ten eleven twelve"
    assert text_fragment_url("https://x.com/p/", long).endswith(
        "#:~:text=one%20two%20three%20four%20five,eight%20nine%20ten%20eleven%20twelve")


def test_answer_question_end_to_end_with_verified_citation():
    llm = FakeLLM({"answerable": True, "answer": "You get 16 weeks [S1].",
                   "citations": [{"source": "S1", "quote": "16 weeks of paid parental leave"}]})
    ans = answer_question("parental leave netherlands weeks", Retriever(CHUNKS), llm, k=3, mode="bm25")
    assert ans.answerable and ans.text == "You get 16 weeks [S1]."
    assert len(ans.verified_citations) == 1
    assert "Parental Leave" in llm.prompts[0]


def test_answer_is_blocked_when_no_quote_can_be_verified():
    llm = FakeLLM({"answerable": True, "answer": "You get 20 weeks [S1].",
                   "citations": [{"source": "S1", "quote": "20 weeks of paid parental leave"}]})
    ans = answer_question("parental leave weeks", Retriever(CHUNKS), llm, k=3, mode="bm25")
    assert not ans.answerable and ans.blocked_unsupported and ans.text == REFUSAL


def test_model_refusal_is_passed_through():
    llm = FakeLLM({"answerable": False, "answer": "", "citations": []})
    ans = answer_question("office dress code", Retriever(CHUNKS), llm, k=3, mode="bm25")
    assert not ans.answerable and not ans.blocked_unsupported and ans.text == REFUSAL


def test_inline_citation_without_quote_counts_as_unverified():
    llm = FakeLLM({"answerable": True, "answer": "16 weeks [S1], via Navan [S2].",
                   "citations": [{"source": "S1", "quote": "16 weeks of paid parental leave"}]})
    ans = answer_question("parental leave weeks", Retriever(CHUNKS), llm, k=3, mode="bm25")
    assert [c.verified for c in ans.citations] == [True, False]
