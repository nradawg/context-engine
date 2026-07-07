from __future__ import annotations

import pytest

from context_engine import (
    Chunk,
    ConversationMemory,
    LexicalRetriever,
    MockLLM,
    assemble_engineered,
    assemble_naive,
    contains_fact,
    count_tokens,
    get_llm,
    jaccard,
    summarize_turns,
    tokenize,
    truncate_to_tokens,
)

FACT = "The payments service listens on port 8443 in production."
DOCS = [
    Chunk("d1", "The billing dashboard is built with React and deploys nightly."),
    Chunk("d2", "The auth service issues short-lived JWTs and rotates keys hourly."),
    Chunk("d3", "The search service caches query results in Redis briefly."),
    Chunk("d4", FACT),
    Chunk("d5", "Analytics events stream to the warehouse via Kafka topics."),
    Chunk("d6", "The API gateway enforces per-tenant rate limits at the edge."),
]
QUERY = "What port does the payments service listen on in production?"


def _memory(n_turns: int = 8) -> ConversationMemory:
    mem = ConversationMemory()
    for i in range(n_turns):
        mem.add("user", f"turn number {i} about billing dashboards and staging replicas")
        mem.add("assistant", f"acknowledged point {i} regarding the payments deployment topology")
    return mem


# --- tokenizer ---------------------------------------------------------------


def test_count_tokens_is_whitespace_word_count():
    assert count_tokens("one two three") == 3
    assert count_tokens("  padded   spacing  ok ") == 3
    assert count_tokens("") == 0


def test_truncate_to_tokens_keeps_prefix_and_respects_zero():
    assert truncate_to_tokens("a b c d e", 3) == "a b c"
    assert count_tokens(truncate_to_tokens("a b c d e", 3)) == 3
    assert truncate_to_tokens("a b c", 10) == "a b c"
    assert truncate_to_tokens("a b c", 0) == ""


# --- retriever ---------------------------------------------------------------


def test_tokenize_and_jaccard():
    assert tokenize("Port 8443!") == {"port", "8443"}
    assert jaccard({"a", "b"}, {"a", "b"}) == pytest.approx(1.0)
    assert jaccard({"a", "b"}, {"c"}) == 0.0
    assert jaccard(set(), {"a"}) == 0.0


def test_retriever_surfaces_the_answer_chunk_first():
    r = LexicalRetriever(DOCS)
    top = r.retrieve(QUERY, k=3)
    assert top[0].chunk.id == "d4"  # the buried fact ranks first by overlap
    assert top[0].score > 0.0
    assert len(top) <= 3


def test_retriever_respects_k_and_drops_zero_scores():
    r = LexicalRetriever(DOCS)
    assert r.retrieve(QUERY, k=2) == r.retrieve(QUERY, k=2)  # deterministic
    assert len(r.retrieve(QUERY, k=1)) == 1
    assert r.retrieve("completely unrelated aardvark xylophone", k=3) == []
    assert r.retrieve(QUERY, k=0) == []


# --- memory + summarization --------------------------------------------------


def test_memory_tiers_split_recent_from_older():
    mem = _memory(3)  # 6 turns
    assert len(mem.turns) == 6
    assert mem.recent(2) == mem.turns[-2:]
    assert mem.older(2) == mem.turns[:-2]
    assert mem.older(100) == []


def test_mock_summarizer_is_deterministic_and_compresses():
    llm = MockLLM()
    turns = _memory(4).older(2)
    a = summarize_turns(turns, llm=llm)
    b = summarize_turns(turns, llm=llm)
    assert a == b
    raw = "\n".join(t.render() for t in turns)
    assert count_tokens(a) < count_tokens(raw)  # long-term memory is genuinely smaller
    assert summarize_turns([], llm=llm) == ""


def test_get_llm_defaults_to_mock():
    assert isinstance(get_llm(), MockLLM)
    with pytest.raises(ValueError):
        get_llm("nope")


# --- assembler + the payoff --------------------------------------------------


def test_naive_stuff_everything_contains_fact_but_blows_budget():
    r, mem = LexicalRetriever(DOCS), _memory(8)
    ctx = assemble_naive(QUERY, r, mem, system="sys")
    assert ctx.contains("8443")
    assert ctx.token_count > 120  # too big to actually fit a tight window


def test_naive_first_fit_truncates_the_answer_away():
    r, mem = LexicalRetriever(DOCS), _memory(8)
    ctx = assemble_naive(QUERY, r, mem, system="sys", budget=120)
    assert ctx.token_count <= 120
    assert not ctx.contains("8443")  # the buried fact fell past the cutoff


def test_engineered_keeps_the_fact_within_budget():
    r, mem = LexicalRetriever(DOCS), _memory(8)
    ctx = assemble_engineered(QUERY, r, mem, budget=120, system="sys", top_k=3, recent_turns=2)
    assert ctx.token_count <= 120
    assert ctx.contains("8443")
    assert contains_fact(ctx, "8443")


def test_engineered_beats_naive_on_the_same_budget():
    r, mem = LexicalRetriever(DOCS), _memory(8)
    naive = assemble_naive(QUERY, r, mem, system="sys", budget=120)
    eng = assemble_engineered(QUERY, r, mem, budget=120, system="sys", top_k=3, recent_turns=2)
    assert eng.contains("8443") and not naive.contains("8443")


def test_budget_trimmer_drops_lowest_priority_first():
    r, mem = LexicalRetriever(DOCS), _memory(8)
    # A budget large enough only for the top-priority FACTS segment.
    ctx = assemble_engineered(QUERY, r, mem, budget=20, system="sys", top_k=1, recent_turns=2)
    names = {s.name for s in ctx.segments}
    assert "FACTS" in names  # highest priority survives
    assert "SYSTEM" not in names  # lowest priority dropped first
    assert ctx.contains("8443")


def test_engineered_context_stays_under_budget_when_all_tiers_present():
    r, mem = LexicalRetriever(DOCS), _memory(8)
    ctx = assemble_engineered(QUERY, r, mem, budget=200, system="sys", top_k=3, recent_turns=2)
    assert ctx.token_count <= 200
    # With generous budget, all four tiers are represented.
    assert {"FACTS", "RECENT", "SUMMARY", "SYSTEM"} <= {s.name for s in ctx.segments}
