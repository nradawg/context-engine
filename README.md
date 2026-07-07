# context-engine

![CI](https://github.com/nradawg/context-engine/actions/workflows/ci.yml/badge.svg)

**A context assembler that retrieves, tiers memory, and compresses the tail so the answer survives a fixed token budget — "context engineering replaced prompt engineering," in code.**

## Why this exists

The 2026 consensus is that the lever on LLM quality moved from wording the prompt to *engineering the context*: deciding, under a hard token budget, which facts, which turns of history, and which compressed summaries actually go into the window. The failure mode is mundane and everywhere — you stuff the whole document store and the whole chat log into the request, the window overflows, and the one line that answers the question gets truncated away. This library treats the window as a budget-allocation problem: retrieve what's relevant, keep recent turns verbatim, compress older ones, and fit the pieces by priority so the highest-value content is the last thing to be dropped.

## What it does

- **Lexical retrieval, no embeddings.** Ranks a chunked document store against the query by Jaccard overlap on word tokens — fully offline, no vector DB, deterministic tie-breaks.
- **Two-tier memory.** Recent turns are kept verbatim (short-term); older turns are compressed into a single summary via the LLM (long-term), so history stops growing without bound.
- **Priority budget trimmer.** Fits everything into a max-token budget by priority — retrieved facts > short-term memory > long-term summary > system — dropping or truncating the lowest priority first.
- **Deterministic tokenizer.** A dependency-free `count_tokens` (whitespace words) so budgeting installs anywhere and never hits the network.
- **Offline-first.** Ships a deterministic `MockLLM` summarizer, so tests and CI are green with **no API key and no network**. Swap to real Claude with one env var.

## Quickstart

```bash
pip install -e .
python examples/demo.py
```

Output (produced entirely by the offline `MockLLM` on the bundled buried-fact scenario — a 12-chunk store where the answer sits at chunk 8, plus a 10-turn history, under a 120-token budget):

```
=== Context assembly: naive vs engineered (budget = 120 tokens) ===
needed fact: '8443'

approach                  tokens  in_budget  fact_hit
------------------------  ------  ---------  --------
naive: stuff everything   282     n/a        yes
naive: first-fit @budget  120     yes        NO
engineered @budget        106     yes        yes

[+] 'engineered @budget' keeps the answer in 106 tokens, under the 120-token budget.
[!] Under the same budget, naive: first-fit @budget truncated the answer away — the fact was buried past the cutoff.

=== Engineered context window (what the model actually sees) ===
[FACTS]
- In production the payments service listens on port 8443 behind the internal load balancer, terminating TLS at the mesh sidecar.
- The search service caches query results in Redis for ninety seconds.
- Staging mirrors production but scales the database down to a single replica.

[RECENT]
user: A payments request is timing out and I need to reach the service directly.
assistant: Then the exact production port is what you want to confirm first.

[SUMMARY]
Summary of earlier conversation: payments, good, owns, billing, dashboard, staging, hey, picking, call, shift, week, welcome.

[SYSTEM]
You are an on-call SRE assistant. Answer precisely and cite the runbook.
```

Read the middle row: dumping everything and cutting at the budget (**first-fit**) spends all 120 tokens and *still misses the answer* — because the answer was buried past the cutoff. The engineered assembler answers the same query in **106 tokens with the fact intact**. Same budget, opposite outcome. (All numbers above are emitted by the offline `MockLLM` demo, not external benchmarks.)

## How it works / design decisions

- **Retrieval before budgeting.** You cannot fit a 12-chunk store into a tight window, so relevance has to *precede* truncation. Naive first-fit truncates by position and loses buried answers; retrieval reorders by relevance so the answer is the first thing kept, not the first thing cut.
- **Priority, not equality.** Segments carry a rank (facts > short-term > long-term summary > system). The trimmer fills the budget in rank order and truncates/drops from the bottom, so a binding budget degrades gracefully instead of guillotining whatever happened to be last.
- **Compress the tail, keep the head.** Recent turns are verbatim because exact wording drives the live thread; older turns are only needed for gist, so they're summarized. `summarize_turns` refuses to return a summary that isn't actually shorter than the raw turns, so compression can never *cost* tokens.
- **Offline-first by construction.** The `MockLLM` summarizer is deterministic (top salient terms by frequency), so every test asserts on real, reproducible numbers — no flaky network, no key in CI. The deterministic word tokenizer orders texts by size the same way a real tokenizer does, which is all the trimmer needs.

## Using a real model

```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-...      # never commit this; .env is gitignored
export ANTHROPIC_MODEL=claude-opus-4-8   # optional
python examples/demo.py
```

Only the long-term-memory summarizer calls the LLM. The `anthropic` SDK is an optional dependency, imported lazily only when this provider is selected.

## Results / metrics

On the bundled scenario, under an identical 120-token budget, first-fit stuffing scores **fact_hit = NO** while the engineered window scores **fact_hit = yes at 106 tokens** — a smaller window that actually contains the answer. Point it at your own store and history: build a `LexicalRetriever(chunks)` and a `ConversationMemory`, then call `assemble_engineered(query, retriever, memory, budget=..., top_k=..., recent_turns=...)`.

## Roadmap

- Sentence-window and overlap-aware chunking instead of one-chunk-one-fact.
- BM25 / TF-IDF term weighting on top of the current Jaccard scorer.
- A recursive/hierarchical summarizer for very long histories (summaries of summaries).
- Per-segment token accounting exposed in the report (not just totals).
- Pluggable real tokenizers behind the `count_tokens` interface for exact budgeting.

---
MIT © 2026 Nick Raddon
