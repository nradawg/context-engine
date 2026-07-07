"""Before/after context assembly on a buried-fact scenario, using the offline MockLLM.

    python examples/demo.py

The document store holds one chunk that actually answers the query, buried among
distractors, plus a long conversation history. Under a tight token budget, naive
stuffing truncates the answer away; the engineered assembler retrieves it and fits.
"""

from __future__ import annotations

from context_engine import (
    Chunk,
    ComparisonRow,
    ConversationMemory,
    LexicalRetriever,
    assemble_engineered,
    assemble_naive,
    render_comparison,
)

QUERY = "What port does the payments service listen on in production?"
NEEDED_FACT = "8443"
BUDGET = 120

SYSTEM = "You are an on-call SRE assistant. Answer precisely and cite the runbook."

# A document store: distractors first, the answer buried deep, more distractors after.
DOCS = [
    Chunk("d1", "The billing dashboard is built with React and deploys to the CDN nightly."),
    Chunk("d2", "Staging mirrors production but scales the database down to a single replica."),
    Chunk("d3", "The auth service issues short-lived JWTs and rotates signing keys every hour."),
    Chunk("d4", "Incident retros are filed in the wiki within 48 hours of resolution."),
    Chunk("d5", "The search service caches query results in Redis for ninety seconds."),
    Chunk("d6", "Feature flags are managed centrally and evaluated at the edge for low latency."),
    Chunk("d7", "The notifications worker batches emails and retries with exponential backoff."),
    Chunk(
        "d8",
        "In production the payments service listens on port 8443 behind the internal "
        "load balancer, terminating TLS at the mesh sidecar.",
    ),
    Chunk("d9", "Analytics events are streamed to the warehouse via the Kafka ingestion topic."),
    Chunk("d10", "The image resizer runs as a serverless function triggered by upload events."),
    Chunk("d11", "Database migrations are gated behind a manual approval in the deploy pipeline."),
    Chunk("d12", "The API gateway enforces per-tenant rate limits and strips internal headers."),
]

# A conversation whose older turns only matter for gist and can be compressed.
HISTORY = [
    ("user", "Hey, I'm picking up the payments on-call shift this week."),
    ("assistant", "Welcome aboard. The payments service is the most latency-sensitive one."),
    ("user", "Good to know. Who owns the billing dashboard again?"),
    ("assistant", "The growth team owns the billing dashboard and its nightly CDN deploy."),
    ("user", "And staging — is it a full copy of production?"),
    ("assistant", "Almost; staging scales the database down to a single replica."),
    ("user", "Makes sense. I'll be debugging a connectivity issue shortly."),
    ("assistant", "Sounds good — ping me if you need the network diagram."),
    ("user", "A payments request is timing out and I need to reach the service directly."),
    ("assistant", "Then the exact production port is what you want to confirm first."),
]


def build_scenario() -> tuple[LexicalRetriever, ConversationMemory]:
    retriever = LexicalRetriever(DOCS)
    memory = ConversationMemory()
    for role, text in HISTORY:
        memory.add(role, text)
    return retriever, memory


def main() -> None:
    retriever, memory = build_scenario()

    naive_all = assemble_naive(QUERY, retriever, memory, system=SYSTEM)
    naive_fit = assemble_naive(QUERY, retriever, memory, system=SYSTEM, budget=BUDGET)
    engineered = assemble_engineered(
        QUERY, retriever, memory, budget=BUDGET, system=SYSTEM, top_k=3, recent_turns=2
    )

    rows = [
        ComparisonRow("naive: stuff everything", naive_all, None, NEEDED_FACT),
        ComparisonRow("naive: first-fit @budget", naive_fit, BUDGET, NEEDED_FACT),
        ComparisonRow("engineered @budget", engineered, BUDGET, NEEDED_FACT),
    ]
    print(render_comparison(rows, BUDGET, NEEDED_FACT))

    print("\n=== Engineered context window (what the model actually sees) ===")
    print(engineered.text)


if __name__ == "__main__":
    main()
