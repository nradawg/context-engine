"""Assemble the best context under a fixed token budget.

This is the payoff module. Given a query, a document store, and a conversation
history, it produces a context window in two ways so they can be compared:

- :func:`assemble_naive` — the "just stuff everything" baseline. Concatenate the
  system preamble, the full verbatim history, and every document chunk in store
  order. Optionally hard-truncate to a budget (first-fit), which is what happens
  in practice when the window overflows: the tail — often the answer — is cut.

- :func:`assemble_engineered` — retrieve the top-k relevant chunks, keep only the
  recent turns verbatim, compress older turns to a summary, then fit the pieces by
  priority so the highest-value content survives the budget.

Priority (highest first): retrieved facts > short-term memory > long-term summary
> system preamble. When the budget binds, the *lowest* priority is trimmed first.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .memory import ConversationMemory, summarize_turns
from .retriever import LexicalRetriever
from .tokenizer import count_tokens, truncate_to_tokens

# Priority ranks: lower number == higher priority == kept first.
PRIORITY_FACTS = 1
PRIORITY_SHORT_TERM = 2
PRIORITY_LONG_TERM = 3
PRIORITY_SYSTEM = 4


@dataclass(frozen=True)
class Segment:
    """A labeled piece of candidate context with a priority rank."""

    name: str
    text: str
    priority: int
    truncated: bool = False

    @property
    def tokens(self) -> int:
        return count_tokens(self.text)


@dataclass
class AssembledContext:
    """The final assembled window plus the segments that composed it."""

    text: str
    segments: list[Segment] = field(default_factory=list)

    @property
    def token_count(self) -> int:
        return count_tokens(self.text)

    def contains(self, needle: str) -> bool:
        """Case-insensitive check that the needed fact made it into the window."""
        return needle.lower() in self.text.lower()


def contains_fact(context: AssembledContext, fact: str) -> bool:
    """Free-function form of :meth:`AssembledContext.contains`."""
    return context.contains(fact)


def _join(segments: list[Segment]) -> str:
    return "\n\n".join(f"[{s.name}]\n{s.text}" for s in segments if s.text)


def _trim(segments: list[Segment], budget: int) -> list[Segment]:
    """Fit segments into ``budget`` tokens, dropping/truncating lowest priority first.

    Segments are considered in priority order. Each is included whole if it fits in
    the remaining budget; otherwise it is truncated to whatever budget is left (and
    marked ``truncated``). Once budget is exhausted, remaining segments are dropped.
    The returned list preserves priority order.
    """
    included: list[Segment] = []
    used = 0
    header_cost = 3  # rough allowance for the "[NAME]\n" label + joiner whitespace
    for seg in sorted(segments, key=lambda s: s.priority):
        remaining = budget - used
        if remaining <= 0:
            break
        cost = seg.tokens + header_cost
        if cost <= remaining:
            included.append(seg)
            used += cost
        else:
            room = remaining - header_cost
            if room <= 0:
                break
            truncated = truncate_to_tokens(seg.text, room)
            if truncated:
                included.append(replace(seg, text=truncated, truncated=True))
                used += count_tokens(truncated) + header_cost
            break
    return included


def assemble_naive(
    query: str,
    retriever: LexicalRetriever,
    memory: ConversationMemory,
    *,
    system: str = "",
    budget: int | None = None,
) -> AssembledContext:
    """Stuff system + full history + all chunks in store order; optionally truncate."""
    segments: list[Segment] = []
    if system:
        segments.append(Segment("SYSTEM", system, PRIORITY_SYSTEM))
    history = memory.render_all()
    if history:
        segments.append(Segment("HISTORY", history, PRIORITY_SHORT_TERM))
    docs = "\n".join(c.text for c in retriever.chunks)
    if docs:
        segments.append(Segment("DOCS", docs, PRIORITY_FACTS))

    text = _join(segments)
    if budget is not None:
        text = truncate_to_tokens(text, budget)
    return AssembledContext(text=text, segments=segments)


def assemble_engineered(
    query: str,
    retriever: LexicalRetriever,
    memory: ConversationMemory,
    *,
    budget: int,
    llm=None,
    system: str = "",
    top_k: int = 3,
    recent_turns: int = 2,
) -> AssembledContext:
    """Retrieve, tier memory, compress the tail, and fit to ``budget`` by priority."""
    segments: list[Segment] = []

    retrieved = retriever.retrieve(query, k=top_k)
    if retrieved:
        facts = "\n".join(f"- {s.chunk.text}" for s in retrieved)
        segments.append(Segment("FACTS", facts, PRIORITY_FACTS))

    recent = memory.recent(recent_turns)
    if recent:
        segments.append(Segment("RECENT", memory.render(recent), PRIORITY_SHORT_TERM))

    older = memory.older(recent_turns)
    if older:
        summary = summarize_turns(older, llm=llm)
        if summary:
            segments.append(Segment("SUMMARY", summary, PRIORITY_LONG_TERM))

    if system:
        segments.append(Segment("SYSTEM", system, PRIORITY_SYSTEM))

    kept = _trim(segments, budget)
    return AssembledContext(text=_join(kept), segments=kept)
