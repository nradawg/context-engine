"""A lexical top-k retriever over a chunked document store.

No embeddings, no external index — similarity is Jaccard overlap on lowercased word
tokens. That is deliberately simple and fully offline, yet enough to surface the one
chunk that answers a query out of a store full of distractors, which is the behavior
the assembler needs to demonstrate context engineering beating naive stuffing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> set[str]:
    """Lowercase word/number tokens as a set (for overlap scoring)."""
    return set(_TOKEN_RE.findall(text.lower()))


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two token sets; 0.0 if either is empty."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class Chunk:
    """One unit of retrievable text from the document store."""

    id: str
    text: str


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk paired with its relevance score for a given query."""

    chunk: Chunk
    score: float


class LexicalRetriever:
    """Rank stored chunks against a query by lexical (Jaccard) overlap."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self._token_cache = {c.id: tokenize(c.text) for c in self.chunks}

    def score_all(self, query: str) -> list[ScoredChunk]:
        """Score every chunk against ``query``, highest first.

        Ties are broken by original store order so results are fully deterministic.
        """
        q = tokenize(query)
        scored = [
            ScoredChunk(chunk=c, score=jaccard(q, self._token_cache[c.id])) for c in self.chunks
        ]
        order = {c.id: i for i, c in enumerate(self.chunks)}
        scored.sort(key=lambda s: (-s.score, order[s.chunk.id]))
        return scored

    def retrieve(self, query: str, k: int = 3) -> list[ScoredChunk]:
        """Return the top-``k`` chunks with a non-zero score."""
        if k <= 0:
            return []
        return [s for s in self.score_all(query) if s.score > 0.0][:k]
