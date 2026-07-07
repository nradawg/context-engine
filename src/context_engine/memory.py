"""Conversation memory split into two tiers.

- **Short-term memory**: the most recent turns, kept verbatim because they carry the
  live thread of the conversation and small wording changes matter.
- **Long-term memory**: everything older, compressed by the LLM into a single short
  summary. Older turns are usually only needed for gist, so trading their fidelity for
  tokens is the right call — and it is what frees budget for retrieved facts.
"""

from __future__ import annotations

from dataclasses import dataclass

from .llm import LLM, get_llm
from .tokenizer import count_tokens


@dataclass(frozen=True)
class Turn:
    """A single conversation turn."""

    role: str
    text: str

    def render(self) -> str:
        return f"{self.role}: {self.text}"


class ConversationMemory:
    """An ordered log of turns with recent/older tier accessors."""

    def __init__(self, turns: list[Turn] | None = None) -> None:
        self.turns: list[Turn] = list(turns or [])

    def add(self, role: str, text: str) -> None:
        self.turns.append(Turn(role, text))

    def recent(self, n: int) -> list[Turn]:
        """The last ``n`` turns (short-term memory)."""
        if n <= 0:
            return []
        return self.turns[-n:]

    def older(self, keep_recent: int) -> list[Turn]:
        """Every turn except the last ``keep_recent`` (long-term memory)."""
        if keep_recent <= 0:
            return list(self.turns)
        return self.turns[:-keep_recent] if len(self.turns) > keep_recent else []

    def render_all(self) -> str:
        return "\n".join(t.render() for t in self.turns)

    def render(self, turns: list[Turn]) -> str:
        return "\n".join(t.render() for t in turns)


def summarize_turns(turns: list[Turn], llm: LLM | None = None) -> str:
    """Compress older turns into a single short summary via the LLM.

    Returns an empty string when there is nothing to summarize. The result is
    guaranteed shorter than the input under :class:`~context_engine.llm.MockLLM`;
    if a real model somehow returns something longer, we keep the raw turns instead
    so summarization can never *cost* tokens.
    """
    if not turns:
        return ""
    llm = llm or get_llm()
    rendered = "\n".join(t.render() for t in turns)
    prompt = (
        "Compress the earlier conversation below into a few key facts and entities, "
        "preserving names, numbers, and decisions.\n\n"
        f"SUMMARIZE:\n{rendered}"
    )
    summary = llm.complete(prompt).strip()
    if not summary or count_tokens(summary) >= count_tokens(rendered):
        return rendered
    return summary
