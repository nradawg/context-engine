"""LLM provider abstraction.

The whole engine is offline-first: by default it uses :class:`MockLLM`, a
deterministic, network-free provider so tests and CI are reproducible and green
without any API key. Set ``LLM_PROVIDER=anthropic`` (plus ``ANTHROPIC_API_KEY``)
to route the long-term-memory summarizer at a real Claude model instead.

The one place the engine calls an LLM is compressing older conversation turns
into a short long-term summary. :class:`MockLLM` therefore recognizes a
``SUMMARIZE:`` block and returns a deterministic, genuinely shorter digest of it.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from typing import Protocol

DEFAULT_ANTHROPIC_MODEL = "claude-opus-4-8"

_WORD_RE = re.compile(r"[a-z0-9]+")

# Closed-class words that carry little topical signal; dropped from mock summaries.
_STOPWORDS = frozenset(
    """a an and the of to in on at for with is are was were be been being this that these those
    it its as by from or but if then so we you i he she they them our your their my me us do does
    did have has had will would can could should may might must not no yes about into over under
    up down out off just than too very more most some any all what which who whom how when where
    why user assistant said says say ask asked told tell also okay ok please thanks""".split()
)


class LLM(Protocol):
    """Minimal completion interface every provider implements."""

    def complete(self, prompt: str, **kwargs) -> str:  # pragma: no cover - protocol
        ...


class MockLLM:
    """Deterministic, offline model stand-in.

    For summarization prompts (which embed a ``SUMMARIZE:`` block) it extracts the
    most salient content words from the older turns and returns a compact digest,
    strictly shorter than the input. This makes the compression demo real: the
    long-term summary costs a fraction of the tokens the raw turns would.
    """

    def complete(self, prompt: str, **kwargs) -> str:
        block = _extract_block(prompt, "SUMMARIZE")
        if block is not None:
            return self._summarize(block, kwargs.get("max_terms", 12))
        # Non-summary prompt: return a stable canned answer keyed on the prompt hash.
        digest = hashlib.sha256(prompt.encode()).hexdigest()[:8]
        return f"[mock-response {digest}]"

    @staticmethod
    def _summarize(text: str, max_terms: int = 12) -> str:
        words = _WORD_RE.findall(text.lower())
        salient = [w for w in words if len(w) > 2 and w not in _STOPWORDS]
        if not salient:
            return "Summary of earlier conversation: (no salient content)."
        counts = Counter(salient)
        # Deterministic ranking: frequency desc, then first-appearance order.
        ordered = sorted(dict.fromkeys(salient), key=lambda w: (-counts[w], salient.index(w)))
        top = ordered[:max_terms]
        return "Summary of earlier conversation: " + ", ".join(top) + "."


class AnthropicLLM:
    """Real Claude provider. The SDK is imported lazily so it stays optional."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self._api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for the anthropic provider.")

    def complete(self, prompt: str, **kwargs) -> str:
        import anthropic  # lazy: only needed when actually calling a real model

        client = anthropic.Anthropic(api_key=self._api_key)
        msg = client.messages.create(
            model=self.model,
            max_tokens=kwargs.get("max_tokens", 256),
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


def get_llm(provider: str | None = None) -> LLM:
    """Return the configured provider. Defaults to the offline MockLLM."""
    provider = provider or os.environ.get("LLM_PROVIDER", "mock")
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "mock":
        return MockLLM()
    raise ValueError(f"Unknown LLM provider: {provider!r}")


def _extract_block(prompt: str, label: str) -> str | None:
    """Pull the text following ``LABEL:`` up to the next all-caps label or end."""
    match = re.search(rf"{label}:\s*(.*?)(?:\n[A-Z]+:|\Z)", prompt, re.DOTALL)
    return match.group(1).strip() if match else None
