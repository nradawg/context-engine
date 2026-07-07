"""A deterministic, dependency-free token counter.

Real tokenizers (tiktoken, the Anthropic tokenizer) need model-specific vocab
files and, often, a network round-trip. For budgeting logic we only need a stable,
monotonic proxy for "how big is this text", so we count whitespace-delimited words.
It is deterministic, installs nowhere, and orders texts by size the same way a real
tokenizer does — which is all the budget trimmer relies on.
"""

from __future__ import annotations


def count_tokens(text: str) -> int:
    """Return the number of whitespace-delimited tokens in ``text``."""
    return len(text.split())


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Return the longest prefix of ``text`` with at most ``max_tokens`` tokens.

    Whitespace is normalized to single spaces in the returned prefix. A
    non-positive budget yields the empty string.
    """
    if max_tokens <= 0:
        return ""
    tokens = text.split()
    if len(tokens) <= max_tokens:
        return " ".join(tokens)
    return " ".join(tokens[:max_tokens])
