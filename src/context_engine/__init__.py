"""context-engine: dynamic context assembly with memory tiers and token budgeting."""

from .assembler import (
    AssembledContext,
    Segment,
    assemble_engineered,
    assemble_naive,
    contains_fact,
)
from .llm import MockLLM, get_llm
from .memory import ConversationMemory, Turn, summarize_turns
from .report import ComparisonRow, render_comparison
from .retriever import Chunk, LexicalRetriever, ScoredChunk, jaccard, tokenize
from .tokenizer import count_tokens, truncate_to_tokens

__version__ = "0.1.0"

__all__ = [
    "AssembledContext",
    "Segment",
    "assemble_engineered",
    "assemble_naive",
    "contains_fact",
    "MockLLM",
    "get_llm",
    "ConversationMemory",
    "Turn",
    "summarize_turns",
    "ComparisonRow",
    "render_comparison",
    "Chunk",
    "LexicalRetriever",
    "ScoredChunk",
    "jaccard",
    "tokenize",
    "count_tokens",
    "truncate_to_tokens",
]
