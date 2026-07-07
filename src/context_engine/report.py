"""Plain-text table rendering for the before/after context comparison."""

from __future__ import annotations

from dataclasses import dataclass

from .assembler import AssembledContext


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep = "  ".join("-" * widths[i] for i in range(len(headers)))
    body = "\n".join("  ".join(c.ljust(widths[i]) for i, c in enumerate(row)) for row in rows)
    return f"{line}\n{sep}\n{body}"


@dataclass
class ComparisonRow:
    """One approach's outcome in the before/after table."""

    approach: str
    context: AssembledContext
    budget: int | None
    fact: str

    @property
    def within_budget(self) -> bool:
        return self.budget is None or self.context.token_count <= self.budget

    @property
    def fact_hit(self) -> bool:
        return self.context.contains(self.fact)

    def as_row(self) -> list[str]:
        if self.budget is None:
            in_budget = "n/a"
        else:
            in_budget = "yes" if self.within_budget else "NO"
        return [
            self.approach,
            str(self.context.token_count),
            in_budget,
            "yes" if self.fact_hit else "NO",
        ]


def render_comparison(rows: list[ComparisonRow], budget: int, fact: str) -> str:
    parts = [
        f"=== Context assembly: naive vs engineered (budget = {budget} tokens) ===",
        f"needed fact: {fact!r}",
        "",
        _table(
            ["approach", "tokens", "in_budget", "fact_hit"],
            [r.as_row() for r in rows],
        ),
    ]
    engineered = next(
        (r for r in rows if r.budget is not None and r.within_budget and r.fact_hit), None
    )
    if engineered is not None:
        parts.append(
            f"\n[+] '{engineered.approach}' keeps the answer in "
            f"{engineered.context.token_count} tokens, under the {budget}-token budget."
        )
    dropped = [r for r in rows if r.within_budget and not r.fact_hit]
    if dropped:
        names = ", ".join(r.approach for r in dropped)
        parts.append(
            f"[!] Under the same budget, {names} truncated the answer away — "
            "the fact was buried past the cutoff."
        )
    return "\n".join(parts)
