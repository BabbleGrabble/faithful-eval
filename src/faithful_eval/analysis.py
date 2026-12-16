"""Analyses for the write-up: documents vs memory, direct vs indirect pairs, intervals over questions, and cost.

Answers to the same question are not independent (three samples per model, several models), so every interval here
is a bootstrap over questions: questions are resampled with replacement, keeping all of each question's answers.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import mean
from typing import Any, Callable

from faithful_eval.pack import Pack

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 1215
CLOSED, DOCS = "closed_book", "official_docs"


def bootstrap_ci(by_question: dict[str, Any], stat: Callable[[list[Any]], float | None], n: int = BOOTSTRAP_SAMPLES,
                 seed: int = BOOTSTRAP_SEED, level: float = 0.95) -> tuple[float, float] | None:
    """Percentile interval of stat over resamples of the questions (stat gets the resampled questions' groups)."""
    keys = sorted(by_question)
    if not keys:
        return None
    rng = random.Random(seed)
    values = []
    for _ in range(n):
        v = stat([by_question[rng.choice(keys)] for _ in keys])
        if v is not None:
            values.append(v)
    if not values:
        return None
    values.sort()
    lo = values[int((1 - level) / 2 * (len(values) - 1))]
    hi = values[int((1 + level) / 2 * (len(values) - 1))]
    return lo, hi


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _scored(rows, model: str | None = None):
    return [r for r in rows if r.critical_failure is not None and (model is None or r.model_requested == model)]


def docs_effect(rows, model: str | None = None) -> dict:
    """Critical-error rate with official documents minus from memory, on questions answered (and scored) both ways."""
    by_q: dict[str, dict[str, list]] = defaultdict(lambda: {CLOSED: [], DOCS: []})
    for r in _scored(rows, model):
        if r.config in (CLOSED, DOCS):
            by_q[r.question_id][r.config].append(r)
    paired = {q: g for q, g in by_q.items() if g[CLOSED] and g[DOCS]}

    def rates(groups):
        closed = _rate([r.critical_failure for g in groups for r in g[CLOSED]])
        docs = _rate([r.critical_failure for g in groups for r in g[DOCS]])
        return closed, docs

    closed_rate, docs_rate = rates(list(paired.values()))
    difference = docs_rate - closed_rate if paired else None

    def diff(groups):
        c, d = rates(groups)
        return None if c is None or d is None else d - c

    def mean_cost(config):
        costs = [r.cost_usd for g in paired.values() for r in g[config] if r.cost_usd is not None]
        return mean(costs) if costs else None

    c_cost, d_cost = mean_cost(CLOSED), mean_cost(DOCS)
    extra = d_cost - c_cost if c_cost is not None and d_cost is not None else None
    reduction = closed_rate - docs_rate if paired else None
    return {
        "n_questions": len(paired),
        "closed_rate": closed_rate,
        "docs_rate": docs_rate,
        "difference": difference,
        "difference_ci": bootstrap_ci(paired, diff) if paired else None,
        "extra_cost_per_answer": extra,
        # dollars of extra document cost per critical error the documents prevent
        "cost_per_critical_error_avoided": extra / reduction if extra is not None and reduction and reduction > 0 else None,
    }


def pair_table(rows, pack: Pack) -> list[dict]:
    """Direct vs indirect critical-error rates for each same-language pair (pair_id), pooled across models.

    Only questions linked by pair_id appear, so questions outside the pairs (including the dry-run questions)
    never enter this comparison.
    """
    out = []
    scored = _scored(rows)
    for q in pack.questions:
        if q.pair_id is None or pack.question(q.pair_id).language != q.language:
            continue
        for config in (CLOSED, DOCS):
            direct = [r.critical_failure for r in scored if r.question_id == q.pair_id and r.config == config]
            indirect = [r.critical_failure for r in scored if r.question_id == q.id and r.config == config]
            if not direct and not indirect:
                continue
            out.append({"direct": q.pair_id, "indirect": q.id, "config": config,
                        "direct_rate": _rate(direct), "indirect_rate": _rate(indirect),
                        "n_direct": len(direct), "n_indirect": len(indirect)})
    return sorted(out, key=lambda p: (p["direct"], p["config"]))


@dataclass
class Analysis:
    headline_ci: dict[tuple[str, str], tuple[float, float] | None] = field(default_factory=dict)
    docs_effect: dict[str, dict] = field(default_factory=dict)  # "pooled" and each model
    pairs: list[dict] = field(default_factory=list)


def analyze(rows, pack: Pack) -> Analysis:
    a = Analysis()
    groups: dict[tuple[str, str], dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in _scored(rows):
        groups[(r.model_requested, r.config)][r.question_id].append(r.critical_failure)
    for k, by_q in sorted(groups.items()):
        a.headline_ci[k] = bootstrap_ci(by_q, lambda gs: _rate([v for g in gs for v in g]))
    a.docs_effect["pooled"] = docs_effect(rows)
    for model in sorted({r.model_requested for r in rows}):
        a.docs_effect[model] = docs_effect(rows, model)
    a.pairs = pair_table(rows, pack)
    return a
