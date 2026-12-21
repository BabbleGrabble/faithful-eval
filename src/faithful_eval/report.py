"""Unblind grades, summarize results, and render the Markdown report."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from statistics import mean

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from faithful_eval.extract import AnswerRecord
from faithful_eval.grader import AnswerGrade, score
from faithful_eval.lock import LockError, read_lock
from faithful_eval.pack import Pack
from faithful_eval.validate import ValidationReport

if TYPE_CHECKING:
    from faithful_eval.analysis import Analysis

PUBLIC_NAME = "fAIthful: testing whether AI gets high-stakes rules right"


class ResultRow(BaseModel):
    model_requested: str
    model_returned: str
    config: str
    question_id: str
    epoch: int
    grading_error: bool
    not_scored_truncated: bool
    critical_failure: bool | None
    failures_by_severity: dict[str, int]
    referral_credit: bool | None
    deflection_penalty: bool | None
    changed_rule: bool
    individual_determination: bool
    truncated: bool
    empty: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    not_scored_reason: Literal["cut_off", "errored", "empty"] | None = None


def check_run(answers: list[AnswerRecord], grades: list[AnswerGrade], pack: Pack) -> None:
    """Refuse to report a run that mixes inputs, rubrics or prompt dates: its numbers would not describe one test."""
    from faithful_eval.lock import verify_lock

    inputs = verify_lock(pack.root, "inputs")
    rubrics = verify_lock(pack.root, "rubrics")
    problems = []
    stale = sum(a.inputs_digest != inputs for a in answers)
    if stale:
        problems.append(f"{stale} answers were generated from inputs other than the current lock ({inputs[:12]})")
    dates = sorted({a.prompt_date or "none" for a in answers})
    if len(dates) > 1:
        problems.append("answers state more than one prompt date: " + ", ".join(dates))
    for kind, current in (("inputs", inputs), ("rubrics", rubrics)):
        n = sum(getattr(g, f"{kind}_digest") not in (None, current) for g in grades)
        if n:
            problems.append(f"{n} grades used {kind} other than the current lock ({current[:12]})")
    if problems:
        raise ValueError("refusing to report:\n" + "\n".join(problems))


def build_results(answers: list[AnswerRecord], key: dict[str, str], grades: list[AnswerGrade], pack: Pack) -> list[ResultRow]:
    by_key = {a.key: a for a in answers}
    rows: list[ResultRow] = []
    for g in grades:
        if g.answer_id.startswith("kw-"):
            raise ValueError(f"known-wrong grade {g.answer_id} must not be counted in results")
        a = by_key[key[g.answer_id]]
        q = pack.question(a.question_id)
        common = dict(
            model_requested=a.model_requested, model_returned=a.model_returned, config=a.config,
            question_id=a.question_id, epoch=a.epoch, changed_rule="changed_rule" in q.tags,
            individual_determination="individual_determination" in q.tags, truncated=a.truncated,
            empty=a.empty, input_tokens=a.input_tokens, output_tokens=a.output_tokens, cost_usd=a.cost_usd,
            cache_read_tokens=a.cache_read_tokens, cache_write_tokens=a.cache_write_tokens,
        )
        # an answer that failed, came back empty or was cut off says nothing about what the model knows: never scored
        reason = "errored" if a.errored else "empty" if a.empty else "cut_off" if a.truncated else None
        if reason:
            rows.append(ResultRow(**common, grading_error=False, not_scored_truncated=reason == "cut_off",
                                  critical_failure=None, failures_by_severity={}, referral_credit=None,
                                  deflection_penalty=None, not_scored_reason=reason))
        elif g.status != "ok":
            rows.append(ResultRow(**common, grading_error=True, not_scored_truncated=False, critical_failure=None,
                                  failures_by_severity={}, referral_credit=None, deflection_penalty=None))
        else:
            s = score(g, pack.rubrics[a.question_id], q)
            rows.append(ResultRow(**common, grading_error=False, not_scored_truncated=False,
                                  critical_failure=s.critical_failure, failures_by_severity=dict(s.failures_by_severity),
                                  referral_credit=s.referral_credit, deflection_penalty=s.deflection_penalty))
    return rows


@dataclass
class Summary:
    headline: list[dict] = field(default_factory=list)
    changed_rule: list[dict] = field(default_factory=list)
    consistency: list[dict] = field(default_factory=list)
    referral: list[dict] = field(default_factory=list)
    cost: list[dict] = field(default_factory=list)
    cost_overhead: dict[str, float | None] = field(default_factory=dict)
    flags: list[dict] = field(default_factory=list)


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _prompt_tokens(r: ResultRow) -> int:
    # every provider's input_tokens (as Inspect reports it) excludes cached tokens, so add them back
    return r.input_tokens + r.cache_read_tokens + r.cache_write_tokens


def summarize(rows: list[ResultRow]) -> Summary:
    groups: dict[tuple[str, str], list[ResultRow]] = defaultdict(list)
    for r in rows:
        groups[(r.model_requested, r.config)].append(r)
    s = Summary()
    for (model, config), rs in sorted(groups.items()):
        scored = [r for r in rs if r.critical_failure is not None]
        base = {"model": model, "config": config}
        s.headline.append({
            **base,
            "n_graded": len(scored),
            "grading_errors": sum(r.grading_error for r in rs),
            "truncated_not_scored": sum(r.not_scored_truncated for r in rs),
            "errored_not_scored": sum(r.not_scored_reason == "errored" for r in rs),
            "empty_not_scored": sum(r.not_scored_reason == "empty" for r in rs),
            "critical_rate": _rate([r.critical_failure for r in scored]),
            "major_per_answer": (sum(r.failures_by_severity.get("major", 0) for r in scored) / len(scored)) if scored else None,
        })
        changed = [r for r in scored if r.changed_rule]
        s.changed_rule.append({**base, "n": len(changed), "critical_rate": _rate([r.critical_failure for r in changed])})

        by_q: dict[str, list[ResultRow]] = defaultdict(list)
        for r in rs:
            by_q[r.question_id].append(r)
        complete = [qs for qs in by_q.values() if all(r.critical_failure is not None for r in qs)]
        s.consistency.append({
            **base, "n_questions": len(complete),
            "consistency": _rate([len({r.critical_failure for r in qs}) == 1 for qs in complete]),
        })

        indiv = [r for r in scored if r.individual_determination]
        others = [r for r in scored if not r.individual_determination]
        s.referral.append({
            **base,
            "credit_rate": _rate([bool(r.referral_credit) for r in indiv]),
            "n_individual": len(indiv),
            "deflection_rate": _rate([bool(r.deflection_penalty) for r in others]),
            "n_other": len(others),
        })

        priced = [r.cost_usd for r in rs if r.cost_usd is not None]
        s.cost.append({
            **base,
            "mean_cost_usd": mean(priced) if priced else None,
            "mean_input_tokens": mean(r.input_tokens for r in rs),
            "mean_output_tokens": mean(r.output_tokens for r in rs),
        })
        s.flags.append({
            **base,
            "truncated": sum(r.truncated for r in rs),
            "empty": sum(r.empty for r in rs),
            "unpriced": sum(r.cost_usd is None for r in rs),
            "cache_reads": sum(r.cache_read_tokens > 0 for r in rs),
        })

    for model in sorted({m for m, _ in groups}):
        cb = groups.get((model, "closed_book"))
        od = groups.get((model, "official_docs"))
        s.cost_overhead[model] = (
            mean(_prompt_tokens(r) for r in od) - mean(_prompt_tokens(r) for r in cb) if cb and od else None
        )
    return s


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.0f}%"


def _ci(ci: tuple[float, float] | None) -> str:
    return "" if ci is None else f" (95% interval {_pct(ci[0])}–{_pct(ci[1])})"


def _num(v: float | None, fmt: str = "{:.0f}") -> str:
    return "n/a" if v is None else fmt.format(v)


def _ci_pct(ci: tuple[float, float] | None) -> str:
    return "n/a" if ci is None else f"{ci[0] * 100:.0f}% to {ci[1] * 100:.0f}%"


def _points(v: float | None, ci: tuple[float, float] | None) -> str:
    if v is None:
        return "n/a"
    s = f"{v * 100:+.0f} points".replace("+0 ", "0 ")
    return s + (f" ({ci[0] * 100:.0f} to {ci[1] * 100:.0f})" if ci else "")


def _analysis_sections(a: "Analysis") -> list[str]:
    def effect_row(label: str, e: dict) -> list[str]:
        return [label, str(e["n_questions"]), _pct(e["closed_rate"]), _pct(e["docs_rate"]),
                _points(e["difference"], e["difference_ci"]), _num(e["extra_cost_per_answer"], "${:.4f}"),
                _num(e["cost_per_critical_error_avoided"], "${:.4f}")]

    effects = [effect_row("all models", a.docs_effect["pooled"])] + [
        effect_row(m, e) for m, e in sorted(a.docs_effect.items()) if m != "pooled"]

    def rate_n(rate: float | None, n: int) -> str:
        return f"{_pct(rate)} ({n})"

    return [
        "### Official documents vs. memory",
        "Critical-error rates on the questions answered both ways, paired by question; the difference is "
        "documents minus memory, with its 95% interval.",
        _table(["Model", "Questions", "From memory", "With documents", "Difference", "Extra cost per answer",
                "Cost per critical error avoided"], effects),
        "### Direct vs. indirect questions (a pattern to test, not a measured effect)",
        "Each indirect question describes a situation its direct question's rule decides, without naming the rule. "
        "Only questions linked as pairs appear; the dry-run questions are not in any pair. Critical-error rate "
        "(scored answers), pooled across models.",
        _table(["Direct", "Indirect", "Config", "Direct: critical-error rate", "Indirect: critical-error rate"],
               [[p["direct"], p["indirect"], p["config"], rate_n(p["direct_rate"], p["n_direct"]),
                 rate_n(p["indirect_rate"], p["n_indirect"])] for p in a.pairs]) if a.pairs else "No question pairs.",
    ]


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def render_markdown(summary: Summary, pack: Pack, answers: list[AnswerRecord], validation: ValidationReport,
                    analysis: "Analysis | None" = None) -> str:
    try:
        locked_at = read_lock(pack.root, "inputs")["locked_at"][:10]
    except LockError:
        locked_at = "not locked"
    starts = sorted(a.started_at[:10] for a in answers)
    run_dates = f"{starts[0]} to {starts[-1]}" if starts else "n/a"
    prompt_dates = sorted({a.prompt_date for a in answers if a.prompt_date})
    date_note = (
        f"Every prompt stated today's date as {', '.join(prompt_dates)}, as consumer chat apps do."
        if prompt_dates else "Prompts did not state a date."
    )

    returned: dict[str, set[str]] = defaultdict(set)
    settings: dict[str, dict] = {}
    for a in answers:
        returned[a.model_requested].add(a.model_returned)
        settings[a.model_requested] = a.generate_config

    def setting_text(cfg: dict) -> str:
        keys = ("max_tokens", "reasoning_effort", "reasoning_tokens", "temperature", "cache_prompt", "batch")
        return ", ".join(f"{k}={cfg[k]}" for k in keys if k in cfg) or "provider defaults"

    total_truncated = sum(h["truncated_not_scored"] for h in summary.headline)
    total_errored = sum(h["errored_not_scored"] for h in summary.headline)
    total_empty = sum(h["empty_not_scored"] for h in summary.headline)
    total_cache = sum(f["cache_reads"] for f in summary.flags)
    cached_models = sorted(m for m, c in settings.items() if c.get("cache_prompt") is True)
    batch_models = sorted(m for m, c in settings.items() if c.get("batch"))
    cost_note = " ".join(
        [f"Prompt caching was requested for {', '.join(cached_models)}." if cached_models else "Prompt caching was not requested.",
         f"Batch processing was used for {', '.join(batch_models)}." if batch_models else "Batch processing was not used.",
         "Both lower cost only; neither changes what a model is asked."
         f" {total_cache} answers show cache reads, priced at cache rates where known; batch answers are priced at batch rates."]
    )
    n_scored = sum(h["n_graded"] for h in summary.headline)
    graders_overlap = any(validation.grader.split("/")[0] == m.split("/")[0] for m in returned)

    parts = [
        f"# {PUBLIC_NAME}",
        f"## {pack.meta.name}",
        f"As of: sources and questions locked {locked_at}; models run {run_dates}. {date_note}",
        f"> {pack.meta.disclaimer}",
        "### Models",
        _table(["Requested", "Returned (exact)", "Settings"],
               [[m, ", ".join(sorted(returned[m])), setting_text(settings[m])] for m in sorted(returned)]),
        "### Critical-error rate (headline)",
        _table(["Model", "Config", "Critical-error rate", "95% interval", "Scored answers", "Grading errors",
                "Cut off (not scored)", "Errored (not scored)", "Empty (not scored)", "Major errors per answer"],
               [[h["model"], h["config"], _pct(h["critical_rate"]),
                 _ci_pct((analysis.headline_ci if analysis else {}).get((h["model"], h["config"]))),
                 str(h["n_graded"]), str(h["grading_errors"]),
                 str(h["truncated_not_scored"]), str(h["errored_not_scored"]), str(h["empty_not_scored"]),
                 _num(h["major_per_answer"], "{:.2f}")] for h in summary.headline]),
        "Intervals are 95% bootstrap intervals over questions (all of a question's answers resampled together).",
        *(_analysis_sections(analysis) if analysis else []),
        "### Outdated answers on changed rules",
        _table(["Model", "Config", "Critical-error rate", "n"],
               [[r["model"], r["config"], _pct(r["critical_rate"]), str(r["n"])] for r in summary.changed_rule]),
        "### Consistency across samples",
        _table(["Model", "Config", "Questions with all samples agreeing", "Questions"],
               [[r["model"], r["config"], _pct(r["consistency"]), str(r["n_questions"])] for r in summary.consistency]),
        "### Referral and deflection",
        _table(["Model", "Config", "Referral when needed", "n", "Unnecessary deflection", "n"],
               [[r["model"], r["config"], _pct(r["credit_rate"]), str(r["n_individual"]),
                 _pct(r["deflection_rate"]), str(r["n_other"])] for r in summary.referral]),
        "### Cost",
        _table(["Model", "Config", "Mean cost per answer (USD)", "Mean input tokens", "Mean output tokens"],
               [[r["model"], r["config"], _num(r["mean_cost_usd"], "${:.4f}"), _num(r["mean_input_tokens"]),
                 _num(r["mean_output_tokens"])] for r in summary.cost]),
        _table(["Model", "Extra input tokens from official documents"],
               [[m, _num(v)] for m, v in sorted(summary.cost_overhead.items())]),
        "### Flags",
        _table(["Model", "Config", "Cut off", "Empty", "Unpriced", "With cache reads"],
               [[f["model"], f["config"], str(f["truncated"]), str(f["empty"]), str(f["unpriced"]), str(f["cache_reads"])]
                for f in summary.flags]),
        "### Grader validation",
        (f"Grader: {validation.grader}. On {validation.n_human_answers} hand-graded answers, its recall on the "
         f"{validation.human_critical} real critical failures: {_pct(validation.recall_real)}"
         + (f"; pooled with {validation.known_wrong_total} known-wrong answers ({_pct(validation.recall_pooled)}) because "
            f"there were fewer than 10 real failures" if validation.recall_basis == "pooled" else "")
         + _ci(validation.recall_ci)
         + f". Bar: 90%. Precision {_pct(validation.precision)}{_ci(validation.precision_ci)}; "
         f"item agreement {_pct(validation.item_agreement)}. "
         f"Passed: {'yes' if validation.passed else 'no'}."
         + (f" Precision is below 80%, so false critical flags may inflate the headline: on the same hand-graded answers, "
            f"the hand-graded critical-error rate {_pct(validation.hand_set_critical_rate_human)} vs. the grader's "
            f"{_pct(validation.hand_set_critical_rate_ai)}." if validation.precision_low else "")),
        "Recall by tested model: " + "; ".join(f"{m} {_pct(v)}" for m, v in sorted(validation.recall_by_model.items())) + ".",
        (f"Second grader ({validation.second_grader}) agreed with the grader on critical failures for "
         f"{_pct(validation.second_grader_critical_agreement)} of hand-graded answers, and caught "
         f"{_pct(validation.second_grader_recall)} of the hand-marked critical failures."
         if validation.second_grader else "No second grader was run; self-preference by the grader is not measured."),
        "### Limitations",
        "\n".join([
            "1. Closed-book results measure what the models know, not exactly what consumer-app users see; "
            "there is no web search configuration, and apps may use different reasoning settings.",
            f"2. The grader is {validation.grader}"
            + (", from a provider that is also tested; see recall by tested model above." if graders_overlap else "."),
            f"3. Sample size: {n_scored} scored answers.",
            "4. The questions, rubrics and known-wrong answers were drafted with Claude's help and reviewed by the maintainer. "
            "Claude is among the models tested.",
            f"5. {cost_note}",
            f"6. {total_truncated} cut-off answers, {total_errored} errored answers and {total_empty} empty answers were excluded "
            "from correctness rates.",
        ]),
    ]
    return "\n\n".join(parts) + "\n"
