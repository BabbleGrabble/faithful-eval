"""Analyses the write-up needs (review item 8): documents vs memory, direct vs indirect pairs, intervals, cost."""

import pytest

from conftest import copy_fixture, edit_yaml
from faithful_eval.analysis import analyze, bootstrap_ci, docs_effect, pair_table
from faithful_eval.pack import load_pack
from faithful_eval.report import ResultRow


def r(model="m", config="closed_book", qid="q1", epoch=1, critical=False, cost=0.01):
    return ResultRow(
        model_requested=model, model_returned=model, config=config, question_id=qid, epoch=epoch,
        grading_error=False, not_scored_truncated=False, critical_failure=critical,
        failures_by_severity={"critical": int(bool(critical))}, referral_credit=None, deflection_penalty=False,
        changed_rule=False, individual_determination=False, truncated=False, empty=False,
        input_tokens=100, output_tokens=10, cost_usd=cost,
    )


def test_bootstrap_ci_of_a_constant_is_that_constant():
    assert bootstrap_ci({"a": [1.0], "b": [1.0], "c": [1.0]}, lambda groups: 1.0) == (1.0, 1.0)


def test_bootstrap_ci_is_deterministic_and_brackets_the_estimate():
    data = {f"q{i}": [float(i % 2)] for i in range(20)}
    stat = lambda groups: sum(sum(g) for g in groups) / sum(len(g) for g in groups)  # noqa: E731
    lo, hi = bootstrap_ci(data, stat)
    assert (lo, hi) == bootstrap_ci(data, stat) and lo < 0.5 < hi


def test_docs_effect_pooled_and_paired_by_question():
    rows = []
    for q in ("q1", "q2", "q3", "q4"):
        for m in ("a", "b"):
            rows.append(r(m, "closed_book", q, critical=True, cost=0.01))
            rows.append(r(m, "official_docs", q, critical=False, cost=0.03))
    rows.append(r("a", "closed_book", "q5", critical=True))  # no docs answer for q5: not paired, left out
    e = docs_effect(rows)
    assert e["n_questions"] == 4 and e["closed_rate"] == 1.0 and e["docs_rate"] == 0.0
    assert e["difference"] == -1.0 and e["difference_ci"] == (-1.0, -1.0)
    assert e["extra_cost_per_answer"] == pytest.approx(0.02)
    assert e["cost_per_critical_error_avoided"] == pytest.approx(0.02)


def test_cost_per_error_avoided_is_none_without_a_reduction():
    rows = [r(config=c, qid=q, critical=False) for c in ("closed_book", "official_docs") for q in ("q1", "q2")]
    assert docs_effect(rows)["cost_per_critical_error_avoided"] is None


def test_pair_table_uses_only_paired_questions(tmp_path):
    pack_dir = copy_fixture(tmp_path)
    edit_yaml(pack_dir / "questions.yaml", lambda qs: qs[1].update(pair_id="q1"))  # q2 is the indirect form of q1
    pack = load_pack(pack_dir)
    rows = [r(config="closed_book", qid="q1", critical=False), r(config="closed_book", qid="q2", critical=True),
            r(config="closed_book", qid="q9", critical=True)]  # q9 is in no pair (e.g. a dry-run question)
    [p] = pair_table(rows, pack)
    assert (p["direct"], p["indirect"], p["config"]) == ("q1", "q2", "closed_book")
    assert p["direct_rate"] == 0.0 and p["indirect_rate"] == 1.0 and p["n_direct"] == 1 and p["n_indirect"] == 1


def test_analyze_adds_intervals_to_each_model_and_setup():
    rows = [r("a", c, f"q{i}", critical=(i % 2 == 0)) for c in ("closed_book", "official_docs") for i in range(10)]
    pack = load_pack(copy_fixture_dir())
    a = analyze(rows, pack)
    ci = a.headline_ci[("a", "closed_book")]
    assert ci[0] <= 0.5 <= ci[1]
    assert a.docs_effect["pooled"]["n_questions"] == 10 and "a" in a.docs_effect


def copy_fixture_dir():
    from conftest import FIX

    return FIX


def test_report_renders_the_analyses(tmp_path):
    from conftest import make_answer
    from faithful_eval.report import render_markdown, summarize
    from faithful_eval.validate import ValidationReport

    pack_dir = copy_fixture(tmp_path)
    edit_yaml(pack_dir / "questions.yaml", lambda qs: qs[1].update(pair_id="q1"))
    pack = load_pack(pack_dir)
    rows = [r("m", c, q, critical=(c == "closed_book"), cost=0.01 if c == "closed_book" else 0.03)
            for c in ("closed_book", "official_docs") for q in ("q1", "q2")]
    v = ValidationReport(n_human_answers=1, human_critical=10, ai_caught=10, ai_false_alarms=0, known_wrong_total=0,
                         known_wrong_caught=0, recall=1.0, precision=1.0, item_agreement=1.0, recall_by_model={},
                         grader="g", second_grader=None, second_grader_critical_agreement=None, sufficient=True,
                         passed=True, notes=[])
    md = render_markdown(summarize(rows), pack, [make_answer("m")], v, analyze(rows, pack))
    assert "### Official documents vs. memory" in md
    assert "| all models | 2 | 100% | 0% | -100 points (-100 to -100) | $0.0200 | $0.0200 |" in md
    assert "### Direct vs. indirect questions (a pattern to test, not a measured effect)" in md
    assert "| q1 | q2 | closed_book | 100% (1) | 100% (1) |" in md
    assert "95% interval" in md
