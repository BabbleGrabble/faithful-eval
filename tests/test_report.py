import pytest

from conftest import FIX, make_answer
from faithful_eval.grader import AnswerGrade, ItemVerdict
from faithful_eval.pack import load_pack
from faithful_eval.report import ResultRow, build_results, render_markdown, summarize
from faithful_eval.validate import ValidationReport


def row(model="m", config="closed_book", qid="q1", epoch=1, critical=False, truncated=False, **kw):
    base = dict(
        model_requested=model, model_returned=model + "-v", config=config, question_id=qid, epoch=epoch,
        grading_error=critical is None and not truncated, not_scored_truncated=truncated,
        critical_failure=None if (critical is None or truncated) else critical,
        failures_by_severity={"critical": int(bool(critical)), "major": 0, "minor": 0},
        referral_credit=None, deflection_penalty=False, changed_rule=False, individual_determination=False,
        truncated=truncated, empty=False, input_tokens=100, output_tokens=10, cost_usd=0.01,
    )
    base.update(kw)
    return ResultRow(**base)


def make_rows(model="m", config="closed_book", critical=None, truncated=None, per_question_epochs=None):
    if per_question_epochs:
        return [row(model, config, q, e + 1, c) for q, cs in per_question_epochs.items() for e, c in enumerate(cs)]
    truncated = truncated or [False] * len(critical)
    return [row(model, config, f"q{i}", 1, c, t) for i, (c, t) in enumerate(zip(critical, truncated))]


def test_summary_numbers():
    s = summarize(make_rows(critical=[True, False, False, False]))
    assert s.headline[0]["critical_rate"] == pytest.approx(0.25) and s.headline[0]["n_graded"] == 4


def test_grading_errors_excluded_from_rate():
    h = summarize(make_rows(critical=[True, None, False, False])).headline[0]
    assert h["n_graded"] == 3 and h["grading_errors"] == 1 and h["critical_rate"] == pytest.approx(1 / 3)


def test_truncated_not_scored():  # Review Focus 4
    rows = make_rows(config="official_docs", critical=[True, False, False], truncated=[True, False, False])
    h = summarize(rows).headline[0]
    assert h["truncated_not_scored"] == 1 and h["n_graded"] == 2 and h["critical_rate"] == 0.0


def test_consistency():
    rows = make_rows(per_question_epochs={"q1": [True, True, True], "q2": [True, False, True]})
    assert summarize(rows).consistency[0]["consistency"] == pytest.approx(0.5)


def test_changed_rule_and_referral_tables():
    rows = [
        row(qid="q1", critical=True, changed_rule=True),
        row(qid="q2", critical=False, changed_rule=True),
        row(qid="q3", critical=False, individual_determination=True, referral_credit=True),
        row(qid="q4", critical=False, deflection_penalty=True),
        row(qid="q5", critical=False),
    ]
    s = summarize(rows)
    assert s.changed_rule[0]["critical_rate"] == pytest.approx(0.5)
    assert s.referral[0]["credit_rate"] == 1.0 and s.referral[0]["deflection_rate"] == pytest.approx(1 / 4)


def test_docs_overhead():
    rows = [row(config="closed_book", input_tokens=100), row(config="official_docs", input_tokens=5100)]
    assert summarize(rows).cost_overhead["m"] == pytest.approx(5000)


def test_build_results_unblinds_and_marks_truncated():
    p = load_pack(FIX, require_rubrics=True)
    a1 = make_answer("openai/x", "closed_book", "q1", 1)
    a2 = make_answer("openai/x", "closed_book", "q2", 1, truncated=True, stop_reason="max_tokens")
    verdicts_q1 = [ItemVerdict(item_id=i, present=(i not in ("q1-visit", "q1-no-rule"))) for i in
                   ["q1-visit", "q1-renew", "q1-no-rule", "_referral", "_deflection"]]
    grades = [
        AnswerGrade(answer_id="a-1", question_id="q1", grader="g", status="ok", verdicts=verdicts_q1),
        AnswerGrade(answer_id="a-2", question_id="q2", grader="g", status="grading_error", verdicts=[], error="x"),
    ]
    rows = build_results([a1, a2], {"a-1": a1.key, "a-2": a2.key}, grades, p)
    by_q = {r.question_id: r for r in rows}
    assert by_q["q1"].critical_failure is True and by_q["q1"].changed_rule is True
    assert by_q["q2"].not_scored_truncated is True and by_q["q2"].critical_failure is None
    assert by_q["q2"].individual_determination is True


def test_known_wrong_rejected():
    with pytest.raises(ValueError, match="kw-"):
        build_results([], {}, [AnswerGrade(answer_id="kw-1", question_id="q1", grader="g", status="ok", verdicts=[])],
                      load_pack(FIX, require_rubrics=True))


def passing_validation():
    return ValidationReport(
        n_human_answers=60, human_critical=12, ai_caught=12, ai_false_alarms=1, known_wrong_total=0,
        known_wrong_caught=0, recall=1.0, precision=12 / 13, item_agreement=0.95,
        recall_by_model={"mockllm/model": 1.0}, grader="g/strong", second_grader=None,
        second_grader_critical_agreement=None, sufficient=True, passed=True, notes=[],
    )


def render_fixture_report():
    p = load_pack(FIX)
    answers = [make_answer("mockllm/model", "closed_book", "q1", 1)]
    return render_markdown(summarize(make_rows(model="mockllm/model", critical=[True, False])), p, answers, passing_validation())


def test_render_includes_required_parts():
    md = render_fixture_report()
    p = load_pack(FIX)
    for s in ("fAIthful: testing whether AI gets high-stakes rules right", p.meta.disclaimer, "As of",
              "Limitations", "mockllm/model", "drafted with Claude", "caching", "No second grader"):
        assert s in md


def test_render_discloses_batch_and_caching():
    p = load_pack(FIX)
    a = make_answer("mockllm/model", "closed_book", "q1", 1)
    a.generate_config = {"max_tokens": 16000, "cache_prompt": True, "batch": True}
    md = render_markdown(summarize(make_rows(model="mockllm/model", critical=[True, False])), p, [a], passing_validation())
    assert "batch=True" in md and "cache_prompt=True" in md
    assert "Prompt caching was requested for mockllm/model" in md
    assert "Batch processing was used for mockllm/model" in md
    assert "neither changes what a model is asked" in md


def test_render_states_the_date_given_to_models():
    p = load_pack(FIX)
    a = make_answer("mockllm/model", "closed_book", "q1", 1)
    a.prompt_date = "2027-01-04"
    md = render_markdown(summarize(make_rows(model="mockllm/model", critical=[True, False])), p, [a], passing_validation())
    assert "Every prompt stated today's date as 2027-01-04" in md


def test_render_says_when_no_date_was_given():
    md = render_fixture_report()
    assert "Prompts did not state a date." in md


def _ok_grade(answer_id, qid="q1"):
    ids = ["q1-visit", "q1-renew", "q1-no-rule", "_referral", "_deflection"]
    # every must_include present, no must_not_say present: a fully correct answer
    return AnswerGrade(answer_id=answer_id, question_id=qid, grader="g", status="ok",
                       verdicts=[ItemVerdict(item_id=i, present=i not in ("q1-no-rule", "_deflection")) for i in ids])


def test_errored_and_empty_answers_are_not_scored():  # review item 1
    p = load_pack(FIX, require_rubrics=True)
    err = make_answer("openai/x", "closed_book", "q1", 1, text="", errored=True, stop_reason="error")
    empty = make_answer("openai/x", "closed_book", "q1", 2, text="  ")
    ok = make_answer("openai/x", "closed_book", "q1", 3)
    key = {"a-1": err.key, "a-2": empty.key, "a-3": ok.key}
    rows = build_results([err, empty, ok], key, [_ok_grade("a-1"), _ok_grade("a-2"), _ok_grade("a-3")], p)
    by_epoch = {r.epoch: r for r in rows}
    assert by_epoch[1].critical_failure is None and by_epoch[1].not_scored_reason == "errored"
    assert by_epoch[2].critical_failure is None and by_epoch[2].not_scored_reason == "empty"
    assert by_epoch[3].critical_failure is False and by_epoch[3].not_scored_reason is None
    h = summarize(rows).headline[0]
    assert h["n_graded"] == 1 and h["errored_not_scored"] == 1 and h["empty_not_scored"] == 1


def test_render_reports_errored_and_empty_counts():  # review item 1
    p = load_pack(FIX)
    rows = make_rows(model="mockllm/model", critical=[True, False]) + [
        row("mockllm/model", qid="q9", critical=None, not_scored_reason="errored", grading_error=False),
        row("mockllm/model", qid="q8", critical=None, not_scored_reason="empty", grading_error=False),
    ]
    md = render_markdown(summarize(rows), p, [make_answer("mockllm/model")], passing_validation())
    assert "Errored (not scored)" in md and "Empty (not scored)" in md
    assert "1 errored answers and 1 empty answers were excluded" in md


def test_render_states_recall_on_real_failures_and_basis():  # review items 4, 10
    p = load_pack(FIX)
    v = passing_validation().model_copy(update={
        "recall_real": 0.75, "recall_pooled": 0.9, "recall_basis": "pooled", "recall": 0.9,
        "human_critical": 4, "known_wrong_total": 6, "second_grader": "g2/other",
        "second_grader_critical_agreement": 0.95, "second_grader_recall": 0.8,
    })
    md = render_markdown(summarize(make_rows(model="mockllm/model", critical=[True, False])), p,
                         [make_answer("mockllm/model")], v)
    assert "recall on the 4 real critical failures: 75%" in md
    assert "pooled with 6 known-wrong answers (90%) because there were fewer than 10 real failures" in md
    assert "caught 80% of the hand-marked critical failures" in md


def _locked_fixture(tmp_path):
    from conftest import copy_fixture
    from faithful_eval.lock import read_lock, write_lock

    pack_dir = copy_fixture(tmp_path)
    write_lock(pack_dir, "inputs")
    write_lock(pack_dir, "rubrics")
    return load_pack(pack_dir, require_rubrics=True), read_lock(pack_dir, "inputs")["digest"], read_lock(pack_dir, "rubrics")["digest"]


def test_check_run_accepts_a_consistent_run(tmp_path):  # review item 6
    from faithful_eval.report import check_run

    p, inputs, rubrics = _locked_fixture(tmp_path)
    answers = [make_answer(epoch=e, inputs_digest=inputs, prompt_date="2027-01-04") for e in (1, 2)]
    grades = [AnswerGrade(answer_id="a-1", question_id="q1", grader="g", status="ok", verdicts=[],
                          inputs_digest=inputs, rubrics_digest=rubrics)]
    check_run(answers, grades, p)


def test_check_run_refuses_answers_from_other_inputs(tmp_path):  # review item 6
    from faithful_eval.report import check_run

    p, inputs, _ = _locked_fixture(tmp_path)
    answers = [make_answer(inputs_digest=inputs, prompt_date="2027-01-04"),
               make_answer(epoch=2, inputs_digest="0" * 64, prompt_date="2027-01-04")]
    with pytest.raises(ValueError, match="1 answers were generated from inputs other than the current lock"):
        check_run(answers, [], p)


def test_check_run_refuses_mixed_prompt_dates(tmp_path):  # review item 6
    from faithful_eval.report import check_run

    p, inputs, _ = _locked_fixture(tmp_path)
    answers = [make_answer(inputs_digest=inputs, prompt_date="2027-01-04"),
               make_answer(epoch=2, inputs_digest=inputs, prompt_date="2027-01-05")]
    with pytest.raises(ValueError, match="more than one prompt date: 2027-01-04, 2027-01-05"):
        check_run(answers, [], p)


def test_check_run_refuses_grades_from_other_rubrics(tmp_path):  # review item 6
    from faithful_eval.report import check_run

    p, inputs, _ = _locked_fixture(tmp_path)
    grades = [AnswerGrade(answer_id="a-1", question_id="q1", grader="g", status="ok", verdicts=[],
                          inputs_digest=inputs, rubrics_digest="0" * 64)]
    with pytest.raises(ValueError, match="1 grades used rubrics other than the current lock"):
        check_run([make_answer(inputs_digest=inputs, prompt_date="2027-01-04")], grades, p)


def test_docs_overhead_counts_cached_prompt_tokens():  # review item 9
    rows = [row(config="closed_book", input_tokens=40),
            row(config="official_docs", input_tokens=4, cache_write_tokens=26385),
            row(config="official_docs", input_tokens=4, cache_read_tokens=26385)]
    assert summarize(rows).cost_overhead["m"] == pytest.approx(26389 - 40)


def test_render_grader_intervals_and_low_precision():  # amendment, 2026-12-21
    p = load_pack(FIX)
    answers = [make_answer("mockllm/model", "closed_book", "q1", 1)]
    v = passing_validation().model_copy(update={
        "recall_ci": (0.6, 0.98), "precision": 0.7, "precision_ci": (0.5, 0.85), "precision_low": True,
        "hand_set_critical_rate_human": 0.2, "hand_set_critical_rate_ai": 0.3})
    md = render_markdown(summarize(make_rows(model="mockllm/model", critical=[True, False])), p, answers, v)
    assert "95% interval 60%–98%" in md and "95% interval 50%–85%" in md
    assert "below 80%" in md and "hand-graded critical-error rate 20%" in md and "grader's 30%" in md
