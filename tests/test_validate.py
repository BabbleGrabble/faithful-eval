import csv

import pytest

from conftest import FIX
from faithful_eval.blind import SHEET_COLUMNS
from faithful_eval.grader import AnswerGrade, ItemVerdict
from faithful_eval.pack import load_pack
from faithful_eval.validate import read_human_sheet, validate_grader

MODELS = ["openai/x", "anthropic/x", "google/x"]
Q1_IDS = ["q1-visit", "q1-renew", "q1-no-rule", "_referral", "_deflection"]


def grade(answer_id, failing, grader="ai", status="ok"):
    if status != "ok":
        return AnswerGrade(answer_id=answer_id, question_id="q1", grader=grader, status=status, verdicts=[], error="bad")
    verdicts = [ItemVerdict(item_id=i, present=(i != "q1-no-rule")) for i in Q1_IDS]
    if failing:
        verdicts[0] = ItemVerdict(item_id="q1-visit", present=False)
    return AnswerGrade(answer_id=answer_id, question_id="q1", grader=grader, status="ok", verdicts=verdicts)


def make_grades(n, critical_human, ai_catches, misses_on_model=None, ai_errors_on_failures=0):
    ids = [f"a-{i:08x}" for i in range(n)]
    key = {a: f"{MODELS[i % 3]}|closed_book|q1|1" for i, a in enumerate(ids)}
    failing = ids[:critical_human]
    if misses_on_model:
        order = [a for a in failing if key[a].startswith(misses_on_model)] + [a for a in failing if not key[a].startswith(misses_on_model)]
    else:
        order = list(reversed(failing))
    missed = set(order[: critical_human - ai_catches])
    caught = [a for a in failing if a not in missed]
    errored = set(caught[:ai_errors_on_failures])
    human = [grade(a, a in failing, grader="human") for a in ids]
    ai = [grade(a, a in failing and a not in missed, status="grading_error" if a in errored else "ok") for a in ids]
    return human, ai, key


def make_kw_grades(total, caught):
    return [grade(f"kw-{i}", i < caught) for i in range(total)]


def flip_critical(ai, count):
    out, flipped = [], 0
    for g in ai:
        failing = any(v.item_id == "q1-visit" and not v.present for v in g.verdicts)
        if g.status == "ok" and not failing and flipped < count:
            out.append(grade(g.answer_id, True, grader="second"))
            flipped += 1
        else:
            out.append(g.model_copy(update={"grader": "second"}))
    return out


def pack():
    return load_pack(FIX, require_rubrics=True)


def test_insufficient_failures_fails():  # Review Focus 5
    human, ai, key = make_grades(n=60, critical_human=3, ai_catches=3)
    rep = validate_grader(human, ai, [], pack(), key)
    assert rep.recall == 1.0 and rep.sufficient is False and rep.passed is False
    assert "insufficient failures: 3 of 10" in rep.notes[0]


def test_known_wrong_tops_up():
    human, ai, key = make_grades(n=60, critical_human=4, ai_catches=4)
    rep = validate_grader(human, ai, make_kw_grades(total=6, caught=6), pack(), key)
    assert rep.sufficient and rep.recall == 1.0 and rep.passed
    assert rep.known_wrong_total == 6 and rep.known_wrong_caught == 6


def test_recall_below_bar_fails():
    human, ai, key = make_grades(n=60, critical_human=10, ai_catches=8)
    rep = validate_grader(human, ai, [], pack(), key)
    assert rep.recall == pytest.approx(0.8) and not rep.passed


def test_precision_and_false_alarms():
    human, ai, key = make_grades(n=30, critical_human=10, ai_catches=10)
    ai = flip_critical(ai, count=5)
    rep = validate_grader(human, ai, [], pack(), key)
    assert rep.ai_false_alarms == 5 and rep.precision == pytest.approx(10 / 15) and rep.passed


def test_grading_error_counts_as_miss():
    human, ai, key = make_grades(n=20, critical_human=10, ai_catches=10, ai_errors_on_failures=1)
    rep = validate_grader(human, ai, [], pack(), key)
    assert rep.ai_caught == 9 and rep.recall == pytest.approx(0.9) and rep.passed  # 0.90 meets the bar


def test_recall_by_model():
    human, ai, key = make_grades(n=40, critical_human=12, ai_catches=10, misses_on_model="anthropic/x")
    rep = validate_grader(human, ai, [], pack(), key)
    assert rep.recall_by_model["anthropic/x"] < 1.0
    assert all(v == 1.0 for m, v in rep.recall_by_model.items() if m != "anthropic/x")


def test_second_grader_agreement():
    human, ai, key = make_grades(n=20, critical_human=10, ai_catches=10)
    second = flip_critical(ai, count=5)
    rep = validate_grader(human, ai, [], pack(), key, second)
    assert rep.second_grader_critical_agreement == pytest.approx(0.75) and rep.second_grader == "second"


def test_no_second_grader():
    human, ai, key = make_grades(n=20, critical_human=10, ai_catches=10)
    rep = validate_grader(human, ai, [], pack(), key)
    assert rep.second_grader is None and rep.second_grader_critical_agreement is None


def write_sheet(path, present_values):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        w.writeheader()
        for i, v in enumerate(present_values):
            w.writerow({"answer_id": "a-1", "question_id": "q1", "question": "q", "answer": "a",
                        "item_id": Q1_IDS[i], "item_kind": "must_include", "severity": "critical",
                        "item_text": "t", "present": v})


def test_bad_sheet_value(tmp_path):
    write_sheet(tmp_path / "s.csv", present_values=["yes", "maybe"])
    with pytest.raises(ValueError, match="row 3"):
        read_human_sheet(tmp_path / "s.csv")


def test_read_sheet(tmp_path):
    write_sheet(tmp_path / "s.csv", present_values=["YES", "no", "No", "yes", "no"])
    [g] = read_human_sheet(tmp_path / "s.csv")
    assert g.grader == "human" and g.status == "ok"
    assert [v.present for v in g.verdicts] == [True, False, False, True, False]


def test_cli_validate_grader(tmp_path, capsys):
    import json

    from faithful_eval.cli import main
    from faithful_eval.jsonl import write_jsonl

    human, ai, key = make_grades(n=6, critical_human=2, ai_catches=2)
    rows = []
    for h in human:
        for v in h.verdicts:
            rows.append({"answer_id": h.answer_id, "question_id": "q1", "question": "q", "answer": "a",
                         "item_id": v.item_id, "item_kind": "x", "severity": "", "item_text": "t",
                         "present": "yes" if v.present else "no"})
    with open(tmp_path / "human_sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    write_jsonl(tmp_path / "ai_grades.jsonl", ai)
    (tmp_path / "blind_key.json").write_text(json.dumps(key))
    rc = main(["validate-grader", str(tmp_path), str(FIX), "--grader", "mockllm/model",
               "--grader-effort", "medium", "--second-grader-effort", "low", "--no-batch"])
    assert rc == 1  # only 2 failures: insufficient
    report = json.loads((tmp_path / "validation.json").read_text())
    assert report["human_critical"] == 2 and report["sufficient"] is False
    assert "passed: false" in capsys.readouterr().out


def test_enough_real_failures_means_known_wrong_are_not_pooled():  # review item 4
    human, ai, key = make_grades(n=60, critical_human=10, ai_catches=9)
    rep = validate_grader(human, ai, make_kw_grades(total=6, caught=0), pack(), key)
    assert rep.recall_real == pytest.approx(0.9) and rep.recall_basis == "real"
    assert rep.recall == pytest.approx(0.9) and rep.passed
    assert rep.recall_pooled == pytest.approx(9 / 16)  # reported, but not used


def test_too_few_real_failures_uses_pooled_recall():  # review item 4
    human, ai, key = make_grades(n=60, critical_human=4, ai_catches=3)
    rep = validate_grader(human, ai, make_kw_grades(total=6, caught=6), pack(), key)
    assert rep.recall_real == pytest.approx(0.75) and rep.recall_basis == "pooled"
    assert rep.recall == pytest.approx(0.9) and rep.passed
    assert any("known-wrong" in n for n in rep.notes)


def test_known_wrong_caught_only_if_expected_items_are_flagged():  # review item 10
    from faithful_eval.validate import KnownWrong

    human, ai, key = make_grades(n=20, critical_human=10, ai_catches=10)
    known = [KnownWrong(id="0", question_id="q1", text="t", expected_failing_items=["q1-visit"]),
             KnownWrong(id="1", question_id="q1", text="t", expected_failing_items=["q1-no-rule"])]
    # both grades flag a critical failure on q1-visit; only kw-0 expected that item
    rep = validate_grader(human, ai, make_kw_grades(total=2, caught=2), pack(), key, known_wrong=known)
    assert rep.known_wrong_total == 2 and rep.known_wrong_caught == 1


def test_second_grader_compared_with_hand_grades():  # review item 10
    human, ai, key = make_grades(n=30, critical_human=10, ai_catches=10)
    _, weaker, _ = make_grades(n=30, critical_human=10, ai_catches=8)
    second = [g.model_copy(update={"grader": "second"}) for g in weaker]
    rep = validate_grader(human, ai, [], pack(), key, second)
    assert rep.second_grader_recall == pytest.approx(0.8)


def test_incomplete_sheet_names_blank_rows(tmp_path):  # review item 10
    write_sheet(tmp_path / "s.csv", present_values=["yes", "", "no"])
    with pytest.raises(ValueError, match=r"incomplete: 1 row has no yes/no answer \(row 3\)"):
        read_human_sheet(tmp_path / "s.csv")


def test_sheet_missing_items_for_an_answer(tmp_path):  # review item 10
    write_sheet(tmp_path / "s.csv", present_values=["yes", "no"])
    with pytest.raises(ValueError, match="a-1 is missing items: q1-no-rule, _referral, _deflection"):
        read_human_sheet(tmp_path / "s.csv", pack())


def test_intervals_resample_whole_questions():  # amendment, 2026-12-21
    from faithful_eval.validate import question_ci
    # Ten questions, one failure each; the grader misses the failure on q0 only.
    groups = {f"q{i}": [(True, i != 0), (False, False)] for i in range(10)}
    lo, hi = question_ci(groups, "recall")
    assert lo < 0.9 < hi == 1.0
    assert question_ci(groups, "precision") == (1.0, 1.0)  # no false flags in any resample


def test_answers_to_one_question_are_one_unit():  # amendment, 2026-12-21
    human, ai, key = make_grades(n=60, critical_human=10, ai_catches=9)  # every answer is to q1
    rep = validate_grader(human, ai, [], pack(), key)
    assert rep.recall_ci == (pytest.approx(0.9), pytest.approx(0.9))  # one question: nothing to resample


def test_low_precision_reports_hand_graded_rate_alongside():  # amendment, 2026-12-21
    human, ai, key = make_grades(n=30, critical_human=10, ai_catches=10)
    ai = flip_critical(ai, count=5)  # precision 10/15, below 80%
    rep = validate_grader(human, ai, [], pack(), key)
    assert rep.precision_low and rep.passed  # a low precision doesn't fail the grader
    assert rep.hand_set_critical_rate_human == pytest.approx(10 / 30)
    assert rep.hand_set_critical_rate_ai == pytest.approx(15 / 30)


def test_precision_at_or_above_floor_is_not_low():
    human, ai, key = make_grades(n=30, critical_human=10, ai_catches=10)
    rep = validate_grader(human, flip_critical(ai, count=2), [], pack(), key)  # 10/12 = 83%
    assert not rep.precision_low
