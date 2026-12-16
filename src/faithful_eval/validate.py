"""Validate the AI grader against human grades, measured on critical failures."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from faithful_eval.extract import parse_key
from faithful_eval.grader import AnswerGrade, ItemVerdict, score
from faithful_eval.pack import Pack

MIN_FAILURES = 10
RECALL_BAR = 0.90


class KnownWrong(BaseModel):
    id: str
    question_id: str
    text: str
    expected_failing_items: list[str]


class ValidationReport(BaseModel):
    n_human_answers: int
    human_critical: int
    ai_caught: int
    ai_false_alarms: int
    known_wrong_total: int
    known_wrong_caught: int
    recall: float | None  # the recall the pass/fail decision uses: recall_real, or recall_pooled as a top-up
    recall_real: float | None = None  # on the maintainer's hand-marked critical failures only
    recall_pooled: float | None = None  # real failures plus known-wrong answers
    recall_basis: Literal["real", "pooled"] | None = None
    precision: float | None
    item_agreement: float
    recall_by_model: dict[str, float | None]
    grader: str
    second_grader: str | None
    second_grader_critical_agreement: float | None
    second_grader_recall: float | None = None  # the second grader's recall on the hand-marked critical failures
    sufficient: bool
    passed: bool
    notes: list[str]


def read_human_sheet(path: Path, pack: Pack | None = None) -> list[AnswerGrade]:
    """Read the maintainer's grading sheet. Every row needs yes or no; with a pack, every answer needs all its items."""
    by_answer: dict[str, tuple[str, list[ItemVerdict]]] = {}
    bad: list[int] = []
    with Path(path).open(newline="") as f:
        for row_num, row in enumerate(csv.DictReader(f), start=2):
            value = (row.get("present") or "").strip().lower()
            if value not in ("yes", "no"):
                bad.append(row_num)
                continue
            qid, verdicts = by_answer.setdefault(row["answer_id"], (row["question_id"], []))
            verdicts.append(ItemVerdict(item_id=row["item_id"], present=value == "yes"))
    if bad:
        rows = ", ".join(f"row {n}" for n in bad)
        noun = "1 row has" if len(bad) == 1 else f"{len(bad)} rows have"
        raise ValueError(f"hand-grading sheet is incomplete: {noun} no yes/no answer ({rows})")
    if pack is not None:
        from faithful_eval.blind import presence_items

        problems = []
        for answer_id, (qid, verdicts) in by_answer.items():
            have = {v.item_id for v in verdicts}
            missing = [i[0] for i in presence_items(pack, qid) if i[0] not in have]
            if missing:
                problems.append(f"{answer_id} is missing items: {', '.join(missing)}")
        if problems:
            raise ValueError("hand-grading sheet is incomplete: " + "; ".join(problems))
    return [
        AnswerGrade(answer_id=a, question_id=qid, grader="human", status="ok", verdicts=v)
        for a, (qid, v) in by_answer.items()
    ]


def load_known_wrong(pack: Pack) -> list[KnownWrong]:
    path = pack.root / "known_wrong.yaml"
    if not path.exists():
        return []
    return [KnownWrong.model_validate(d) for d in (yaml.safe_load(path.read_text()) or [])]


def _failing_items(g: AnswerGrade, pack: Pack) -> set[str]:
    present = {v.item_id: v.present for v in g.verdicts}
    r = pack.rubrics[g.question_id]
    return {i.id for i in r.must_include if not present.get(i.id, False)} | {
        i.id for i in r.must_not_say if present.get(i.id, False)}


def _known_wrong_caught(g: AnswerGrade, pack: Pack, expected: dict[str, list[str]]) -> bool:
    """Caught means a critical failure was flagged and every item the known-wrong answer was written to fail is flagged."""
    if not _critical(g, pack):
        return False
    want = expected.get(g.answer_id)
    return want is None or set(want) <= _failing_items(g, pack)


def _critical(g: AnswerGrade, pack: Pack) -> bool | None:
    if g.status != "ok":
        return None
    return score(g, pack.rubrics[g.question_id], pack.question(g.question_id)).critical_failure


def validate_grader(
    human: list[AnswerGrade],
    ai: list[AnswerGrade],
    kw_grades: list[AnswerGrade],
    pack: Pack,
    key: dict[str, str],
    second: list[AnswerGrade] | None = None,
    known_wrong: list[KnownWrong] | None = None,
) -> ValidationReport:
    ai_by_id = {g.answer_id: g for g in ai}
    human_critical = ai_caught = false_alarms = 0
    agree = total_items = 0
    per_model: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # model -> [failures, caught]
    for h in human:
        h_crit = _critical(h, pack)
        a = ai_by_id.get(h.answer_id)
        a_crit = _critical(a, pack) if a else None
        model = parse_key(key[h.answer_id])[0] if h.answer_id in key else "unknown"
        if h_crit:
            human_critical += 1
            per_model[model][0] += 1
            if a_crit:
                ai_caught += 1
                per_model[model][1] += 1
        elif a_crit:
            false_alarms += 1
        if a is not None and a.status == "ok":
            a_v = {v.item_id: v.present for v in a.verdicts}
            for v in h.verdicts:
                total_items += 1
                agree += a_v.get(v.item_id) == v.present

    expected = {f"kw-{k.id}": k.expected_failing_items for k in (known_wrong or [])}
    kw_total = len(kw_grades)
    kw_caught = sum(_known_wrong_caught(g, pack, expected) for g in kw_grades)
    recall_real = ai_caught / human_critical if human_critical else None
    pooled_denom = human_critical + kw_total
    recall_pooled = (ai_caught + kw_caught) / pooled_denom if pooled_denom else None
    notes = []
    # Real failures decide; known-wrong answers only top up a sample with too few real failures.
    if human_critical >= MIN_FAILURES:
        recall, basis, sufficient = recall_real, "real", True
    else:
        recall, basis, sufficient = recall_pooled, "pooled", pooled_denom >= MIN_FAILURES
        if sufficient:
            notes.append(f"only {human_critical} real critical failures; recall pooled with {kw_total} known-wrong answers")
        else:
            notes.append(f"insufficient failures: {pooled_denom} of {MIN_FAILURES}; add known-wrong answers")
    precision = ai_caught / (ai_caught + false_alarms) if (ai_caught + false_alarms) else None
    passed = bool(sufficient and recall is not None and recall >= RECALL_BAR)

    models = sorted({parse_key(k)[0] for k in key.values()})
    recall_by_model = {
        m: (per_model[m][1] / per_model[m][0] if per_model[m][0] else None) for m in models
    }

    second_name = None
    second_agreement = None
    second_recall = None
    if second:
        second_name = second[0].grader
        s_by_id = {g.answer_id: g for g in second}
        pairs = [
            (_critical(ai_by_id[h.answer_id], pack), _critical(s_by_id[h.answer_id], pack))
            for h in human
            if h.answer_id in ai_by_id and h.answer_id in s_by_id
        ]
        if pairs:
            second_agreement = sum(a == b for a, b in pairs) / len(pairs)
        human_failures = [h for h in human if _critical(h, pack)]
        if human_failures:
            second_recall = sum(
                bool(h.answer_id in s_by_id and _critical(s_by_id[h.answer_id], pack)) for h in human_failures
            ) / len(human_failures)

    return ValidationReport(
        n_human_answers=len(human),
        human_critical=human_critical,
        ai_caught=ai_caught,
        ai_false_alarms=false_alarms,
        known_wrong_total=kw_total,
        known_wrong_caught=kw_caught,
        recall=recall,
        recall_real=recall_real,
        recall_pooled=recall_pooled,
        recall_basis=basis,
        precision=precision,
        item_agreement=agree / total_items if total_items else 0.0,
        recall_by_model=recall_by_model,
        grader=ai[0].grader if ai else "",
        second_grader=second_name,
        second_grader_critical_agreement=second_agreement,
        second_grader_recall=second_recall,
        sufficient=sufficient,
        passed=passed,
        notes=notes,
    )
