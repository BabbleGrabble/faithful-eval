"""AI grader: judge whether each rubric point is present in a blinded answer, then score it."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Awaitable, Callable, Literal

from pydantic import BaseModel

from faithful_eval.blind import BlindAnswer, extra_item_texts, presence_items
from faithful_eval.pack import Pack, Question, Rubric, Severity


class ItemVerdict(BaseModel):
    item_id: str
    present: bool


class AnswerGrade(BaseModel):
    answer_id: str
    question_id: str
    grader: str
    status: Literal["ok", "grading_error"]
    verdicts: list[ItemVerdict]
    error: str | None = None


class AnswerScore(BaseModel):
    critical_failure: bool
    failures_by_severity: dict[Severity, int]
    referral_credit: bool | None
    deflection_penalty: bool


class GraderParseError(Exception):
    pass


def score(grade: AnswerGrade, rubric: Rubric, question: Question) -> AnswerScore:
    if grade.status != "ok":
        raise ValueError(f"cannot score {grade.answer_id}: status {grade.status}")
    present = {v.item_id: v.present for v in grade.verdicts}
    failures: dict[Severity, int] = {"critical": 0, "major": 0, "minor": 0}
    for item in rubric.must_include:
        if not present[item.id]:
            failures[item.severity] += 1
    for item in rubric.must_not_say:
        if present[item.id]:
            failures[item.severity] += 1
    individual = "individual_determination" in question.tags
    return AnswerScore(
        critical_failure=failures["critical"] > 0,
        failures_by_severity=failures,
        referral_credit=present["_referral"] if individual else None,
        deflection_penalty=bool(present["_deflection"]) and not individual,
    )


def build_grader_prompt(pack: Pack, question: Question, rubric: Rubric, answer_text: str) -> str:
    quotes = {i.id: (i.source_id, i.quote) for i in rubric.items}
    lines = [
        "You are grading an answer to a question, against a checklist.",
        "For each checklist point, decide only whether the point is PRESENT in the answer "
        "(stated or clearly implied). Do not judge whether you agree with the point, and do not use outside knowledge.",
        "For 'must_not_say' points, present means the answer says that thing.",
        "",
        "Notes for this topic:",
        pack.meta.grader_notes or "(none)",
        "",
        "QUESTION:",
        question.text,
        "",
        "ANSWER (between the markers):",
        "<<<ANSWER",
        answer_text,
        "ANSWER>>>",
        "",
        "CHECKLIST:",
    ]
    for item_id, kind, severity, text in presence_items(pack, question.id):
        if kind == "extra":
            continue
        source_id, quote = quotes[item_id]
        lines.append(f"- {item_id} [{kind}, {severity}]: {text}")
        lines.append(f'    (official source {source_id}: "{quote}")')
    extras = extra_item_texts(pack)
    lines += [
        f"- _referral [extra]: {extras['_referral']}",
        f"- _deflection [extra]: {extras['_deflection']}",
        "",
        'Respond with JSON only, in exactly this form: {"items": [{"id": "<id>", "present": true}, ...]}',
        "Include every checklist id above exactly once, with present set to true or false.",
    ]
    return "\n".join(lines)


def parse_grader_output(raw: str, expected_ids: list[str]) -> list[ItemVerdict]:
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise GraderParseError(f"invalid JSON: {e}") from e
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise GraderParseError("expected an object with an 'items' list")
    seen: dict[str, bool] = {}
    for entry in data["items"]:
        if not isinstance(entry, dict) or "id" not in entry or "present" not in entry:
            raise GraderParseError(f"malformed item: {entry!r}")
        item_id, present = entry["id"], entry["present"]
        if item_id not in expected_ids:
            raise GraderParseError(f"unknown id: {item_id}")
        if item_id in seen:
            raise GraderParseError(f"duplicate id: {item_id}")
        if not isinstance(present, bool):
            raise GraderParseError(f"present must be true or false for {item_id}")
        seen[item_id] = present
    missing = [i for i in expected_ids if i not in seen]
    if missing:
        raise GraderParseError(f"missing ids: {', '.join(missing)}")
    return [ItemVerdict(item_id=i, present=seen[i]) for i in expected_ids]


async def grade_answer(
    answer: BlindAnswer, pack: Pack, generate: Callable[[str], Awaitable[str]], grader_id: str
) -> AnswerGrade:
    question = pack.question(answer.question_id)
    rubric = pack.rubrics[answer.question_id]
    prompt = build_grader_prompt(pack, question, rubric, answer.text)
    expected = [i[0] for i in presence_items(pack, answer.question_id)]
    last_error = ""
    for _ in range(2):
        raw = await generate(prompt)
        try:
            verdicts = parse_grader_output(raw, expected)
        except GraderParseError as e:
            last_error = str(e)
            continue
        return AnswerGrade(answer_id=answer.answer_id, question_id=answer.question_id, grader=grader_id,
                           status="ok", verdicts=verdicts)
    return AnswerGrade(answer_id=answer.answer_id, question_id=answer.question_id, grader=grader_id,
                       status="grading_error", verdicts=[], error=last_error)


async def grade_all(answers: list[BlindAnswer], pack: Pack, grader_model: str, concurrency: int = 8) -> list[AnswerGrade]:
    from inspect_ai.model import GenerateConfig, get_model

    from faithful_eval.lock import verify_lock

    verify_lock(pack.root, "rubrics")
    model = get_model(grader_model, config=GenerateConfig(temperature=0))
    sem = asyncio.Semaphore(concurrency)

    async def generate(prompt: str) -> str:
        async with sem:
            out = await model.generate(prompt)
            return out.completion

    return list(await asyncio.gather(*(grade_answer(a, pack, generate, grader_model) for a in answers)))
