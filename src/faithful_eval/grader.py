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
    grader_config: dict = {}
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    inputs_digest: str | None = None  # the locked inputs (incl. grader notes in pack.yaml) this grade used
    rubrics_digest: str | None = None  # the locked rubrics and known-wrong answers this grade used


class GraderReply(BaseModel):
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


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
    answer: BlindAnswer, pack: Pack, generate: Callable[[str], Awaitable[str | GraderReply]], grader_id: str,
    grader_settings: dict | None = None,
) -> AnswerGrade:
    question = pack.question(answer.question_id)
    rubric = pack.rubrics[answer.question_id]
    prompt = build_grader_prompt(pack, question, rubric, answer.text)
    expected = [i[0] for i in presence_items(pack, answer.question_id)]
    last_error = ""
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
    base = dict(answer_id=answer.answer_id, question_id=answer.question_id, grader=grader_id,
                grader_config=grader_settings or {})
    for _ in range(2):
        try:
            reply = await generate(prompt)
        except Exception as e:  # one failed request must not lose the other answers' grades
            last_error = f"request failed: {type(e).__name__}: {e}"
            continue
        if isinstance(reply, str):
            reply = GraderReply(text=reply)
        for k in usage:
            usage[k] += getattr(reply, k)
        try:
            verdicts = parse_grader_output(reply.text, expected)
        except GraderParseError as e:
            last_error = str(e)
            continue
        return AnswerGrade(**base, status="ok", verdicts=verdicts, **usage)
    return AnswerGrade(**base, status="grading_error", verdicts=[], error=last_error, **usage)


def grader_config(reasoning_effort: str | None, batch: bool):
    from inspect_ai.model import GenerateConfig

    return GenerateConfig(temperature=0, reasoning_effort=reasoning_effort, batch=True if batch else None)


async def grade_all(answers: list[BlindAnswer], pack: Pack, grader_model: str, concurrency: int = 8,
                    reasoning_effort: str | None = None, batch: bool = False) -> list[AnswerGrade]:
    from inspect_ai.model import get_model

    from faithful_eval.lock import verify_lock

    rubrics_digest = verify_lock(pack.root, "rubrics")
    inputs_digest = verify_lock(pack.root, "inputs")  # grader notes live in pack.yaml
    model = get_model(grader_model, config=grader_config(reasoning_effort, batch))
    settings = {"reasoning_effort": reasoning_effort, "batch": batch}
    # batch requests are queued by the provider, so let them all be in flight together
    sem = asyncio.Semaphore(len(answers) * 2 if batch else concurrency)

    async def generate(prompt: str) -> GraderReply:
        async with sem:
            out = await model.generate(prompt)
            u = out.usage
            return GraderReply(
                text=out.completion,
                input_tokens=(u.input_tokens or 0) if u else 0,
                output_tokens=(u.output_tokens or 0) if u else 0,
                cache_read_tokens=(u.input_tokens_cache_read or 0) if u else 0,
                cache_write_tokens=(u.input_tokens_cache_write or 0) if u else 0,
            )

    grades = await asyncio.gather(*(grade_answer(a, pack, generate, grader_model, settings) for a in answers))
    return [g.model_copy(update={"inputs_digest": inputs_digest, "rubrics_digest": rubrics_digest}) for g in grades]
