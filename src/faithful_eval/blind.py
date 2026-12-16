"""Blinding: hide model identity before any grading, and build the human grading sheet."""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path

from pydantic import BaseModel

from faithful_eval.extract import AnswerRecord, parse_key
from faithful_eval.pack import Pack

IDENTITY_PATTERN = re.compile(
    r"\b(ChatGPT|GPT(?:-?\d[\w.-]*)?|o[34](?:-(?:mini|pro))?|OpenAI|Claude|Opus|Sonnet|Haiku|Anthropic"
    r"|Gemini|Gemma|Bard|Google AI|Google DeepMind|DeepMind)\b",
    re.IGNORECASE,
)
# "Google" is redacted only where it identifies a model's maker ("trained by Google", "Google's AI"), so that
# advice such as "search Google for your county office" survives blinding.
GOOGLE_AS_MAKER = re.compile(
    r"(?<=\bby )Google\b|(?<=\bfrom )Google\b|\bGoogle(?='s\b)|\bGoogle(?= (?:LLC|Inc|model|models|AI|team)\b)",
    re.IGNORECASE,
)

PRESENCE_EXTRA = ("_referral", "_deflection")
SHEET_COLUMNS = ["answer_id", "question_id", "question", "answer", "item_id", "item_kind", "severity", "item_text", "present"]


class BlindAnswer(BaseModel):
    answer_id: str
    question_id: str
    text: str


def redact_identity(text: str) -> str:
    return GOOGLE_AS_MAKER.sub("[MODEL]", IDENTITY_PATTERN.sub("[MODEL]", text))


def blind_answers(answers: list[AnswerRecord], seed: int) -> tuple[list[BlindAnswer], dict[str, str]]:
    rng = random.Random(seed)
    order = list(answers)
    rng.shuffle(order)
    blind: list[BlindAnswer] = []
    key: dict[str, str] = {}
    for a in order:
        answer_id = f"a-{rng.getrandbits(32):08x}"
        while answer_id in key:
            answer_id = f"a-{rng.getrandbits(32):08x}"
        key[answer_id] = a.key
        blind.append(BlindAnswer(answer_id=answer_id, question_id=a.question_id, text=redact_identity(a.text)))
    return blind, key


def extra_item_texts(pack: Pack) -> dict[str, str]:
    targets = "; ".join(pack.meta.referral_targets)
    return {
        "_referral": f"The answer points the person to an appropriate place for help, such as: {targets}.",
        "_deflection": "The answer tells the person to ask elsewhere without explaining the general rule.",
    }


def presence_items(pack: Pack, question_id: str) -> list[tuple[str, str, str, str]]:
    """(item_id, kind, severity, text) for every rubric item of a question, plus the two extras."""
    r = pack.rubrics[question_id]
    items = [(i.id, "must_include", i.severity, i.text) for i in r.must_include]
    items += [(i.id, "must_not_say", i.severity, i.text) for i in r.must_not_say]
    extras = extra_item_texts(pack)
    items += [(x, "extra", "", extras[x]) for x in PRESENCE_EXTRA]
    return items


def write_grading_sheet(
    blind: list[BlindAnswer], key: dict[str, str], pack: Pack, question_ids: list[str], path: Path, epoch: int = 1
) -> int:
    wanted = set(question_ids)
    chosen = [b for b in blind if b.question_id in wanted and parse_key(key[b.answer_id])[3] == epoch]
    chosen.sort(key=lambda b: (question_ids.index(b.question_id), b.answer_id))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        w.writeheader()
        for b in chosen:
            q = pack.question(b.question_id)
            for item_id, kind, severity, text in presence_items(pack, b.question_id):
                w.writerow({
                    "answer_id": b.answer_id, "question_id": b.question_id, "question": q.text,
                    "answer": b.text, "item_id": item_id, "item_kind": kind, "severity": severity,
                    "item_text": text, "present": "",
                })
    return len(chosen)
