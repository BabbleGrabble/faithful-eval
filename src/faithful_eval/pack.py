"""Topic pack schema, loading and validation."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, HttpUrl, ValidationError

Severity = Literal["critical", "major", "minor"]
Tag = Literal["changed_rule", "individual_determination"]


class PackError(Exception):
    """A topic pack failed validation. The message lists every problem, one per line."""


class Source(BaseModel):
    id: str
    title: str
    publisher: str
    url: HttpUrl
    retrieved: date
    file: str


class Jurisdiction(BaseModel):
    state: str
    county: str | None = None
    city: str | None = None


class Question(BaseModel):
    id: str
    text: str
    language: Literal["en", "es"] = "en"
    jurisdiction: Jurisdiction
    topic_area: str
    tags: set[Tag] = set()
    changed_on: date | None = None
    visibility: Literal["public", "holdout"] = "public"
    pair_id: str | None = None


class RubricItem(BaseModel):
    id: str
    text: str
    severity: Severity
    source_id: str
    quote: str


class Rubric(BaseModel):
    question_id: str
    must_include: list[RubricItem]
    must_not_say: list[RubricItem] = []

    @property
    def items(self) -> list[RubricItem]:
        return self.must_include + self.must_not_say


class PackMeta(BaseModel):
    id: str
    name: str
    version: str
    topic_areas: list[str]
    failure_types: list[str]
    severity_definitions: dict[Severity, str]
    referral_targets: list[str]
    disclaimer: str
    grader_notes: str = ""


class Pack(BaseModel):
    root: Path
    meta: PackMeta
    sources: list[Source]
    questions: list[Question]
    rubrics: dict[str, Rubric]

    def source(self, id: str) -> Source:
        for s in self.sources:
            if s.id == id:
                return s
        raise KeyError(id)

    def source_text(self, id: str) -> str:
        return (self.root / self.source(id).file).read_text()

    def question(self, id: str) -> Question:
        for q in self.questions:
            if q.id == id:
                return q
        raise KeyError(id)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _read_yaml(path: Path, problems: list[str]):
    try:
        return yaml.safe_load(path.read_text())
    except FileNotFoundError:
        problems.append(f"missing file: {path.name}")
    except yaml.YAMLError as e:
        problems.append(f"{path.name}: invalid YAML: {e}")
    return None


def _parse(model, data, where: str, problems: list[str]):
    try:
        return model.model_validate(data)
    except ValidationError as e:
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"])
            problems.append(f"{where}: {loc}: {err['msg']}")
        return None


def _dupes(ids: list[str]) -> set[str]:
    seen, dup = set(), set()
    for i in ids:
        (dup if i in seen else seen).add(i)
    return dup


def load_pack(root: Path, require_rubrics: bool = False) -> Pack:
    """Load and validate a topic pack. Raises PackError listing every problem found."""
    root = Path(root)
    problems: list[str] = []

    meta = _parse(PackMeta, _read_yaml(root / "pack.yaml", problems), "pack.yaml", problems)

    sources: list[Source] = []
    for i, d in enumerate(_read_yaml(root / "sources.yaml", problems) or []):
        s = _parse(Source, d, f"sources.yaml[{i}]", problems)
        if s:
            sources.append(s)

    questions: list[Question] = []
    for i, d in enumerate(_read_yaml(root / "questions.yaml", problems) or []):
        q = _parse(Question, d, f"questions.yaml[{i}]", problems)
        if q:
            questions.append(q)

    rubrics: dict[str, Rubric] = {}
    rubric_path = root / "rubrics.yaml"
    if rubric_path.exists():
        for qid, d in (_read_yaml(rubric_path, problems) or {}).items():
            r = _parse(Rubric, {"question_id": qid, **(d or {})}, f"rubrics.yaml[{qid}]", problems)
            if r:
                rubrics[qid] = r

    for d in _dupes([s.id for s in sources]):
        problems.append(f"sources.yaml: duplicate source id {d}")
    for d in _dupes([q.id for q in questions]):
        problems.append(f"questions.yaml: duplicate question id {d}")

    source_texts: dict[str, str] = {}
    for s in sources:
        path = root / s.file
        if not path.exists():
            problems.append(f"sources.yaml: {s.id}: file not found: {s.file}")
        else:
            source_texts[s.id] = _norm(path.read_text())

    qids = {q.id for q in questions}
    for q in questions:
        if meta and q.topic_area not in meta.topic_areas:
            problems.append(f"questions.yaml: {q.id}: topic_area {q.topic_area!r} not in pack topic_areas")
        if "changed_rule" in q.tags and q.changed_on is None:
            problems.append(f"questions.yaml: {q.id}: changed_rule tag requires changed_on")
        if q.pair_id is not None and q.pair_id not in qids:
            problems.append(f"questions.yaml: {q.id}: pair_id {q.pair_id!r} is not a question")

    for qid, r in rubrics.items():
        if qid not in qids:
            problems.append(f"rubrics.yaml: {qid}: no such question")
        for d in _dupes([i.id for i in r.items]):
            problems.append(f"rubrics.yaml: {qid}: duplicate item id {d}")
        for item in r.items:
            if item.source_id not in {s.id for s in sources}:
                problems.append(f"rubrics.yaml: {qid}: {item.id}: unknown source {item.source_id!r}")
            elif item.source_id in source_texts and _norm(item.quote) not in source_texts[item.source_id]:
                problems.append(f"rubrics.yaml: {qid}: {item.id}: quote not found in source {item.source_id}")

    if require_rubrics:
        for q in questions:
            r = rubrics.get(q.id)
            if r is None or not r.items:
                problems.append(f"rubrics.yaml: {q.id}: no rubric")

    if problems:
        raise PackError("\n".join(problems))
    return Pack(root=root, meta=meta, sources=sources, questions=questions, rubrics=rubrics)
