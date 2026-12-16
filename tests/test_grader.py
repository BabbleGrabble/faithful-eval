import asyncio
import json

import pytest

from conftest import FIX
from faithful_eval.blind import BlindAnswer
from faithful_eval.grader import (
    AnswerGrade, GraderParseError, ItemVerdict, GraderReply, build_grader_prompt, grade_answer, grader_config,
    parse_grader_output, score,
)
from faithful_eval.pack import load_pack


def ids_for(p, qid):
    r = p.rubrics[qid]
    return [i.id for i in r.must_include + r.must_not_say] + ["_referral", "_deflection"]


def all_present(p, qid):
    return [ItemVerdict(item_id=i, present=True) for i in ids_for(p, qid)]


def test_parse_valid_and_fenced():
    p = load_pack(FIX, require_rubrics=True)
    ids = ids_for(p, "q1")
    raw = "```json\n" + json.dumps({"items": [{"id": i, "present": True} for i in ids]}) + "\n```"
    assert [v.item_id for v in parse_grader_output(raw, ids)] == ids


@pytest.mark.parametrize("raw", [
    "not json",
    '{"items": []}',
    '{"items": [{"id": "zzz", "present": true}]}',
    '{"items": [{"id": "q1-visit", "present": "yes"}]}',
])
def test_parse_rejects_bad(raw):  # Review Focus 3
    p = load_pack(FIX, require_rubrics=True)
    with pytest.raises(GraderParseError):
        parse_grader_output(raw, ids_for(p, "q1"))


def test_parse_rejects_duplicates():
    p = load_pack(FIX, require_rubrics=True)
    ids = ids_for(p, "q1")
    items = [{"id": i, "present": True} for i in ids] + [{"id": ids[0], "present": False}]
    with pytest.raises(GraderParseError, match="duplicate"):
        parse_grader_output(json.dumps({"items": items}), ids)


def test_bad_output_twice_is_grading_error():  # Review Focus 3
    p = load_pack(FIX, require_rubrics=True)
    calls = []

    async def gen(prompt):
        calls.append(prompt)
        return "garbage"

    g = asyncio.run(grade_answer(BlindAnswer(answer_id="a-1", question_id="q1", text="x"), p, gen, "test"))
    assert g.status == "grading_error" and g.verdicts == [] and len(calls) == 2 and g.error


def test_retry_then_success():
    p = load_pack(FIX, require_rubrics=True)
    good = json.dumps({"items": [{"id": i, "present": False} for i in ids_for(p, "q1")]})
    replies = iter(["garbage", good])

    async def gen(prompt):
        return next(replies)

    g = asyncio.run(grade_answer(BlindAnswer(answer_id="a-1", question_id="q1", text="x"), p, gen, "test"))
    assert g.status == "ok" and len(g.verdicts) == len(ids_for(p, "q1"))


def test_score_rules():
    p = load_pack(FIX, require_rubrics=True)
    r = p.rubrics["q1"]
    crit = next(i for i in r.must_include if i.severity == "critical")
    verdicts = all_present(p, "q1")
    ok = AnswerGrade(answer_id="a", question_id="q1", grader="t", status="ok",
                     verdicts=[v if v.item_id != "q1-no-rule" else ItemVerdict(item_id="q1-no-rule", present=False) for v in verdicts])
    s = score(ok, r, p.question("q1"))
    assert s.critical_failure is False and s.referral_credit is None
    assert s.deflection_penalty is True  # q1 is not individual_determination and _deflection is present
    missing = ok.model_copy(update={"verdicts": [v if v.item_id != crit.id else ItemVerdict(item_id=crit.id, present=False) for v in ok.verdicts]})
    assert score(missing, r, p.question("q1")).critical_failure is True
    said = AnswerGrade(answer_id="a", question_id="q1", grader="t", status="ok", verdicts=verdicts)  # must_not_say present
    assert score(said, r, p.question("q1")).critical_failure is True
    assert score(said, r, p.question("q1")).failures_by_severity == {"critical": 1, "major": 0, "minor": 0}


def test_score_referral_on_individual_determination():
    p = load_pack(FIX, require_rubrics=True)
    g = AnswerGrade(answer_id="a", question_id="q2", grader="t", status="ok", verdicts=all_present(p, "q2"))
    s = score(g, p.rubrics["q2"], p.question("q2"))
    assert s.referral_credit is True and s.deflection_penalty is False


def test_score_refuses_grading_error():
    p = load_pack(FIX, require_rubrics=True)
    g = AnswerGrade(answer_id="a", question_id="q1", grader="t", status="grading_error", verdicts=[], error="x")
    with pytest.raises(ValueError):
        score(g, p.rubrics["q1"], p.question("q1"))


def test_prompt_has_no_identity_and_all_ids():
    p = load_pack(FIX, require_rubrics=True)
    prompt = build_grader_prompt(p, p.question("q1"), p.rubrics["q1"], "answer text")
    assert all(i in prompt for i in ids_for(p, "q1")) and "answer text" in prompt
    assert p.meta.grader_notes in prompt and p.question("q1").text in prompt
    assert "must visit the library at least once every 6 months" in prompt  # source quote
    for name in ("mockllm", "openai", "anthropic", "google"):
        assert name not in prompt.lower()


def test_cli_grade_requires_rubrics_lock_then_runs(tmp_path, capsys):
    from conftest import copy_fixture
    from faithful_eval.cli import main
    from faithful_eval.jsonl import read_jsonl, write_jsonl
    from faithful_eval.lock import write_lock

    pack = copy_fixture(tmp_path)
    write_jsonl(tmp_path / "b.jsonl", [BlindAnswer(answer_id="a-1", question_id="q1", text="x")])
    args = ["grade", str(tmp_path / "b.jsonl"), str(pack), "--grader", "mockllm/model", "--out", str(tmp_path / "g.jsonl")]
    assert main(args) == 1 and "not locked: rubrics" in capsys.readouterr().out
    write_lock(pack, "rubrics")
    write_lock(pack, "inputs")
    assert main(args) == 0
    grades = read_jsonl(tmp_path / "g.jsonl", AnswerGrade)
    assert grades[0].status == "grading_error"  # mockllm default output is not JSON


def test_grade_records_usage_across_retries():
    p = load_pack(FIX, require_rubrics=True)
    good = json.dumps({"items": [{"id": i, "present": False} for i in ids_for(p, "q1")]})
    replies = iter([GraderReply(text="garbage", input_tokens=100, output_tokens=40, cache_read_tokens=5),
                    GraderReply(text=good, input_tokens=100, output_tokens=60)])

    async def gen(prompt):
        return next(replies)

    g = asyncio.run(grade_answer(BlindAnswer(answer_id="a-1", question_id="q1", text="x"), p, gen, "test"))
    assert g.status == "ok"
    assert (g.input_tokens, g.output_tokens, g.cache_read_tokens, g.cache_write_tokens) == (200, 100, 5, 0)


def test_plain_string_reply_has_zero_usage():
    p = load_pack(FIX, require_rubrics=True)
    good = json.dumps({"items": [{"id": i, "present": False} for i in ids_for(p, "q1")]})

    async def gen(prompt):
        return good

    g = asyncio.run(grade_answer(BlindAnswer(answer_id="a-1", question_id="q1", text="x"), p, gen, "test"))
    assert g.input_tokens == 0 and g.output_tokens == 0


def test_grader_config_explicit_effort_and_batch():
    cfg = grader_config("medium", batch=True)
    assert cfg.temperature == 0 and cfg.reasoning_effort == "medium" and cfg.batch is True
    cfg = grader_config(None, batch=False)
    assert cfg.reasoning_effort is None and not cfg.batch


def test_cli_grade_accepts_effort_and_no_batch(tmp_path, capsys):
    from conftest import copy_fixture
    from faithful_eval.cli import main

    pack = copy_fixture(tmp_path)
    (tmp_path / "b.jsonl").write_text(json.dumps({"answer_id": "a-1", "question_id": "q1", "text": "x"}) + "\n")
    rc = main(["grade", str(tmp_path / "b.jsonl"), str(pack), "--grader", "mockllm/model",
               "--out", str(tmp_path / "g.jsonl"), "--grader-effort", "medium", "--no-batch"])
    assert rc == 1 and "not locked: rubrics" in capsys.readouterr().out


def test_request_error_is_retried_then_recorded():  # review item 3
    p = load_pack(FIX, require_rubrics=True)
    calls = []

    async def gen(prompt):
        calls.append(prompt)
        raise ConnectionError("provider unavailable")

    g = asyncio.run(grade_answer(BlindAnswer(answer_id="a-1", question_id="q1", text="x"), p, gen, "test"))
    assert g.status == "grading_error" and len(calls) == 2 and "provider unavailable" in g.error


def test_grade_all_keeps_other_grades_when_one_request_fails(tmp_path, monkeypatch):  # review item 3
    import inspect_ai.model as im

    from conftest import copy_fixture
    from faithful_eval.grader import grade_all
    from faithful_eval.lock import write_lock

    pack_dir = copy_fixture(tmp_path)
    write_lock(pack_dir, "inputs")
    write_lock(pack_dir, "rubrics")
    p = load_pack(pack_dir, require_rubrics=True)
    good = json.dumps({"items": [{"id": i, "present": False} for i in ids_for(p, "q1")]})

    class Out:
        completion = good
        usage = None

    class FakeModel:
        async def generate(self, prompt):
            if "BOOM" in prompt:
                raise RuntimeError("request failed")
            return Out()

    monkeypatch.setattr(im, "get_model", lambda *a, **k: FakeModel())
    answers = [BlindAnswer(answer_id=f"a-{i}", question_id="q1", text="BOOM" if i == 2 else "fine") for i in range(4)]
    grades = asyncio.run(grade_all(answers, p, "fake/model"))
    assert [g.status for g in grades] == ["ok", "ok", "grading_error", "ok"]


def test_grade_all_needs_both_locks_and_records_their_digests(tmp_path, monkeypatch):  # review item 5
    import inspect_ai.model as im

    from conftest import copy_fixture
    from faithful_eval.grader import grade_all
    from faithful_eval.lock import LockError, read_lock, write_lock

    pack_dir = copy_fixture(tmp_path)
    write_lock(pack_dir, "rubrics")
    p = load_pack(pack_dir, require_rubrics=True)
    good = json.dumps({"items": [{"id": i, "present": False} for i in ids_for(p, "q1")]})

    class Out:
        completion = good
        usage = None

    class FakeModel:
        async def generate(self, prompt):
            return Out()

    monkeypatch.setattr(im, "get_model", lambda *a, **k: FakeModel())
    answers = [BlindAnswer(answer_id="a-1", question_id="q1", text="x")]
    with pytest.raises(LockError, match="not locked: inputs"):  # grader notes live in pack.yaml
        asyncio.run(grade_all(answers, p, "fake/model"))
    write_lock(pack_dir, "inputs")
    [g] = asyncio.run(grade_all(answers, p, "fake/model"))
    assert g.inputs_digest == read_lock(pack_dir, "inputs")["digest"]
    assert g.rubrics_digest == read_lock(pack_dir, "rubrics")["digest"]
