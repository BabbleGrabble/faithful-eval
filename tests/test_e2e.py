"""End to end on the fictional fixture with the mock model: lock, run, extract, blind, grade, report."""

import asyncio
import json

from conftest import FIX, copy_fixture
from faithful_eval.blind import BlindAnswer, presence_items
from faithful_eval.cli import main
from faithful_eval.grader import grade_answer
from faithful_eval.jsonl import read_jsonl, write_jsonl
from faithful_eval.pack import load_pack
from faithful_eval.validate import ValidationReport


def test_end_to_end(tmp_path, capsys, monkeypatch):
    import faithful_eval.provenance as pv

    monkeypatch.setattr(pv, "repo_state", lambda root=None: ("abc1234", []))  # the working tree may be mid-edit
    pack = copy_fixture(tmp_path)
    run = tmp_path / "run"
    (tmp_path / "models.yaml").write_text("mock: {model: mockllm/model, reasoning_effort: none}\n")
    assert main(["lock", "inputs", str(pack)]) == 0
    assert main(["run", str(pack), "--models", str(tmp_path / "models.yaml"), "--epochs", "2", "--log-dir", str(run / "logs")]) == 0
    assert main(["extract", str(run / "logs"), "--out", str(run / "answers.jsonl")]) == 0
    assert main(["blind", str(run / "answers.jsonl"), "--seed", "11"]) == 0
    assert main(["lock", "rubrics", str(pack)]) == 0

    p = load_pack(pack, require_rubrics=True)

    async def gen_for(qid):
        items = [{"id": i[0], "present": i[1] == "must_include"} for i in presence_items(p, qid)]
        return json.dumps({"items": items})

    blind = read_jsonl(run / "blind_answers.jsonl", BlindAnswer)
    grades = [asyncio.run(grade_answer(b, p, lambda _prompt, q=b.question_id: gen_for(q), "fake-grader")) for b in blind]
    write_jsonl(run / "ai_grades.jsonl", grades)
    (run / "validation.json").write_text(ValidationReport(
        n_human_answers=4, human_critical=10, ai_caught=10, ai_false_alarms=0, known_wrong_total=0,
        known_wrong_caught=0, recall=1.0, precision=1.0, item_agreement=1.0, recall_by_model={"mockllm/model": 1.0},
        grader="fake-grader", second_grader=None, second_grader_critical_agreement=None, sufficient=True,
        passed=True, notes=[]).model_dump_json())

    assert main(["report", str(run), str(pack)]) == 0
    md = (run / "report.md").read_text()
    assert "fAIthful: testing whether AI gets high-stakes rules right" in md
    assert "| mockllm/model | closed_book | 0% | 0% to 0% | 4 |" in md  # 2 questions x 2 epochs, all correct
    assert "### Official documents vs. memory" in md and "| all models | 2 | 0% | 0% | 0 points (0 to 0) |" in md
    assert len((run / "results.jsonl").read_text().splitlines()) == 2 * 2 * 2


def test_cli_loads_dotenv_from_cwd(tmp_path, monkeypatch):
    import os

    from faithful_eval.cli import main

    monkeypatch.delenv("FAITHFUL_TEST_DOTENV", raising=False)
    (tmp_path / ".env").write_text("FAITHFUL_TEST_DOTENV=loaded\n")
    monkeypatch.chdir(tmp_path)
    main(["validate-pack", str(FIX)])
    assert os.environ.get("FAITHFUL_TEST_DOTENV") == "loaded"
    monkeypatch.delenv("FAITHFUL_TEST_DOTENV")
