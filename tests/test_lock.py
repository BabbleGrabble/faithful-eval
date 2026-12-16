import json

import pytest

from conftest import copy_fixture, edit_yaml
from faithful_eval.cli import main
from faithful_eval.lock import LockError, verify_lock, write_lock


def test_lock_roundtrip(tmp_path):
    pack = copy_fixture(tmp_path)
    path = write_lock(pack, "inputs")
    data = json.loads(path.read_text())
    assert data["kind"] == "inputs" and "sources/card-rules.md" in data["files"]
    assert verify_lock(pack, "inputs") == data["digest"] and len(data["digest"]) == 64


def test_edit_after_lock_is_refused(tmp_path):  # Review Focus 2
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    (pack / "sources" / "card-rules.md").write_text("edited")
    with pytest.raises(LockError, match="changed: sources/card-rules.md"):
        verify_lock(pack, "inputs")


def test_question_edit_after_lock_is_refused(tmp_path):
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    edit_yaml(pack / "questions.yaml", lambda qs: qs[0].update(text="reworded"))
    with pytest.raises(LockError, match="changed: questions.yaml"):
        verify_lock(pack, "inputs")


def test_not_locked(tmp_path):
    with pytest.raises(LockError, match="not locked: rubrics"):
        verify_lock(copy_fixture(tmp_path), "rubrics")


def test_rubric_edit_does_not_break_inputs_lock(tmp_path):
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    edit_yaml(pack / "rubrics.yaml", lambda r: r["q1"]["must_include"][0].update(text="reworded"))
    verify_lock(pack, "inputs")


def test_rubrics_lock_requires_rubrics(tmp_path):
    pack = copy_fixture(tmp_path)
    (pack / "rubrics.yaml").unlink()
    with pytest.raises(Exception, match="no rubric"):
        write_lock(pack, "rubrics")


def test_cli_lock_and_verify(tmp_path, capsys):
    pack = copy_fixture(tmp_path)
    assert main(["lock", "rubrics", str(pack)]) == 0
    assert "locked rubrics:" in capsys.readouterr().out
    assert main(["verify-lock", "rubrics", str(pack)]) == 0
    edit_yaml(pack / "rubrics.yaml", lambda r: r["q1"]["must_include"][0].update(text="x"))
    assert main(["verify-lock", "rubrics", str(pack)]) == 1
    assert "changed: rubrics.yaml" in capsys.readouterr().out


def test_known_wrong_answers_are_in_the_rubrics_lock(tmp_path):  # review item 5
    pack = copy_fixture(tmp_path)
    kw = pack / "known_wrong.yaml"
    kw.write_text("- id: kw1\n  question_id: q1\n  text: wrong\n  expected_failing_items: [q1-visit]\n")
    write_lock(pack, "rubrics")
    verify_lock(pack, "rubrics")
    kw.write_text("- id: kw1\n  question_id: q1\n  text: edited\n  expected_failing_items: [q1-visit]\n")
    with pytest.raises(LockError, match="changed: known_wrong.yaml"):
        verify_lock(pack, "rubrics")


def test_adding_known_wrong_after_rubrics_lock_is_refused(tmp_path):  # review item 5
    pack = copy_fixture(tmp_path)
    write_lock(pack, "rubrics")
    (pack / "known_wrong.yaml").write_text("[]\n")
    with pytest.raises(LockError, match="added: known_wrong.yaml"):
        verify_lock(pack, "rubrics")
