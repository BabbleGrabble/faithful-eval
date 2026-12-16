import pytest

from conftest import FIX, copy_fixture, edit_yaml
from faithful_eval.cli import main
from faithful_eval.pack import PackError, load_pack


def test_loads_fixture():
    p = load_pack(FIX, require_rubrics=True)
    assert p.meta.id == "sample-pack"
    assert len(p.questions) == 2 and len(p.rubrics) == 2
    assert "individual_determination" in p.question("q2").tags


def test_quote_must_appear_in_source(tmp_path):
    pack = copy_fixture(tmp_path)
    edit_yaml(pack / "rubrics.yaml", lambda r: r["q1"]["must_include"][0].update(quote="text not in source"))
    with pytest.raises(PackError, match="q1.*quote not found"):
        load_pack(pack)


def test_quote_match_ignores_case_and_whitespace(tmp_path):
    pack = copy_fixture(tmp_path)
    edit_yaml(pack / "rubrics.yaml", lambda r: r["q1"]["must_include"][0].update(quote="MUST visit   the\nlibrary"))
    load_pack(pack)


def test_reports_all_problems_at_once(tmp_path):
    pack = copy_fixture(tmp_path)
    edit_yaml(pack / "questions.yaml", lambda qs: (qs[0].update(topic_area="nope"), qs[1].update(tags=["changed_rule"])))
    with pytest.raises(PackError) as exc:
        load_pack(pack)
    msg = str(exc.value)
    assert "topic_area" in msg and "changed_on" in msg


def test_unknown_source_and_duplicate_ids(tmp_path):
    pack = copy_fixture(tmp_path)
    edit_yaml(pack / "rubrics.yaml", lambda r: r["q2"]["must_include"][1].update(source_id="nope", id="q2-exempt"))
    with pytest.raises(PackError) as exc:
        load_pack(pack)
    msg = str(exc.value)
    assert "unknown source" in msg and "duplicate" in msg


def test_require_rubrics(tmp_path):
    pack = copy_fixture(tmp_path)
    (pack / "rubrics.yaml").unlink()
    assert load_pack(pack).rubrics == {}
    with pytest.raises(PackError, match="no rubric"):
        load_pack(pack, require_rubrics=True)


def test_source_text():
    p = load_pack(FIX)
    assert "Riverbend" in p.source_text("card-rules")


def test_cli_validate_pack(capsys):
    assert main(["validate-pack", str(FIX), "--require-rubrics"]) == 0
    assert "OK: 2 questions, 1 sources, 2 rubrics" in capsys.readouterr().out


def test_cli_validate_pack_error(tmp_path, capsys):
    pack = copy_fixture(tmp_path)
    edit_yaml(pack / "rubrics.yaml", lambda r: r["q1"]["must_include"][0].update(quote="zzz"))
    assert main(["validate-pack", str(pack)]) == 1
    assert "quote not found" in capsys.readouterr().out
