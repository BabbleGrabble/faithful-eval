import pytest
from inspect_ai.log import read_eval_log

from conftest import copy_fixture
from faithful_eval.inspect_task import ModelSpec, generate_config_for, load_models, run_matrix
from faithful_eval.lock import LockError, write_lock

MOCK = {"mock": ModelSpec(model="mockllm/model", reasoning_effort="none")}


def test_run_matrix_with_mock_model(tmp_path):
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    logs = run_matrix(pack, MOCK, epochs=3, log_dir=tmp_path / "logs")
    assert len(logs) == 2  # one per config
    log = read_eval_log(logs[0])
    assert log.status == "success" and len(log.samples) == 2 * 3
    assert log.samples[0].metadata["inputs_digest"]


def test_official_docs_run_sends_documents(tmp_path):
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    logs = run_matrix(pack, MOCK, epochs=1, log_dir=tmp_path / "logs")
    configs = {read_eval_log(p).samples[0].metadata["config"]: read_eval_log(p) for p in logs}
    first = configs["official_docs"].samples[0].input
    assert first[0].role == "system" and "Riverbend" in first[0].text


def test_run_refuses_without_inputs_lock(tmp_path):
    with pytest.raises(LockError):
        run_matrix(copy_fixture(tmp_path), MOCK, 1, tmp_path / "logs")


def test_model_spec_requires_explicit_reasoning(tmp_path):
    (tmp_path / "m.yaml").write_text("x: {model: openai/foo}\n")
    with pytest.raises(ValueError, match="reasoning"):
        load_models(tmp_path / "m.yaml")


def test_load_models(tmp_path):
    (tmp_path / "m.yaml").write_text("a: {model: openai/foo, reasoning_effort: medium}\nb: {model: x/y, reasoning_tokens: 4000}\n")
    m = load_models(tmp_path / "m.yaml")
    assert m["a"].reasoning_effort == "medium" and m["b"].reasoning_tokens == 4000


def test_generate_config_max_tokens():
    cfg = generate_config_for(ModelSpec(model="m", reasoning_effort="low"))
    assert cfg.max_tokens == 16000 and cfg.reasoning_effort == "low"


def test_generate_config_batch_and_cache_by_default():
    cfg = generate_config_for(ModelSpec(model="m", reasoning_effort="low"))
    assert cfg.cache_prompt is True and cfg.batch is True


def test_generate_config_no_batch():
    cfg = generate_config_for(ModelSpec(model="m", reasoning_effort="low"), batch=False)
    assert not cfg.batch and cfg.cache_prompt is True


def test_cli_run_accepts_no_batch(tmp_path, capsys):
    from faithful_eval.cli import main

    (tmp_path / "m.yaml").write_text("mock: {model: mockllm/model, reasoning_effort: none}\n")
    rc = main(["run", str(copy_fixture(tmp_path)), "--models", str(tmp_path / "m.yaml"), "--epochs", "1",
               "--log-dir", str(tmp_path / "l"), "--no-batch"])
    assert rc == 1 and "not locked: inputs" in capsys.readouterr().out


def test_cli_run_refuses_unlocked(tmp_path, capsys):
    from faithful_eval.cli import main

    (tmp_path / "m.yaml").write_text("mock: {model: mockllm/model, reasoning_effort: none}\n")
    rc = main(["run", str(copy_fixture(tmp_path)), "--models", str(tmp_path / "m.yaml"), "--epochs", "1", "--log-dir", str(tmp_path / "l")])
    assert rc == 1 and "not locked: inputs" in capsys.readouterr().out


def test_run_matrix_question_subset(tmp_path):
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    logs = run_matrix(pack, MOCK, epochs=1, log_dir=tmp_path / "logs", batch=False, question_ids=["q2"])
    assert len(logs) == 2
    for p in logs:
        assert [s.id for s in read_eval_log(p).samples] == ["q2"]


def test_run_matrix_rejects_unknown_question(tmp_path):
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    with pytest.raises(ValueError, match="unknown question: zz"):
        run_matrix(pack, MOCK, epochs=1, log_dir=tmp_path / "logs", question_ids=["q1", "zz"])


def test_cli_run_questions_option(tmp_path, capsys, monkeypatch):
    import faithful_eval.provenance as pv
    from faithful_eval.cli import main

    monkeypatch.setattr(pv, "repo_state", lambda root=None: ("abc1234", []))

    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    (tmp_path / "m.yaml").write_text("mock: {model: mockllm/model, reasoning_effort: none}\n")
    rc = main(["run", str(pack), "--models", str(tmp_path / "m.yaml"), "--epochs", "1",
               "--log-dir", str(tmp_path / "l"), "--no-batch", "--questions", "q1"])
    assert rc == 0 and "wrote 2 logs" in capsys.readouterr().out


def test_run_matrix_gives_every_sample_the_same_date(tmp_path):
    from datetime import date

    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    logs = run_matrix(pack, MOCK, epochs=1, log_dir=tmp_path / "logs", batch=False, today=date(2027, 1, 4))
    for path in logs:
        for s in read_eval_log(str(path)).samples:
            assert s.input[0].role == "system"
            assert s.input[0].text.startswith("Today's date is January 4, 2027.")
            assert s.metadata["prompt_date"] == "2027-01-04"


TWO = {"a": ModelSpec(model="mockllm/model", reasoning_effort="none"),
       "b": ModelSpec(model="mockllm/other", reasoning_effort="none")}


def test_run_matrix_is_one_resumable_eval_set(tmp_path):  # review item 2
    from datetime import date

    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    d = date(2027, 1, 4)
    first = run_matrix(pack, TWO, epochs=1, log_dir=tmp_path / "logs", batch=False, today=d)
    assert len(first) == 4  # 2 models x 2 configs, run together
    files = sorted((tmp_path / "logs").glob("*.eval"))
    again = run_matrix(pack, TWO, epochs=1, log_dir=tmp_path / "logs", batch=False, today=d)
    assert sorted(map(str, again)) == sorted(map(str, first))  # finished work is reused, not rerun
    assert sorted((tmp_path / "logs").glob("*.eval")) == files
    for p in first:
        assert read_eval_log(str(p), header_only=True).eval.metadata["prompt_date"] == "2027-01-04"


def test_run_matrix_refuses_a_different_date_in_the_same_log_dir(tmp_path):  # review item 2
    from datetime import date

    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    run_matrix(pack, MOCK, epochs=1, log_dir=tmp_path / "logs", batch=False, today=date(2027, 1, 4))
    with pytest.raises(ValueError, match="--date 2027-01-04"):
        run_matrix(pack, MOCK, epochs=1, log_dir=tmp_path / "logs", batch=False, today=date(2027, 1, 5))


def test_run_matrix_raises_when_the_eval_set_is_incomplete(tmp_path, monkeypatch):  # review item 2
    import faithful_eval.inspect_task as it

    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    monkeypatch.setattr(it, "eval_set", lambda *a, **k: (False, []))
    with pytest.raises(RuntimeError, match="rerun the same command"):
        run_matrix(pack, MOCK, epochs=1, log_dir=tmp_path / "logs", batch=False)


def test_run_records_git_commit(tmp_path):  # review item 10
    from faithful_eval.extract import extract_answers

    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    logs = run_matrix(pack, MOCK, epochs=1, log_dir=tmp_path / "logs", batch=False, git_commit="abc1234")
    assert {r.git_commit for r in extract_answers(logs, {})} == {"abc1234"}


def _models_file(tmp_path):
    (tmp_path / "m.yaml").write_text("mock: {model: mockllm/model, reasoning_effort: none}\n")
    return str(tmp_path / "m.yaml")


def test_cli_run_reports_failures_and_passes_the_date(tmp_path, capsys, monkeypatch):  # review item 2
    import faithful_eval.inspect_task as it
    import faithful_eval.provenance as pv
    from faithful_eval.cli import main

    seen = {}

    def fake_run_matrix(*a, **k):
        seen.update(k)
        raise RuntimeError("2 of 6 tasks did not finish")

    monkeypatch.setattr(it, "run_matrix", fake_run_matrix)
    monkeypatch.setattr(pv, "repo_state", lambda root=None: ("abc1234", []))
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    rc = main(["run", str(pack), "--models", _models_file(tmp_path), "--log-dir",
               str(tmp_path / "l"), "--date", "2027-01-04"])
    out = capsys.readouterr().out
    assert rc == 1 and "2 of 6 tasks did not finish" in out
    assert str(seen["today"]) == "2027-01-04" and seen["git_commit"] == "abc1234"


def test_cli_run_refuses_uncommitted_code_or_config(tmp_path, capsys, monkeypatch):  # review item 10
    import faithful_eval.provenance as pv
    from faithful_eval.cli import main

    monkeypatch.setattr(pv, "repo_state", lambda root=None: ("abc1234", ["src/faithful_eval/prompts.py"]))
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    rc = main(["run", str(pack), "--models", _models_file(tmp_path), "--log-dir", str(tmp_path / "l")])
    out = capsys.readouterr().out
    assert rc == 1 and "uncommitted changes" in out and "src/faithful_eval/prompts.py" in out


def test_repo_state_reports_commit_and_only_src_or_config_changes(tmp_path):  # review item 10
    import subprocess

    from faithful_eval.provenance import repo_state

    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    for d in ("src", "config", "runs"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "f.txt").write_text("1")
    git("add", ".")
    git("commit", "-qm", "init")
    commit, dirty = repo_state(tmp_path)
    assert len(commit) == 40 and dirty == []
    (tmp_path / "runs" / "f.txt").write_text("2")  # run outputs may change
    (tmp_path / "config" / "f.txt").write_text("2")
    (tmp_path / "src" / "new.py").write_text("x")
    assert repo_state(tmp_path)[1] == ["config/f.txt", "src/new.py"]


def test_cli_refuses_a_date_mismatch_before_announcing_the_date(tmp_path, capsys, monkeypatch):
    from datetime import date

    import faithful_eval.provenance as pv
    from faithful_eval.cli import main

    monkeypatch.setattr(pv, "repo_state", lambda root=None: ("abc1234", []))
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    run_matrix(pack, MOCK, epochs=1, log_dir=tmp_path / "logs", batch=False, today=date(2026, 12, 16))
    rc = main(["run", str(pack), "--models", _models_file(tmp_path), "--epochs", "1", "--log-dir",
               str(tmp_path / "logs"), "--no-batch", "--date", "2027-01-04"])
    out = capsys.readouterr().out
    assert rc == 1 and "pass --date 2026-12-16" in out
    assert "pass --date 2027-01-04" not in out
