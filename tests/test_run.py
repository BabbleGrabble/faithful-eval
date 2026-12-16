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


def test_cli_run_questions_option(tmp_path, capsys):
    from faithful_eval.cli import main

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
