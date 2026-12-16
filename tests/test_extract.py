from datetime import date

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from conftest import copy_fixture
from faithful_eval.extract import Price, cost_for, extract_answers, is_batch, load_pricing, parse_key
from faithful_eval.inspect_task import ModelSpec, build_task, generate_config_for
from faithful_eval.lock import write_lock


def mock_run(tmp_path, epochs=1, outputs=None, stop_reasons=None):
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    paths = []
    for config in ("closed_book", "official_docs"):
        kwargs = {}
        if outputs is not None:
            kwargs["custom_outputs"] = [
                ModelOutput.from_content("mockllm/model", o, stop_reason=r) for o, r in zip(outputs, stop_reasons)
            ] * epochs
        model = get_model("mockllm/model", **kwargs)
        t = build_task(pack, config, generate_config_for(ModelSpec(model="mockllm/model", reasoning_effort="none")))
        log = inspect_eval(t, model=model, epochs=epochs, log_dir=str(tmp_path / "logs"), display="none")[0]
        paths.append(log.location)
    return paths


def test_extract_from_mock_run(tmp_path):
    logs = mock_run(tmp_path, epochs=2)
    rows = extract_answers(logs, {})
    assert len(rows) == 2 * 2 * 2
    r = rows[0]
    assert r.model_returned and r.model_requested == "mockllm/model" and r.inputs_digest and r.pack_id == "sample-pack"
    assert r.generate_config["max_tokens"] == 16000 and r.generate_config["reasoning_effort"] == "none"
    assert r.cost_usd is None and r.epoch in (1, 2)
    assert parse_key(r.key) == (r.model_requested, r.config, r.question_id, r.epoch)
    docs = [x for x in rows if x.config == "official_docs"][0]
    assert docs.system_prompt_sha256 and docs.system_prompt_chars > 100
    closed = [x for x in rows if x.config == "closed_book"][0]
    assert closed.system_prompt_sha256 and closed.system_prompt_chars < 100  # the date line only
    assert {x.prompt_date for x in rows} == {date.today().isoformat()}


def test_cost_computed():
    price = Price(input_per_mtok=3.0, output_per_mtok=15.0, cache_read_per_mtok=0.3, cache_write_per_mtok=None,
                  as_of=date(2026, 12, 20), source_url="u")
    assert cost_for(1_000_000, 500_000, 0, 0, price) == pytest.approx(10.5)
    assert cost_for(0, 0, 1_000_000, 0, price) == pytest.approx(0.3)
    with pytest.warns(UserWarning, match="input rate"):
        assert cost_for(0, 0, 0, 1_000_000, price) == pytest.approx(3.0)  # no cache-write rate


def test_batch_discount_applied():
    price = Price(input_per_mtok=3.0, output_per_mtok=15.0, cache_read_per_mtok=0.3, cache_write_per_mtok=3.75,
                  batch_multiplier=0.5, as_of=date(2026, 12, 20), source_url="u")
    assert cost_for(1_000_000, 500_000, 1_000_000, 0, price, batch=True) == pytest.approx((3.0 + 7.5 + 0.3) * 0.5)
    assert cost_for(1_000_000, 500_000, 1_000_000, 0, price, batch=False) == pytest.approx(3.0 + 7.5 + 0.3)


def test_batch_without_multiplier_warns():
    price = Price(input_per_mtok=1.0, output_per_mtok=2.0, as_of=date(2026, 12, 20), source_url="u")
    with pytest.warns(UserWarning, match="batch"):
        assert cost_for(1_000_000, 0, 0, 0, price, batch=True) == pytest.approx(1.0)


def test_is_batch():
    assert is_batch({"batch": True}) and is_batch({"batch": 100}) and is_batch({"batch": {"size": 50}})
    assert not is_batch({}) and not is_batch({"batch": None}) and not is_batch({"batch": False})


def test_priced_extract(tmp_path):
    logs = mock_run(tmp_path, epochs=1)
    price = Price(input_per_mtok=1.0, output_per_mtok=2.0, cache_read_per_mtok=None, cache_write_per_mtok=None,
                  batch_multiplier=0.5, as_of=date(2026, 12, 20), source_url="u")
    rows = extract_answers(logs, {"mockllm/model": price})
    assert all(r.cost_usd is not None and r.cost_usd > 0 for r in rows)
    for r in rows:  # runs default to batch, so the batch rate applies
        assert is_batch(r.generate_config)
        assert r.cost_usd == pytest.approx(0.5 * (r.input_tokens * 1.0 + r.output_tokens * 2.0) / 1_000_000)


def test_empty_and_truncated_kept(tmp_path):  # Review Focus 4
    logs = mock_run(tmp_path, epochs=1, outputs=["", "x" * 10], stop_reasons=["stop", "max_tokens"])
    rows = extract_answers(logs, {})
    assert len(rows) == 2 * 2  # nothing dropped
    assert any(r.empty and not r.truncated for r in rows)
    assert any(r.truncated for r in rows)


def test_load_pricing(tmp_path):
    (tmp_path / "p.yaml").write_text(
        "openai/x: {input_per_mtok: 1.25, output_per_mtok: 10, cache_read_per_mtok: 0.125, as_of: 2026-12-20, source_url: 'https://example.com'}\n"
    )
    p = load_pricing(tmp_path / "p.yaml")
    assert p["openai/x"].cache_write_per_mtok is None and p["openai/x"].input_per_mtok == 1.25


def test_cli_extract(tmp_path, capsys):
    from faithful_eval.cli import main
    from faithful_eval.extract import AnswerRecord
    from faithful_eval.jsonl import read_jsonl

    mock_run(tmp_path, epochs=1)
    assert main(["extract", str(tmp_path / "logs"), "--out", str(tmp_path / "a.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "4 answers" in out and "unpriced models: mockllm/model" in out
    assert len(read_jsonl(tmp_path / "a.jsonl", AnswerRecord)) == 4


def test_model_length_counts_as_cut_off(tmp_path):  # review item 10
    logs = mock_run(tmp_path, outputs=["partial", "partial"], stop_reasons=["model_length", "model_length"])
    rows = extract_answers(logs, {})
    assert rows and all(r.truncated for r in rows)
