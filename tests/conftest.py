import shutil
from pathlib import Path
from typing import Any, Callable

import yaml

FIX = Path(__file__).parent / "fixtures" / "sample-pack"


def copy_fixture(tmp_path: Path) -> Path:
    dest = tmp_path / "sample-pack"
    shutil.copytree(FIX, dest)
    return dest


def edit_yaml(path: Path, fn: Callable[[Any], Any]) -> None:
    data = yaml.safe_load(path.read_text())
    fn(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def make_answer(model="openai/x", config="closed_book", question_id="q1", epoch=1, text="an answer", **kw):
    from faithful_eval.extract import AnswerRecord

    base = dict(
        run_id="r1", model_requested=model, model_returned=model + "-2026", config=config,
        question_id=question_id, epoch=epoch, generate_config={"max_tokens": 16000},
        system_prompt_sha256=None, system_prompt_chars=0, started_at="2026-12-23T00:00:00+00:00",
        completed_at="2026-12-23T00:01:00+00:00", pack_id="sample-pack", pack_version="0.1.0",
        inputs_digest="d" * 64, text=text, stop_reason="stop", truncated=False, empty=not text.strip(),
        errored=False, input_tokens=100, output_tokens=50, reasoning_tokens=None,
        cache_read_tokens=0, cache_write_tokens=0, cost_usd=0.001,
    )
    base.update(kw)
    return AnswerRecord(**base)


def fake_answers(models=("openai/x", "anthropic/y"), configs=("closed_book", "official_docs"), questions=("q1", "q2"), epochs=1):
    return [
        make_answer(m, c, q, e, text=f"answer from {m} {c} {q} {e}")
        for m in models for c in configs for q in questions for e in range(1, epochs + 1)
    ]
