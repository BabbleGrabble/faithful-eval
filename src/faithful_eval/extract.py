"""Turn Inspect logs into answer records with run metadata, flags and cost."""

from __future__ import annotations

import hashlib
import warnings
from datetime import date
from pathlib import Path

import yaml
from inspect_ai.log import read_eval_log
from pydantic import BaseModel


class Price(BaseModel):
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None
    batch_multiplier: float | None = None  # e.g. 0.5 for a 50% batch discount
    as_of: date
    source_url: str


def load_pricing(path: Path) -> dict[str, Price]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return {model: Price.model_validate(v) for model, v in data.items()}


def is_batch(generate_config: dict) -> bool:
    return bool(generate_config.get("batch"))


def cost_for(input_tokens: int, output_tokens: int, cache_read_tokens: int, cache_write_tokens: int, price: Price,
             batch: bool = False) -> float:
    read_rate = price.cache_read_per_mtok
    write_rate = price.cache_write_per_mtok
    if (cache_read_tokens and read_rate is None) or (cache_write_tokens and write_rate is None):
        warnings.warn("cache tokens priced at the input rate: no cache rate in pricing", stacklevel=2)
    read_rate = price.input_per_mtok if read_rate is None else read_rate
    write_rate = price.input_per_mtok if write_rate is None else write_rate
    multiplier = 1.0
    if batch:
        if price.batch_multiplier is None:
            warnings.warn("batch run priced at list rates: no batch_multiplier in pricing", stacklevel=2)
        else:
            multiplier = price.batch_multiplier
    return multiplier * (
        input_tokens * price.input_per_mtok
        + output_tokens * price.output_per_mtok
        + cache_read_tokens * read_rate
        + cache_write_tokens * write_rate
    ) / 1_000_000


class AnswerRecord(BaseModel):
    run_id: str
    model_requested: str
    model_returned: str
    config: str
    question_id: str
    epoch: int
    generate_config: dict
    system_prompt_sha256: str | None
    system_prompt_chars: int
    started_at: str
    completed_at: str
    pack_id: str
    pack_version: str
    inputs_digest: str
    text: str
    stop_reason: str
    truncated: bool
    empty: bool
    errored: bool
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int | None
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float | None
    prompt_date: str | None = None  # the date stated to the model; None for runs before the date line existed
    git_commit: str | None = None  # the code that produced the run; None for runs before it was recorded

    @property
    def key(self) -> str:
        return f"{self.model_requested}|{self.config}|{self.question_id}|{self.epoch}"


def parse_key(key: str) -> tuple[str, str, str, int]:
    model, config, question_id, epoch = key.rsplit("|", 3)
    return model, config, question_id, int(epoch)


def extract_answers(log_paths: list[Path], pricing: dict[str, Price]) -> list[AnswerRecord]:
    rows: list[AnswerRecord] = []
    for path in log_paths:
        log = read_eval_log(str(path))
        model_requested = log.eval.model
        gen = log.plan.config.model_dump(exclude_none=True) if log.plan else {}
        for s in log.samples or []:
            md = s.metadata or {}
            system = next((m.text for m in s.input if getattr(m, "role", None) == "system"), None) if isinstance(s.input, list) else None
            errored = s.error is not None
            out = s.output
            text = "" if errored or out is None else (out.completion or "")
            usage = out.usage if out is not None else None
            input_tokens = (usage.input_tokens if usage else 0) or 0
            output_tokens = (usage.output_tokens if usage else 0) or 0
            cache_read = (usage.input_tokens_cache_read if usage else 0) or 0
            cache_write = (usage.input_tokens_cache_write if usage else 0) or 0
            stop_reason = "error" if errored else (out.stop_reason if out and out.stop_reason else "unknown")
            price = pricing.get(model_requested)
            rows.append(
                AnswerRecord(
                    run_id=log.eval.run_id,
                    model_requested=model_requested,
                    model_returned=(out.model if out is not None and out.model else model_requested),
                    config=md["config"],
                    question_id=md["question_id"],
                    epoch=s.epoch,
                    generate_config=gen,
                    system_prompt_sha256=hashlib.sha256(system.encode()).hexdigest() if system else None,
                    system_prompt_chars=len(system) if system else 0,
                    started_at=str(s.started_at or log.stats.started_at),
                    completed_at=str(s.completed_at or log.stats.completed_at),
                    pack_id=md["pack_id"],
                    pack_version=md["pack_version"],
                    inputs_digest=md["inputs_digest"],
                    prompt_date=md.get("prompt_date"),
                    git_commit=md.get("git_commit"),
                    text=text,
                    stop_reason=stop_reason,
                    truncated=stop_reason in ("max_tokens", "model_length"),  # both mean the answer was cut off
                    empty=text.strip() == "",
                    errored=errored,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    reasoning_tokens=usage.reasoning_tokens if usage else None,
                    cache_read_tokens=cache_read,
                    cache_write_tokens=cache_write,
                    cost_usd=cost_for(input_tokens, output_tokens, cache_read, cache_write, price, is_batch(gen)) if price else None,
                )
            )
    return rows
