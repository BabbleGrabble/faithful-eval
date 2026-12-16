"""Answer generation through Inspect AI. All Inspect imports for generation live here."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from inspect_ai import Task, eval as inspect_eval, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig
from inspect_ai.solver import generate
from pydantic import BaseModel, model_validator

from faithful_eval.lock import verify_lock
from faithful_eval.pack import load_pack
from faithful_eval.prompts import CONFIGS, Config, build_messages

MAX_TOKENS = 16000

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class ModelSpec(BaseModel):
    model: str
    reasoning_effort: ReasoningEffort | None = None
    reasoning_tokens: int | None = None

    @model_validator(mode="after")
    def _reasoning_is_explicit(self) -> "ModelSpec":
        if self.reasoning_effort is None and self.reasoning_tokens is None:
            raise ValueError(
                f"{self.model}: set reasoning_effort or reasoning_tokens explicitly "
                "(use reasoning_effort: none for non-reasoning models)"
            )
        return self


def load_models(path: Path) -> dict[str, ModelSpec]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return {label: ModelSpec.model_validate(spec) for label, spec in data.items()}


def generate_config_for(spec: ModelSpec, batch: bool = True) -> GenerateConfig:
    # Caching and batch processing lower cost and latency only; neither changes what a model is asked.
    return GenerateConfig(
        max_tokens=MAX_TOKENS,
        reasoning_effort=spec.reasoning_effort,
        reasoning_tokens=spec.reasoning_tokens,
        cache_prompt=True,
        batch=True if batch else None,
    )


def _to_inspect(messages: list[dict[str, str]]):
    out = []
    for m in messages:
        cls = ChatMessageSystem if m["role"] == "system" else ChatMessageUser
        out.append(cls(content=m["content"]))
    return out


def build_task(pack: str | Path, config: Config, generate_config: GenerateConfig | None = None,
               today: date | None = None) -> Task:
    pack_root = Path(pack)
    today = today or date.today()
    digest = verify_lock(pack_root, "inputs")
    p = load_pack(pack_root)
    samples = [
        Sample(
            id=q.id,
            input=_to_inspect(build_messages(q, config, p, today)),
            metadata={
                "question_id": q.id,
                "config": config,
                "pack_id": p.meta.id,
                "pack_version": p.meta.version,
                "inputs_digest": digest,
                "prompt_date": today.isoformat(),
            },
        )
        for q in p.questions
    ]
    return Task(
        dataset=samples,
        solver=[generate()],
        config=generate_config or GenerateConfig(max_tokens=MAX_TOKENS),
        name=f"faithful_{p.meta.id}_{config}",
        fail_on_error=False,  # record errored samples instead of aborting the run
    )


@task
def faithful(pack: str, config: str) -> Task:
    """Inspect entry point: inspect eval src/faithful_eval/inspect_task.py@faithful -T pack=... -T config=..."""
    return build_task(pack, config)  # type: ignore[arg-type]


def run_matrix(pack_dir: Path, models: dict[str, ModelSpec], epochs: int, log_dir: Path, batch: bool = True,
               question_ids: list[str] | None = None, today: date | None = None) -> list[Path]:
    """Run every model x config with the given epochs (optionally a subset of questions); return the log file paths.

    Every prompt in the run states the same date (today unless given), even if a batch finishes the next day.
    """
    today = today or date.today()
    verify_lock(Path(pack_dir), "inputs")
    if question_ids is not None:
        known = {q.id for q in load_pack(Path(pack_dir)).questions}
        unknown = [q for q in question_ids if q not in known]
        if unknown:
            raise ValueError("unknown question: " + ", ".join(unknown))
    paths: list[Path] = []
    for spec in models.values():
        for config in CONFIGS:
            t = build_task(pack_dir, config, generate_config_for(spec, batch), today)
            logs = inspect_eval(
                t, model=spec.model, epochs=epochs, log_dir=str(log_dir), display="none", sample_id=question_ids
            )
            for log in logs:
                if log.status != "success":
                    raise RuntimeError(f"run failed for {spec.model} {config}: {log.status} {log.error}")
                paths.append(Path(log.location))
    return paths
