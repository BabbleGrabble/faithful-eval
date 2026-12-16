"""Small JSONL helpers for pydantic models."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(row.model_dump_json() + "\n")


def read_jsonl(path: Path, model: type[T]) -> list[T]:
    with Path(path).open() as f:
        return [model.model_validate_json(line) for line in f if line.strip()]
