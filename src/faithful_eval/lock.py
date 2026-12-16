"""Locks: freeze a pack's inputs before runs, and its rubrics before grading."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import yaml

from faithful_eval.pack import load_pack

LockKind = Literal["inputs", "rubrics"]
INPUT_BASE_FILES = ("pack.yaml", "questions.yaml", "sources.yaml")
RUBRIC_FILES = ("rubrics.yaml",)
OPTIONAL_RUBRIC_FILES = ("known_wrong.yaml",)  # the grader check's planted errors are part of the answer key


class LockError(Exception):
    """A lock is missing or the locked files changed."""


def _lock_path(pack_root: Path, kind: LockKind) -> Path:
    return Path(pack_root) / "locks" / f"{kind}.lock.json"


def _covered_files(pack_root: Path, kind: LockKind) -> list[str]:
    if kind == "rubrics":
        return list(RUBRIC_FILES) + [f for f in OPTIONAL_RUBRIC_FILES if (Path(pack_root) / f).exists()]
    files = list(INPUT_BASE_FILES)
    sources = yaml.safe_load((Path(pack_root) / "sources.yaml").read_text()) or []
    files += [s["file"] for s in sources if isinstance(s, dict) and "file" in s]
    return files


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(files: dict[str, str]) -> str:
    lines = "\n".join(f"{k}:{v}" for k, v in sorted(files.items()))
    return hashlib.sha256(lines.encode()).hexdigest()


def write_lock(pack_root: Path, kind: LockKind) -> Path:
    """Validate the pack, hash the covered files, and write locks/<kind>.lock.json."""
    pack_root = Path(pack_root)
    load_pack(pack_root, require_rubrics=(kind == "rubrics"))
    files = {rel: _sha(pack_root / rel) for rel in _covered_files(pack_root, kind)}
    data = {
        "kind": kind,
        "locked_at": datetime.now(timezone.utc).isoformat(),
        "files": files,
        "digest": _digest(files),
    }
    path = _lock_path(pack_root, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


def read_lock(pack_root: Path, kind: LockKind) -> dict:
    path = _lock_path(pack_root, kind)
    if not path.exists():
        raise LockError(f"not locked: {kind}")
    return json.loads(path.read_text())


def verify_lock(pack_root: Path, kind: LockKind) -> str:
    """Return the lock digest, or raise LockError naming each changed, missing or added file."""
    pack_root = Path(pack_root)
    data = read_lock(pack_root, kind)
    locked: dict[str, str] = data["files"]
    current = _covered_files(pack_root, kind)
    problems = []
    for rel, sha in sorted(locked.items()):
        path = pack_root / rel
        if not path.exists():
            problems.append(f"missing: {rel}")
        elif _sha(path) != sha:
            problems.append(f"changed: {rel}")
    for rel in sorted(set(current) - set(locked)):
        problems.append(f"added: {rel}")
    if problems:
        raise LockError(f"{kind} lock does not match:\n" + "\n".join(problems))
    return data["digest"]
