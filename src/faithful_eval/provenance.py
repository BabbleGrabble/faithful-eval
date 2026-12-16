"""Which code produced a run: the git commit, and whether code or config had uncommitted changes."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WATCHED = ("src", "config")


def repo_state(root: Path = REPO_ROOT) -> tuple[str | None, list[str]]:
    """Return (HEAD commit, changed or untracked paths under src/ and config/). (None, []) outside a git repo."""

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, []
    status = git("status", "--porcelain", "--untracked-files=all", "--", *WATCHED)
    return commit, sorted(line[3:] for line in status.splitlines() if line.strip())
