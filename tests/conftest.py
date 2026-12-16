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
