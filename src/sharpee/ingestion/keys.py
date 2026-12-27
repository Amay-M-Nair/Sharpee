"""Keys for data sources, from the environment or from .env in the project folder.

.env is never committed, and nothing here shows a value.
"""

import os
from pathlib import Path

from ..config import ROOT
from .provider import MissingKey


def read_key(name: str, folder: Path = ROOT) -> str:
    if value := os.environ.get(name, "").strip():
        return value
    file = folder / ".env"
    for line in file.read_text(encoding="utf-8-sig").splitlines() if file.exists() else []:
        left, _, right = line.partition("=")
        if left.strip() == name and (value := right.strip().strip("\"'")):
            return value
    raise MissingKey(f"no key yet: fill in {name} in the file .env (docs/data_sources.md)")
