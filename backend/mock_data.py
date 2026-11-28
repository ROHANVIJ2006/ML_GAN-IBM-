from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import get_paths


@lru_cache(maxsize=32)
def _load_json_cached(path_str: str) -> Any:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def load_example(filename: str) -> Any:
    p = get_paths().examples_dir / filename
    if not p.exists():
        raise FileNotFoundError(f"Mock example file missing: {p}")
    return _load_json_cached(str(p))


def load_mock_csv(filename: str = "synthetic_sample.csv") -> str:
    p = get_paths().examples_dir / filename
    if p.exists():
        return p.read_text(encoding="utf-8")
    return "age,balance,job,education,subscribed\n35,1200,admin,tertiary,no\n42,2400,mgmt,secondary,yes\n"
