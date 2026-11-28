from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MAX_UPLOAD_MB = int(os.getenv("PRIVSYNTH_MAX_UPLOAD_MB", "500"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024  # 500 MB default
CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://localhost:8443",
]
PROGRESS_STEPS = ("split_data", "train_generators", "privacy_attacks", "evaluate", "confirm_winner")


@dataclass(frozen=True)
class AppPaths:
    base_dir: Path
    data_dir: Path
    raw_dir: Path
    synthetic_dir: Path
    results_dir: Path
    legacy_results_dir: Path
    static_dir: Path
    examples_dir: Path
    db_path: Path

    def ensure(self) -> "AppPaths":
        for d in (self.data_dir, self.raw_dir, self.synthetic_dir, self.results_dir, self.legacy_results_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self


def get_paths() -> AppPaths:
    data_dir = Path(os.getenv("PRIVSYNTH_DATA_DIR", str(BASE_DIR / "data")))
    legacy_results_dir = Path(os.getenv("PRIVSYNTH_LEGACY_RESULTS_DIR", str(BASE_DIR / "results")))
    db_path = Path(os.getenv("PRIVSYNTH_DB_PATH", str(data_dir / "privsynth.db")))
    return AppPaths(
        base_dir=BASE_DIR,
        data_dir=data_dir,
        raw_dir=data_dir / "raw",
        synthetic_dir=data_dir / "synthetic",
        results_dir=data_dir / "results",
        legacy_results_dir=legacy_results_dir,
        static_dir=BASE_DIR / "static",
        examples_dir=BASE_DIR / "docs" / "api_examples",
        db_path=db_path,
    ).ensure()


def get_db_url() -> str:
    env_url = os.getenv("PRIVSYNTH_DB_URL")
    if env_url:
        return env_url
    return f"sqlite:///{get_paths().db_path.as_posix()}"


def is_mock_mode() -> bool:
    return os.getenv("MOCK_MODE", "").strip().lower() in ("1", "true", "yes", "on")
