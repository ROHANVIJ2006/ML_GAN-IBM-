"""seed_demo.py – Seed the PrivSynth database with a tiny demo dataset and
experiment so every API endpoint returns real data when the frontend first loads.

Usage (from PrivSynth/ root):
    python scripts/seed_demo.py

Env vars honoured:
    PRIVSYNTH_DB_PATH   – defaults to data/privsynth.db
    PRIVSYNTH_DATA_DIR  – defaults to data/
    MOCK_MODE           – set to "1" to skip the real experiment (fast, for CI)
"""
from __future__ import annotations

import csv
import io
import os
import pathlib
import random
import sys
import textwrap
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

COLUMNS = [
    "age", "job", "marital", "education", "default", "balance",
    "housing", "loan", "contact", "day", "month", "duration",
    "campaign", "pdays", "previous", "poutcome", "y",
]
JOBS = [
    "admin.", "blue-collar", "technician", "services", "management",
    "retired", "self-employed", "entrepreneur", "housemaid", "student", "unemployed",
]
MARITAL = ["married", "single", "divorced"]
EDU = ["primary", "secondary", "tertiary", "unknown"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
CONTACT = ["unknown", "telephone", "cellular"]
POUT = ["unknown", "other", "failure", "success"]


def _row(rng: random.Random) -> list:
    age = rng.randint(18, 95)
    balance = rng.randint(-500, 50_000)
    duration = rng.randint(0, 2000)
    campaign = rng.randint(1, 50)
    pdays = rng.choice([-1] * 7 + list(range(1, 400)))
    previous = rng.randint(0, 20)
    y = "yes" if rng.random() < 0.115 else "no"
    return [
        age, rng.choice(JOBS), rng.choice(MARITAL), rng.choice(EDU),
        rng.choice(["no"] * 9 + ["yes"]), balance,
        rng.choice(["yes", "no"]), rng.choice(["yes", "no"]),
        rng.choice(CONTACT), rng.randint(1, 31), rng.choice(MONTHS),
        duration, campaign, pdays, previous, rng.choice(POUT), y,
    ]


def build_csv(n_rows: int = 600, seed: int = 42) -> bytes:
    rng = random.Random(seed)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(COLUMNS)
    for _ in range(n_rows):
        w.writerow(_row(rng))
    return buf.getvalue().encode("utf-8")


def seed(mock: bool = False) -> None:
    from fastapi.testclient import TestClient
    from backend.db import Base, get_engine
    from backend.main import create_app
    from backend.models import DatasetRecord, ExperimentRecord
    from sqlalchemy.orm import Session

    engine = get_engine()
    Base.metadata.create_all(engine)

    filename = "demo_bank_seed.csv"
    csv_bytes = build_csv()

    # Check if already seeded in real DB
    with Session(engine) as session:
        existing = session.query(DatasetRecord).filter_by(filename=filename).first()
        existing_exp = (
            session.query(ExperimentRecord).filter_by(dataset_id=existing.id).first()
            if existing
            else None
        )

    if existing and existing_exp:
        print(f"[seed_demo] Dataset '{filename}' (id={existing.id}) & experiment (id={existing_exp.id}) already exist.")
        _print_summary(existing.id, existing_exp.id)
        return

    if mock:
        print("[seed_demo] MOCK_MODE=1 – skipping real upload/experiment.")
        _print_summary("mock123", "exp123")
        return

    app = create_app()
    with TestClient(app) as client:
        if existing:
            dataset_id = existing.id
            print(f"[seed_demo] Dataset '{filename}' already exists (id={dataset_id}).")
        else:
            print(f"[seed_demo] Uploading demo dataset ({len(csv_bytes):,} bytes) …")
            up = client.post(
                "/api/datasets",
                files={"file": (filename, io.BytesIO(csv_bytes), "text/csv")},
                data={"name": "demo_bank_seed"},
            )
            up.raise_for_status()
            dataset_id = up.json()["id"]
            print(f"[seed_demo] Dataset uploaded: id={dataset_id}")

        print("[seed_demo] Starting tiny demo experiment (strategy=random, budget=2, seed=0) …")
        exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": dataset_id,
                "target": "y",
                "strategy": "random",
                "tau_u": 0.5,
                "tau_p": 0.9,
                "tau_r": 0.9,
                "tau_v": 0.5,
                "budget": 2,
                "seeds": [0],
                "device": "cpu",
                "max_rows": 600,
            },
        )
        exp.raise_for_status()
        exp_id = exp.json()["id"]
        print(f"[seed_demo] Experiment started: id={exp_id}. Waiting for completion …")

        while True:
            st = client.get(f"/api/experiments/{exp_id}")
            st.raise_for_status()
            status = st.json()["status"]
            if status in ("done", "error", "cancelled"):
                print(f"[seed_demo] Experiment finished with status='{status}'.")
                break
            time.sleep(1.0)

    _print_summary(dataset_id, exp_id)


def _print_summary(dataset_id: str, exp_id: str | None) -> None:
    print("\n[seed_demo] Seeding complete.")
    print(f"            Dataset id : {dataset_id}")
    if exp_id:
        print(f"            Experiment : {exp_id}")
    print(textwrap.dedent("""
        You can now start the backend and browse the full API:
            uvicorn api:app --reload
        And the frontend dev server:
            cd design && npm run dev
    """))


if __name__ == "__main__":
    seed(mock=os.environ.get("MOCK_MODE", "0") == "1")
