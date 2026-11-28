from __future__ import annotations

import io
import json
import threading
import uuid

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from privsynth.adaptive import adaptive_search

from ..config import get_paths, is_mock_mode
from ..mock_data import load_example

router = APIRouter(tags=["legacy"])


@router.post("/api/run")
async def legacy_run(
    file: UploadFile = File(...),
    target: str = Form(...),
    min_utility: float = Form(0.9),
    max_risk: float = Form(0.55),
):
    results_dir = get_paths().legacy_results_dir
    rid = uuid.uuid4().hex[:8]
    if is_mock_mode():
        mock_res = load_example("legacy_result.json")
        (results_dir / f"{rid}.json").write_text(json.dumps(mock_res, default=str), encoding="utf-8")
        return {"id": rid}

    df = pd.read_csv(io.BytesIO(await file.read()), sep=None, engine="python").dropna().head(10000)
    (results_dir / f"{rid}.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")

    def job() -> None:
        try:
            res = adaptive_search(df, target, tau_u=min_utility, tau_p=max_risk)
            res["status"] = "done"
        except Exception as exc:
            res = {"status": "error", "error": str(exc)}
        (results_dir / f"{rid}.json").write_text(json.dumps(res, default=str), encoding="utf-8")

    threading.Thread(target=job, daemon=True).start()
    return {"id": rid}


@router.get("/api/results/{rid}")
def legacy_results(rid: str):
    path = get_paths().legacy_results_dir / f"{rid}.json"
    if not path.exists():
        if is_mock_mode():
            return load_example("legacy_result.json")
        raise HTTPException(status_code=404, detail=f"Legacy result '{rid}' not found.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/")
def index():
    return FileResponse(get_paths().static_dir / "index.html")
