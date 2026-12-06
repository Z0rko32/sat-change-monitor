"""FastAPI application stub with /health, /cases, and /analyze endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import rasterio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.analytics.pipeline import analyze_change
from src.contracts import TrackMode, validate_manifest_df
from src.model.infer import dummy_predict

app = FastAPI(
    title="Satellite Change Monitor API",
    version="0.1.0",
    description="Monitoring building damage and landscape changes on bitemporal satellite imagery.",
)

# Configurable manifest path for demo cases (overridden in tests or via env/startup)
DEFAULT_MANIFEST_PATH = Path("tests/fixtures/generated/manifest.csv")


class AnalyzeRequest(BaseModel):
    case_id: str = Field(..., min_length=1)
    mode: TrackMode | None = None
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


def _load_cases_df() -> pd.DataFrame:
    manifest_path = Path(app.state.manifest_path) if hasattr(app.state, "manifest_path") else DEFAULT_MANIFEST_PATH
    if not manifest_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(manifest_path)
    validate_manifest_df(df)
    return df


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "sat-change-monitor"}


@app.get("/cases")
def list_cases() -> dict[str, Any]:
    df = _load_cases_df()
    if df.empty:
        return {"cases": []}
    cases = [
        {
            "case_id": row["tile_id"],
            "track": row["track"],
            "scene_id": row["scene_id"],
            "crs": row["crs"],
            "gsd_m": float(row["gsd_m"]),
            "cloud_pct": float(row["cloud_pct"]),
        }
        for _, row in df.iterrows()
    ]
    return {"cases": cases}


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    df = _load_cases_df()
    if df.empty:
        raise HTTPException(status_code=404, detail="No demo cases manifest loaded")

    matched = df[df["tile_id"] == req.case_id]
    if matched.empty:
        raise HTTPException(status_code=404, detail=f"Case '{req.case_id}' not found")

    row = matched.iloc[0]
    mode: TrackMode = req.mode or row["track"]
    before_path = Path(row["before_path"])
    after_path = Path(row["after_path"])

    with rasterio.open(before_path) as src_b, rasterio.open(after_path) as src_a:
        before_arr = src_b.read()
        after_arr = src_a.read()

    prob_mask = dummy_predict(before_arr, after_arr, mode=mode)
    geojson, report = analyze_change(
        before_tif=before_path,
        after_tif=after_path,
        prob_mask=prob_mask,
        case_id=req.case_id,
        mode=mode,
        threshold=req.threshold,
        cloud_pct=float(row["cloud_pct"]),
    )
    return {
        "report": report.model_dump(),
        "geojson": geojson,
    }
