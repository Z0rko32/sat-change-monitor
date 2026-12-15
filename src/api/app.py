"""FastAPI service for satellite change monitoring (/health, /cases, /analyze, and Leaflet UI)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import rasterio
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field

from src.analytics.pipeline import analyze_change
from src.api.inference import (
    detect_model_backend,
    load_runtime_model_config,
    predict_scene,
    raster_bounds_wgs84,
    render_geotiff_png,
)
from src.contracts import ModelConfig, TrackMode, validate_manifest_df

app = FastAPI(
    title="Satellite Change Monitor API",
    version="0.2.0",
    description="Monitoring building damage and landscape changes on bitemporal satellite imagery.",
)

DEMO_MANIFEST_PATH = Path("demo_cases/manifest.csv")
TEST_MANIFEST_PATH = Path("tests/fixtures/generated/manifest.csv")
DEFAULT_LANDSCAPE_THRESHOLD = 0.25
FRONTEND_DIST_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class AnalyzeRequest(BaseModel):
    case_id: str = Field(..., min_length=1)
    mode: TrackMode | None = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


def _resolve_manifest_path() -> Path:
    if hasattr(app.state, "manifest_path") and app.state.manifest_path:
        return Path(app.state.manifest_path)
    env_path = os.getenv("SAT_MANIFEST_PATH", "").strip()
    if env_path:
        return Path(env_path)
    if DEMO_MANIFEST_PATH.exists():
        return DEMO_MANIFEST_PATH
    if not TEST_MANIFEST_PATH.exists():
        from tests.fixtures.generate_fixtures import generate_synthetic_fixtures

        generate_synthetic_fixtures(
            out_dir=TEST_MANIFEST_PATH.parent, tile_size=64, seed=42
        )
    return TEST_MANIFEST_PATH


def _load_cases_df() -> pd.DataFrame:
    manifest_path = _resolve_manifest_path()
    if not manifest_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(manifest_path)
    validate_manifest_df(df)
    return df


def _find_case_row(case_id: str) -> pd.Series:
    df = _load_cases_df()
    if df.empty:
        raise HTTPException(status_code=404, detail="No demo cases manifest loaded")
    matched = df[df["tile_id"] == case_id]
    if matched.empty:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found")
    return matched.iloc[0]


def _default_threshold_for_mode(mode: TrackMode, config: ModelConfig | None) -> float:
    if mode == "landscape":
        return DEFAULT_LANDSCAPE_THRESHOLD
    return config.threshold if config is not None else 0.5


def _load_optional_scl_mask(
    raster_path: Path,
    expected_shape: tuple[int, int],
    fallback_name: str = "after_scl.tif",
) -> np.ndarray | None:
    """Load Sentinel-2 SCL mask located next to raster_path if present and shape matches."""
    candidates = (
        raster_path.with_name(f"{raster_path.stem}_scl{raster_path.suffix}"),
        raster_path.parent / fallback_name,
    )
    for candidate in candidates:
        if candidate.is_file():
            with rasterio.open(candidate) as src:
                scl = src.read(1)
            if scl.shape == expected_shape:
                return scl
    return None


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    react_index = FRONTEND_DIST_DIR / "index.html"
    if react_index.is_file():
        return HTMLResponse(content=react_index.read_text(encoding="utf-8"))
    if not STATIC_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Web UI template not found")
    return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/assets/{asset_path:path}")
def frontend_asset(asset_path: str) -> FileResponse:
    assets_root = (FRONTEND_DIST_DIR / "assets").resolve()
    target = (assets_root / asset_path).resolve()
    if not target.is_relative_to(assets_root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Frontend asset not found")
    return FileResponse(target)


@app.get("/health")
def health() -> dict[str, Any]:
    config = load_runtime_model_config()
    buildings_thr = _default_threshold_for_mode("buildings", config)
    landscape_thr = _default_threshold_for_mode("landscape", config)
    return {
        "status": "ok",
        "service": "sat-change-monitor",
        "model_backend": detect_model_backend(config),
        "default_threshold": buildings_thr,
        "default_thresholds": {
            "buildings": buildings_thr,
            "landscape": landscape_thr,
        },
    }


@app.get("/cases")
def list_cases() -> dict[str, Any]:
    df = _load_cases_df()
    if df.empty:
        return {"cases": []}
    cases: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        before_path = Path(row["before_path"])
        bounds = raster_bounds_wgs84(before_path) if before_path.exists() else None
        cases.append(
            {
                "case_id": row["tile_id"],
                "track": row["track"],
                "scene_id": row["scene_id"],
                "crs": row["crs"],
                "gsd_m": float(row["gsd_m"]),
                "cloud_pct": float(row["cloud_pct"]),
                "bounds_wgs84": bounds,
            }
        )
    return {"cases": cases}


@app.get("/cases/{case_id}/image/{stage}")
def get_case_image(case_id: str, stage: Literal["before", "after"]) -> Response:
    row = _find_case_row(case_id)
    tif_path = Path(row[f"{stage}_path"])
    if not tif_path.exists():
        raise HTTPException(
            status_code=404, detail=f"Raster for '{case_id}' ({stage}) not found"
        )
    mode: TrackMode = row["track"]
    png_bytes = render_geotiff_png(tif_path, mode=mode)
    return Response(content=png_bytes, media_type="image/png")


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    row = _find_case_row(req.case_id)
    mode: TrackMode = req.mode or row["track"]
    before_path = Path(row["before_path"])
    after_path = Path(row["after_path"])

    if not before_path.exists() or not after_path.exists():
        raise HTTPException(
            status_code=404, detail=f"Raster files missing for '{req.case_id}'"
        )

    with rasterio.open(before_path) as src_b, rasterio.open(after_path) as src_a:
        before_arr = src_b.read()
        after_arr = src_a.read()

    config = load_runtime_model_config()
    threshold = (
        req.threshold
        if req.threshold is not None
        else _default_threshold_for_mode(mode, config)
    )
    expected_hw = (after_arr.shape[1], after_arr.shape[2])
    before_scl_mask = (
        _load_optional_scl_mask(
            before_path, expected_hw, fallback_name="before_scl.tif"
        )
        if mode == "landscape"
        else None
    )
    scl_mask = (
        _load_optional_scl_mask(after_path, expected_hw, fallback_name="after_scl.tif")
        if mode == "landscape"
        else None
    )
    prob_mask = predict_scene(before_arr, after_arr, mode=mode, config=config)
    geojson, report = analyze_change(
        before_tif=before_path,
        after_tif=after_path,
        prob_mask=prob_mask,
        case_id=req.case_id,
        mode=mode,
        threshold=threshold,
        cloud_pct=float(row["cloud_pct"]),
        scl_mask=scl_mask,
        before_scl_mask=before_scl_mask,
    )
    return {
        "report": report.model_dump(),
        "geojson": geojson,
        "bounds_wgs84": raster_bounds_wgs84(before_path),
    }
