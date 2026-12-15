"""End-to-end smoke tests covering contracts, tiling, split, inference, analytics, and FastAPI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from fastapi.testclient import TestClient

from src.analytics.pipeline import analyze_change
from src.api.app import app
from src.contracts import load_model_config, validate_manifest_csv
from src.data.tiling import estimate_cloud_pct, tile_windows
from src.geo.split import (
    check_no_spatial_leakage,
    inspect_geotiff,
    make_stub_group_split,
)
from src.model.infer import dummy_predict
from tests.fixtures.generate_fixtures import generate_synthetic_fixtures


@pytest.fixture(scope="module")
def fixtures_manifest(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("sat_fixtures")
    return generate_synthetic_fixtures(out_dir=out_dir, tile_size=64, seed=42)


def test_contracts_and_model_config(fixtures_manifest: Path) -> None:
    rows = validate_manifest_csv(fixtures_manifest)
    assert len(rows) == 6
    assert {r.track for r in rows} == {"buildings", "landscape"}

    cfg = load_model_config(Path("models/config.json"))
    assert cfg.mode == "buildings"
    assert 0.0 <= cfg.threshold <= 1.0


def test_tiling_and_cloud_pct() -> None:
    windows = tile_windows(width=768, height=768, tile=256, overlap=0.25)
    assert len(windows) > 0
    covered = np.zeros((768, 768), dtype=bool)
    for x0, y0, tw, th in windows:
        covered[y0 : y0 + th, x0 : x0 + tw] = True
    assert covered.all()

    scl = np.array([[4, 4, 9, 10], [4, 4, 4, 8]], dtype=np.uint8)
    assert estimate_cloud_pct(scl) == pytest.approx(37.5)


def test_geotiff_and_leakage_free_split(fixtures_manifest: Path) -> None:
    df = pd.read_csv(fixtures_manifest)
    meta = inspect_geotiff(df.iloc[0]["before_path"])
    assert meta["crs"] == "EPSG:32614"
    assert meta["gsd_x"] == pytest.approx(0.5)

    split_df = make_stub_group_split(df)
    check_no_spatial_leakage(split_df)


def test_end_to_end_pipeline_buildings_and_landscape(fixtures_manifest: Path) -> None:
    df = pd.read_csv(fixtures_manifest)

    # 1) Buildings tile (16x16 px at 0.5m GSD = 64 m^2)
    b_row = df[df["track"] == "buildings"].iloc[0]
    with (
        rasterio.open(b_row["before_path"]) as sb,
        rasterio.open(b_row["after_path"]) as sa,
    ):
        prob = dummy_predict(sb.read(), sa.read(), mode="buildings")
    geojson_b, report_b = analyze_change(
        before_tif=b_row["before_path"],
        after_tif=b_row["after_path"],
        prob_mask=prob,
        case_id=b_row["tile_id"],
        mode="buildings",
        threshold=0.5,
    )
    assert geojson_b["type"] == "FeatureCollection"
    assert report_b.polygons_count >= 1
    assert report_b.changed_area_m2 == pytest.approx(64.0, rel=0.05)

    # 2) Landscape tile (12x12 px at 10m GSD = 14,400 m^2 = 1.44 ha)
    l_row = df[df["track"] == "landscape"].iloc[0]
    with (
        rasterio.open(l_row["before_path"]) as sb,
        rasterio.open(l_row["after_path"]) as sa,
    ):
        prob_l = dummy_predict(sb.read(), sa.read(), mode="landscape")
    geojson_l, report_l = analyze_change(
        before_tif=l_row["before_path"],
        after_tif=l_row["after_path"],
        prob_mask=prob_l,
        case_id=l_row["tile_id"],
        mode="landscape",
        threshold=0.4,
    )
    assert geojson_l["type"] == "FeatureCollection"
    assert report_l.polygons_count >= 1
    assert report_l.changed_area_ha == pytest.approx(1.44, rel=0.05)
    assert report_l.mean_dnbr is not None and report_l.mean_dnbr > 0.0
    assert report_l.mean_ndvi_diff is not None and report_l.mean_ndvi_diff < 0.0


def test_fastapi_endpoints(fixtures_manifest: Path) -> None:
    app.state.manifest_path = fixtures_manifest
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_cases = client.get("/cases")
    assert r_cases.status_code == 200
    cases = r_cases.json()["cases"]
    assert len(cases) == 6

    case_id = cases[0]["case_id"]
    r_analyze = client.post("/analyze", json={"case_id": case_id, "threshold": 0.5})
    assert r_analyze.status_code == 200
    payload = r_analyze.json()
    assert payload["report"]["case_id"] == case_id
    assert payload["report"]["polygons_count"] >= 1
    assert payload["geojson"]["type"] == "FeatureCollection"
