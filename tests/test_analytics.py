"""Unit and integration tests for src/analytics (indices, filtering, GeoJSON, UTM area)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio

from src.analytics.indices import (
    compute_dnbr,
    compute_dndvi,
    compute_nbr,
    compute_ndbi,
    compute_ndvi,
    estimate_burn_degradation_prob,
)
from src.analytics.pipeline import analyze_change
from tests.fixtures.generate_fixtures import generate_synthetic_fixtures


def test_spectral_indices_reference_and_zero_division() -> None:
    red = np.array([[100.0, 0.0]], dtype=np.float32)
    nir = np.array([[500.0, 0.0]], dtype=np.float32)
    swir1 = np.array([[200.0, 0.0]], dtype=np.float32)
    swir2 = np.array([[100.0, 0.0]], dtype=np.float32)

    ndvi = compute_ndvi(red, nir)
    nbr = compute_nbr(nir, swir2)
    ndbi = compute_ndbi(swir1, nir)

    assert ndvi[0, 0] == pytest.approx(400.0 / 600.0, rel=1e-5)
    assert nbr[0, 0] == pytest.approx(400.0 / 600.0, rel=1e-5)
    assert ndbi[0, 0] == pytest.approx(-300.0 / 700.0, rel=1e-5)

    assert np.isfinite(ndvi[0, 1]) and ndvi[0, 1] == 0.0
    assert np.isfinite(nbr[0, 1]) and nbr[0, 1] == 0.0
    assert np.isfinite(ndbi[0, 1]) and ndbi[0, 1] == 0.0

    dnbr = compute_dnbr(nbr, nbr * 0.5)
    dndvi = compute_dndvi(ndvi, ndvi * 0.5)
    assert dnbr[0, 0] == pytest.approx(0.5 * nbr[0, 0], rel=1e-5)
    assert dndvi[0, 0] == pytest.approx(-0.5 * ndvi[0, 0], rel=1e-5)


def test_burn_degradation_probability_range() -> None:
    before = np.zeros((6, 8, 8), dtype=np.uint16)
    before[2] = 500
    before[3] = 3500
    before[4] = 1500
    before[5] = 800

    after = before.copy()
    after[2, 2:6, 2:6] = 1800
    after[3, 2:6, 2:6] = 800
    after[5, 2:6, 2:6] = 2800

    prob = estimate_burn_degradation_prob(before, after)
    assert prob.shape == (8, 8)
    assert float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0
    assert float(prob[3, 3]) > float(prob[0, 0])


def test_min_area_filter_drops_small_polygons(tmp_path: Path) -> None:
    manifest_path = generate_synthetic_fixtures(out_dir=tmp_path, tile_size=64, seed=42)
    df = pd.read_csv(manifest_path)
    row = df[df["track"] == "buildings"].iloc[0]

    with rasterio.open(row["before_path"]) as src:
        h, w = src.height, src.width

    prob = np.zeros((h, w), dtype=np.float32)
    prob[10:12, 10:12] = 0.9

    _, report_filtered = analyze_change(
        before_tif=row["before_path"],
        after_tif=row["after_path"],
        prob_mask=prob,
        case_id=row["tile_id"],
        mode="buildings",
        threshold=0.5,
        min_area_m2=25.0,
    )
    assert report_filtered.polygons_count == 0
    assert report_filtered.changed_area_m2 == 0.0


def test_utm_area_accuracy_under_5_percent(tmp_path: Path) -> None:
    manifest_path = generate_synthetic_fixtures(out_dir=tmp_path, tile_size=64, seed=42)
    df = pd.read_csv(manifest_path)

    b_row = df[df["track"] == "buildings"].iloc[0]
    with rasterio.open(b_row["before_path"]) as src:
        b_prob = np.zeros((src.height, src.width), dtype=np.float32)
        b_prob[16:32, 16:32] = 0.9

    geojson_b, report_b = analyze_change(
        before_tif=b_row["before_path"],
        after_tif=b_row["after_path"],
        prob_mask=b_prob,
        case_id=b_row["tile_id"],
        mode="buildings",
        threshold=0.5,
        min_area_m2=1.0,
        report_path=tmp_path / "report_b.json",
    )
    assert (tmp_path / "report_b.json").exists()
    assert geojson_b["type"] == "FeatureCollection"
    rel_err_b = abs(report_b.changed_area_m2 - 64.0) / 64.0
    assert rel_err_b < 0.05

    l_row = df[df["track"] == "landscape"].iloc[0]
    with rasterio.open(l_row["before_path"]) as src:
        l_prob = np.zeros((src.height, src.width), dtype=np.float32)
        l_prob[20:32, 20:32] = 0.9

    _, report_l = analyze_change(
        before_tif=l_row["before_path"],
        after_tif=l_row["after_path"],
        prob_mask=l_prob,
        case_id=l_row["tile_id"],
        mode="landscape",
        threshold=0.4,
        min_area_m2=1.0,
    )
    rel_err_l = abs(report_l.changed_area_ha - 1.44) / 1.44
    assert rel_err_l < 0.05


def test_default_min_area_drops_small_noise_by_mode(tmp_path: Path) -> None:
    manifest_path = generate_synthetic_fixtures(out_dir=tmp_path, tile_size=64, seed=42)
    df = pd.read_csv(manifest_path)

    # Buildings: 4x4 px @ 0.5m = 4 m^2 < default 25 m^2 -> filtered out
    b_row = df[df["track"] == "buildings"].iloc[0]
    with rasterio.open(b_row["before_path"]) as src:
        b_prob = np.zeros((src.height, src.width), dtype=np.float32)
        b_prob[10:14, 10:14] = 0.9

    _, report_b = analyze_change(
        before_tif=b_row["before_path"],
        after_tif=b_row["after_path"],
        prob_mask=b_prob,
        case_id=b_row["tile_id"],
        mode="buildings",
        threshold=0.5,
    )
    assert report_b.polygons_count == 0
    assert report_b.changed_area_m2 == 0.0

    # Landscape: 2x2 px @ 10m = 400 m^2 < default 500 m^2 -> filtered out
    l_row = df[df["track"] == "landscape"].iloc[0]
    with rasterio.open(l_row["before_path"]) as src:
        l_prob = np.zeros((src.height, src.width), dtype=np.float32)
        l_prob[20:22, 20:22] = 0.9

    _, report_l = analyze_change(
        before_tif=l_row["before_path"],
        after_tif=l_row["after_path"],
        prob_mask=l_prob,
        case_id=l_row["tile_id"],
        mode="landscape",
        threshold=0.4,
    )
    assert report_l.polygons_count == 0
    assert report_l.changed_area_m2 == 0.0


def test_seasonality_filter_zeroes_pure_false_positive_mask(tmp_path: Path) -> None:
    manifest_path = generate_synthetic_fixtures(out_dir=tmp_path, tile_size=64, seed=42)
    df = pd.read_csv(manifest_path)
    l_row = df[df["track"] == "landscape"].iloc[0]

    # Use before_path for both before & after so dNBR == 0 and dNDVI == 0 everywhere
    with rasterio.open(l_row["before_path"]) as src:
        prob = np.zeros((src.height, src.width), dtype=np.float32)
        prob[10:30, 10:30] = 0.95

    _, report = analyze_change(
        before_tif=l_row["before_path"],
        after_tif=l_row["before_path"],
        prob_mask=prob,
        case_id=l_row["tile_id"],
        mode="landscape",
        threshold=0.25,
    )
    assert report.polygons_count == 0
    assert report.changed_area_m2 == 0.0


def test_analyze_change_computes_cloud_pct_from_before_and_after_scl(
    tmp_path: Path,
) -> None:
    manifest_path = generate_synthetic_fixtures(out_dir=tmp_path, tile_size=64, seed=42)
    df = pd.read_csv(manifest_path)
    l_row = df[df["track"] == "landscape"].iloc[0]

    with rasterio.open(l_row["before_path"]) as src:
        h, w = src.height, src.width

    prob = np.zeros((h, w), dtype=np.float32)
    prob[10:36, 10:36] = 0.95

    _, report_no_scl = analyze_change(
        before_tif=l_row["before_path"],
        after_tif=l_row["after_path"],
        prob_mask=prob,
        case_id=l_row["tile_id"],
        mode="landscape",
        threshold=0.25,
        cloud_pct=0.0,
    )

    before_scl = np.full((h, w), 4, dtype=np.uint8)
    after_scl = np.full((h, w), 4, dtype=np.uint8)
    before_scl[10:20, 10:20] = 3  # 100 px cloud shadow on before
    after_scl[20:30, 20:30] = 9  # 100 px high-prob cloud on after
    # Total invalid union = 200 / 4096 = 4.883%

    _, report = analyze_change(
        before_tif=l_row["before_path"],
        after_tif=l_row["after_path"],
        prob_mask=prob,
        case_id=l_row["tile_id"],
        mode="landscape",
        threshold=0.25,
        cloud_pct=0.0,
        scl_mask=after_scl,
        before_scl_mask=before_scl,
    )
    assert report_no_scl.cloud_pct == 0.0
    assert report.cloud_pct == 4.883
    assert report.changed_area_m2 < report_no_scl.changed_area_m2
