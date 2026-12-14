"""Unit tests for data tiling, cloud filtering, and manifest.csv generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from src.contracts import MANIFEST_REQUIRED_COLUMNS, validate_manifest_csv
from src.data.tiling import (
    _select_s2_six_bands,
    build_manifest,
    estimate_cloud_pct,
    tile_bitemporal_scene,
    tile_windows,
    window_starts,
    write_geotiff,
)


@pytest.mark.parametrize(
    ("width", "height", "tile", "overlap"),
    [
        (512, 512, 256, 0.25),
        (700, 400, 256, 0.25),
        (1024, 1024, 256, 0.25),
        (128, 96, 256, 0.25),
        (300, 300, 256, 0.0),
    ],
)
def test_tile_windows_full_edge_coverage(
    width: int, height: int, tile: int, overlap: float
) -> None:
    windows = tile_windows(width=width, height=height, tile=tile, overlap=overlap)
    assert len(windows) >= 1

    covered = np.zeros((height, width), dtype=bool)
    for x0, y0, tw, th in windows:
        assert 0 <= x0 and x0 + tw <= width
        assert 0 <= y0 and y0 + th <= height
        covered[y0 : y0 + th, x0 : x0 + tw] = True
    assert covered.all()


def test_window_starts_includes_last_edge() -> None:
    starts = window_starts(length=1000, tile=256, overlap=0.25)
    assert starts[0] == 0
    assert starts[-1] == 1000 - 256
    assert starts == sorted(set(starts))


def test_estimate_cloud_pct_binary_and_scl() -> None:
    assert estimate_cloud_pct(None) == 0.0
    assert estimate_cloud_pct(np.array([], dtype=np.uint8)) == 0.0

    binary = np.array([[0, 1], [0, 0]], dtype=np.uint8)
    assert estimate_cloud_pct(binary) == pytest.approx(25.0)

    # SCL classes: 4=vegetation, 5=bare, 3=shadow, 8=med cloud, 9=high cloud, 10=cirrus
    scl = np.array([[4, 5, 3, 8], [4, 6, 9, 10]], dtype=np.uint8)
    assert estimate_cloud_pct(scl) == pytest.approx(50.0)


def test_select_s2_six_bands() -> None:
    arr6 = np.ones((6, 16, 16), dtype=np.uint16)
    bands, scl = _select_s2_six_bands(arr6)
    assert bands.shape == (6, 16, 16)
    assert scl is None

    arr7 = np.zeros((7, 16, 16), dtype=np.uint16)
    arr7[6] = 9
    bands7, scl7 = _select_s2_six_bands(arr7)
    assert bands7.shape == (6, 16, 16)
    assert scl7 is not None and estimate_cloud_pct(scl7) == pytest.approx(100.0)

    arr13 = np.arange(13 * 4 * 4, dtype=np.uint16).reshape(13, 4, 4)
    bands13, scl13 = _select_s2_six_bands(arr13)
    assert bands13.shape == (6, 4, 4)
    assert scl13 is None


def test_tile_buildings_scene_and_manifest_validation(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    before = rng.integers(30, 100, size=(3, 512, 512), dtype=np.uint8)
    after = before.copy()
    after[:, 100:200, 100:200] = 220
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[100:200, 100:200] = 255

    transform = from_origin(620_000.0, 3_340_000.0, 0.5, 0.5)
    rows = tile_bitemporal_scene(
        before=before,
        after=after,
        scene_id="levir_test_0001",
        track="buildings",
        out_dir=tmp_path / "tiles",
        crs="EPSG:32614",
        transform=transform,
        gsd_m=0.5,
        tile_size=256,
        overlap=0.25,
        mask=mask,
        base_dir=tmp_path,
    )
    assert (
        len(rows) == 9
    )  # 3x3 tiles for 512x512 with tile=256, overlap=0.25 (step=192)

    manifest_path = tmp_path / "manifest.csv"
    df = pd.DataFrame(rows, columns=list(MANIFEST_REQUIRED_COLUMNS))
    df.to_csv(manifest_path, index=False)

    validated = validate_manifest_csv(manifest_path)
    assert len(validated) == 9
    assert all(r.track == "buildings" for r in validated)
    assert all(r.crs == "EPSG:32614" for r in validated)
    assert all(r.gsd_m == pytest.approx(0.5) for r in validated)
    assert all("\\" not in r.before_path for r in validated)

    sample_tif = tmp_path / validated[0].before_path
    with rasterio.open(sample_tif) as src:
        assert src.count == 3
        assert src.width == 256 and src.height == 256
        assert src.dtypes[0] == "uint8"
        assert src.crs.to_string() == "EPSG:32614"


def test_cloud_filtering_drops_cloudy_landscape_tiles(tmp_path: Path) -> None:
    before = np.full((6, 256, 512), 1500, dtype=np.uint16)
    after = np.full((6, 256, 512), 1600, dtype=np.uint16)

    # Left half clean (SCL=4 vegetation), right half cloudy (SCL=9 high cloud)
    scl_before = np.full((256, 512), 4, dtype=np.uint8)
    scl_after = np.full((256, 512), 4, dtype=np.uint8)
    scl_after[:, 256:] = 9

    transform = from_origin(550_000.0, 5_230_000.0, 10.0, 10.0)
    rows = tile_bitemporal_scene(
        before=before,
        after=after,
        scene_id="cop_cloud_test",
        track="landscape",
        out_dir=tmp_path / "tiles",
        crs="EPSG:32637",
        transform=transform,
        gsd_m=10.0,
        tile_size=256,
        overlap=0.0,
        max_cloud_pct=20.0,
        scl_before=scl_before,
        scl_after=scl_after,
        base_dir=tmp_path,
    )
    assert len(rows) == 1
    assert rows[0]["gx"] == 0
    assert rows[0]["cloud_pct"] == pytest.approx(0.0)


def test_build_manifest_from_copernicus_pair(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    pair_dir = raw_dir / "copernicus" / "demo_fire"
    proc_dir = tmp_path / "processed"

    transform = from_origin(500_000.0, 4_000_000.0, 10.0, 10.0)
    before = np.full((6, 300, 300), 2000, dtype=np.uint16)
    after = np.full((6, 300, 300), 1800, dtype=np.uint16)
    scl = np.full((300, 300), 4, dtype=np.uint8)

    write_geotiff(
        pair_dir / "before.tif", before, crs="EPSG:32635", transform=transform
    )
    write_geotiff(pair_dir / "after.tif", after, crs="EPSG:32635", transform=transform)
    write_geotiff(
        pair_dir / "before_scl.tif", scl, crs="EPSG:32635", transform=transform
    )
    write_geotiff(
        pair_dir / "after_scl.tif", scl, crs="EPSG:32635", transform=transform
    )

    manifest_path = build_manifest(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        tile_size=256,
        overlap=0.25,
        max_cloud_pct=20.0,
        sources=("copernicus",),
    )
    validated = validate_manifest_csv(manifest_path)
    assert len(validated) == 4  # 2x2 windows for 300x300
    assert all(r.track == "landscape" for r in validated)
    assert all(r.crs == "EPSG:32635" for r in validated)
