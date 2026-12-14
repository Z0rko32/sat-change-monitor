"""Leakage-free split tests for feat/geo-split (issue #2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from src.contracts import MANIFEST_REQUIRED_COLUMNS, validate_split_csv
from src.data.tiling import tile_bitemporal_scene, write_geotiff
from src.geo.split import (
    apply_drop_buffer,
    check_no_grid_adjacency_leakage,
    check_no_spatial_leakage,
    make_block_group_split,
    run_split,
    validate_geotiff_pairs,
)
from tests.fixtures.generate_fixtures import generate_synthetic_fixtures


@pytest.fixture(scope="module")
def fixtures_manifest(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("leak_fixtures")
    return generate_synthetic_fixtures(out_dir=out_dir, tile_size=64, seed=42)


def _multi_scene_manifest(tmp_path: Path, n_scenes: int = 4, size: int = 512) -> Path:
    """4 scenes x 9 overlapping tiles -> real grid adjacency inside scenes."""
    rng = np.random.default_rng(7)
    rows: list[dict] = []
    for s in range(n_scenes):
        before = rng.integers(30, 100, size=(3, size, size), dtype=np.uint8)
        after = before.copy()
        mask = np.zeros((size, size), dtype=np.uint8)
        if s % 2 == 0:
            after[:, 100:200, 100:200] = 220
            mask[100:200, 100:200] = 1
        rows.extend(
            tile_bitemporal_scene(
                before=before,
                after=after,
                scene_id=f"scene{s}",
                track="buildings",
                out_dir=tmp_path / "tiles",
                crs="EPSG:32614",
                transform=from_origin(620_000.0 + s * 5_000.0, 3_340_000.0, 0.5, 0.5),
                gsd_m=0.5,
                tile_size=256,
                overlap=0.25,
                mask=mask,
                base_dir=tmp_path,
            )
        )
    df = pd.DataFrame(rows, columns=list(MANIFEST_REQUIRED_COLUMNS))
    path = tmp_path / "manifest.csv"
    df.to_csv(path, index=False)
    return path


def test_split_on_fixtures_end_to_end(fixtures_manifest: Path, tmp_path: Path) -> None:
    out, report_path = run_split(
        fixtures_manifest,
        out_path=tmp_path / "split.csv",
        report_path=tmp_path / "split_report.json",
    )
    rows = validate_split_csv(out)
    assert len(rows) == 6 and len({r.tile_id for r in rows}) == 6
    assert {r.split for r in rows} >= {"train", "val", "test"}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["n_tiles"] == 6
    assert report["audit"]["errors"] == 0
    assert report["checks"]["no_group_leakage"] == "passed"
    assert report["checks"]["no_grid_adjacency_leakage"] == "passed"
    assert "seed_used" in report["params"]
    assert report["splits"]["train"]["tiles"] >= 1
    assert report["n_active"] == sum(
        report["splits"][s]["tiles"] for s in ("train", "val", "test")
    )
    assert abs(sum(report["ratios_active"].values()) - 1.0) < 1e-3


def test_split_is_deterministic(fixtures_manifest: Path) -> None:
    df = pd.read_csv(fixtures_manifest)
    a, _ = make_block_group_split(df, seed=42)
    b, _ = make_block_group_split(df, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_multi_tile_scenes_no_leakage(tmp_path: Path) -> None:
    manifest = _multi_scene_manifest(tmp_path)
    df = pd.read_csv(manifest)
    # block_size=1: worst case, every tile is its own group -> buffer must do real work
    split_df, _ = make_block_group_split(df, block_size=1, seed=42, base_dir=tmp_path)
    check_no_spatial_leakage(split_df)
    check_no_grid_adjacency_leakage(split_df, df)
    assert set(split_df["tile_id"]) == set(df["tile_id"])
    assert split_df["tile_id"].is_unique
    assert {s for s in split_df["split"] if s != "drop"} == {"train", "val", "test"}


def test_drop_buffer_moves_boundary_train_tiles() -> None:
    man = pd.DataFrame(
        [{"tile_id": f"A{i}", "scene_id": "A", "gx": i, "gy": 0} for i in range(3)]
    )
    crafted = pd.DataFrame(
        {
            "tile_id": ["A0", "A1", "A2"],
            "group_id": ["g0", "g1", "g2"],
            "split": ["train", "val", "train"],
            "has_change": [True, True, True],
        }
    )
    with pytest.raises(AssertionError):
        check_no_grid_adjacency_leakage(crafted, man)
    fixed = apply_drop_buffer(crafted, man)
    assert fixed["split"].tolist() == ["drop", "val", "drop"]  # val/test untouched
    check_no_grid_adjacency_leakage(fixed, man)


def test_corrupted_group_split_raises() -> None:
    corrupted = pd.DataFrame(
        {
            "tile_id": ["t1", "t2", "t3"],
            "group_id": ["g1", "g1", "g2"],  # g1 leaks across train and test
            "split": ["train", "test", "val"],
            "has_change": [True, True, False],
        }
    )
    with pytest.raises(AssertionError, match="Spatial leakage"):
        check_no_spatial_leakage(corrupted)


def test_validator_and_strict_failure(tmp_path: Path, fixtures_manifest: Path) -> None:
    df = pd.read_csv(fixtures_manifest)
    row = df[df["track"] == "buildings"].iloc[0]
    with rasterio.open(row["before_path"]) as sb:
        arr, transform = sb.read(), sb.transform
    broken = tmp_path / "broken_after.tif"
    write_geotiff(broken, arr, crs="EPSG:32637", transform=transform)  # wrong CRS
    df.loc[df["tile_id"] == row["tile_id"], "after_path"] = str(broken)
    issues = validate_geotiff_pairs(df)
    errs = [
        i for i in issues if i["severity"] == "error" and i["tile_id"] == row["tile_id"]
    ]
    assert errs and any("CRS mismatch" in e["message"] for e in errs)
    bad_manifest = tmp_path / "bad_manifest.csv"
    df.to_csv(bad_manifest, index=False)
    with pytest.raises(ValueError, match="GeoTIFF validation failed"):
        run_split(
            bad_manifest, out_path=tmp_path / "s.csv", report_path=tmp_path / "r.json"
        )


def test_validator_band_count(tmp_path: Path, fixtures_manifest: Path) -> None:
    df = pd.read_csv(fixtures_manifest)
    row = df[df["track"] == "buildings"].iloc[0]
    with rasterio.open(row["before_path"]) as sb:
        arr, transform, crs = sb.read(), sb.transform, sb.crs
    bad = tmp_path / "six_band_after.tif"
    write_geotiff(bad, np.repeat(arr, 2, axis=0), crs=crs, transform=transform)
    df.loc[df["tile_id"] == row["tile_id"], "after_path"] = str(bad)
    issues = validate_geotiff_pairs(df)
    msgs = [
        i["message"]
        for i in issues
        if i["severity"] == "error" and i["tile_id"] == row["tile_id"]
    ]
    assert any("exactly 3 channels" in m for m in msgs)
