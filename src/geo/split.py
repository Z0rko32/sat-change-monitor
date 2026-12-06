"""GeoTIFF validation and spatial-leak-free splitting (stub for feat/geo-split)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import rasterio

from src.contracts import validate_manifest_df, validate_split_df


def inspect_geotiff(path: str | Path) -> dict[str, object]:
    """Return basic GeoTIFF metadata (CRS, GSD, shape, band count)."""
    with rasterio.open(path) as src:
        crs_str = src.crs.to_string() if src.crs else ""
        gsd_x, gsd_y = src.res
        return {
            "crs": crs_str,
            "gsd_x": float(gsd_x),
            "gsd_y": float(gsd_y),
            "width": int(src.width),
            "height": int(src.height),
            "count": int(src.count),
            "dtype": str(src.dtypes[0]),
        }


def make_stub_group_split(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Assign deterministic scene-grouped splits without mixing scenes across splits."""
    validate_manifest_df(manifest_df)
    scenes = sorted(manifest_df["scene_id"].unique().tolist())
    scene_to_split: dict[str, str] = {}
    for idx, scene in enumerate(scenes):
        mod = idx % 3
        scene_to_split[scene] = "train" if mod == 0 else ("val" if mod == 1 else "test")

    out = pd.DataFrame(
        {
            "tile_id": manifest_df["tile_id"].values,
            "group_id": manifest_df["scene_id"].values,
            "split": [scene_to_split[s] for s in manifest_df["scene_id"].values],
            "has_change": [True] * len(manifest_df),
        }
    )
    validate_split_df(out)
    return out


def check_no_spatial_leakage(split_df: pd.DataFrame) -> None:
    """Raise AssertionError if any group_id appears in more than one active split."""
    validate_split_df(split_df)
    active = split_df[split_df["split"] != "drop"]
    group_splits = active.groupby("group_id")["split"].nunique()
    leaked = group_splits[group_splits > 1].index.tolist()
    if leaked:
        raise AssertionError(f"Spatial leakage detected for groups: {leaked}")
