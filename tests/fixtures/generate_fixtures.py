"""Generate synthetic 64x64 GeoTIFF pairs with valid UTM CRS for smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin


def _write_geotiff(
    path: Path,
    array: np.ndarray,
    crs: str,
    origin_x: float,
    origin_y: float,
    gsd: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if array.ndim == 2:
        data = array[np.newaxis, :, :]
    else:
        data = array
    count, height, width = data.shape
    transform = from_origin(origin_x, origin_y, gsd, gsd)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data)


def generate_synthetic_fixtures(
    out_dir: str | Path = "tests/fixtures/generated",
    tile_size: int = 64,
    seed: int = 42,
) -> Path:
    """Create 6 synthetic GeoTIFF tile pairs (3 buildings + 3 landscape) and manifest.csv."""
    rng = np.random.default_rng(seed)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []

    # 3 buildings pairs: RGB uint8, EPSG:32614 (UTM 14N), 0.5 m GSD
    for idx in range(3):
        tile_id = f"bld_scene{idx}_0_0"
        scene_id = f"bld_scene{idx}"
        crs = "EPSG:32614"
        gsd = 0.5
        origin_x = 620_000.0 + idx * 500.0
        origin_y = 3_340_000.0

        before = rng.integers(40, 90, size=(3, tile_size, tile_size), dtype=np.uint8)
        after = before.copy()
        mask = np.zeros((tile_size, tile_size), dtype=np.uint8)

        # Inject a clear building change patch (16x16 pixels = 8m x 8m = 64 m^2)
        r0, c0 = 16 + idx * 4, 16 + idx * 4
        after[:, r0 : r0 + 16, c0 : c0 + 16] = 220
        mask[r0 : r0 + 16, c0 : c0 + 16] = 1

        before_path = root / f"{tile_id}_before.tif"
        after_path = root / f"{tile_id}_after.tif"
        mask_path = root / f"{tile_id}_mask.tif"
        _write_geotiff(before_path, before, crs, origin_x, origin_y, gsd)
        _write_geotiff(after_path, after, crs, origin_x, origin_y, gsd)
        _write_geotiff(mask_path, mask, crs, origin_x, origin_y, gsd)

        rows.append(
            {
                "tile_id": tile_id,
                "track": "buildings",
                "scene_id": scene_id,
                "before_path": str(before_path),
                "after_path": str(after_path),
                "mask_path": str(mask_path),
                "gx": idx,
                "gy": 0,
                "crs": crs,
                "gsd_m": gsd,
                "cloud_pct": 0.0,
            }
        )

    # 3 landscape pairs: 6-band Sentinel-2 [B02,B03,B04,B08,B11,B12] uint16, EPSG:32637, 10 m GSD
    for idx in range(3):
        tile_id = f"lnd_fire{idx}_0_0"
        scene_id = f"lnd_fire{idx}"
        crs = "EPSG:32637"
        gsd = 10.0
        origin_x = 550_000.0 + idx * 2_000.0
        origin_y = 5_230_000.0

        before = np.zeros((6, tile_size, tile_size), dtype=np.uint16)
        before[0] = 600   # B02 Blue
        before[1] = 800   # B03 Green
        before[2] = 600   # B04 Red
        before[3] = 3500  # B08 NIR (healthy vegetation)
        before[4] = 1600  # B11 SWIR1
        before[5] = 900   # B12 SWIR2
        before += rng.integers(0, 60, size=before.shape, dtype=np.uint16)

        after = before.copy()
        mask = np.zeros((tile_size, tile_size), dtype=np.uint8)

        # Inject a 12x12 pixel burn scar (120m x 120m = 14,400 m^2 = 1.44 ha)
        r0, c0 = 20 + idx * 3, 20 + idx * 3
        after[2, r0 : r0 + 12, c0 : c0 + 12] = 1800  # Red up
        after[3, r0 : r0 + 12, c0 : c0 + 12] = 900   # NIR drop
        after[5, r0 : r0 + 12, c0 : c0 + 12] = 2800  # SWIR2 up -> strong dNBR
        mask[r0 : r0 + 12, c0 : c0 + 12] = 1

        before_path = root / f"{tile_id}_before.tif"
        after_path = root / f"{tile_id}_after.tif"
        mask_path = root / f"{tile_id}_mask.tif"
        _write_geotiff(before_path, before, crs, origin_x, origin_y, gsd)
        _write_geotiff(after_path, after, crs, origin_x, origin_y, gsd)
        _write_geotiff(mask_path, mask, crs, origin_x, origin_y, gsd)

        rows.append(
            {
                "tile_id": tile_id,
                "track": "landscape",
                "scene_id": scene_id,
                "before_path": str(before_path),
                "after_path": str(after_path),
                "mask_path": str(mask_path),
                "gx": idx,
                "gy": 0,
                "crs": crs,
                "gsd_m": gsd,
                "cloud_pct": 2.5 * idx,
            }
        )

    manifest_path = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return manifest_path


if __name__ == "__main__":
    out = generate_synthetic_fixtures()
    print(f"Generated synthetic fixtures manifest at: {out}")
