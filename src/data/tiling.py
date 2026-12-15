"""Tiling, GeoTIFF standardization, cloud filtering, and manifest.csv generation."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine, from_origin
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

from src.contracts import (
    MANIFEST_REQUIRED_COLUMNS,
    validate_manifest_csv,
    validate_manifest_df,
)


def window_starts(length: int, tile: int, overlap: float = 0.25) -> list[int]:
    """Compute tile start offsets guaranteeing 100% edge coverage."""
    if length <= tile:
        return [0]
    step = max(1, round(tile * (1.0 - overlap)))
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return sorted(set(starts))


def tile_windows(
    width: int, height: int, tile: int = 256, overlap: float = 0.25
) -> list[tuple[int, int, int, int]]:
    """Return list of (x0, y0, tile_w, tile_h) covering a raster."""
    tw = min(tile, width)
    th = min(tile, height)
    xs = window_starts(width, tw, overlap=overlap)
    ys = window_starts(height, th, overlap=overlap)
    return [(x0, y0, tw, th) for y0 in ys for x0 in xs]


def estimate_cloud_pct(scl_or_cloud_mask: np.ndarray | None) -> float:
    """Estimate cloud coverage percentage [0..100] from a binary or SCL mask."""
    if scl_or_cloud_mask is None or scl_or_cloud_mask.size == 0:
        return 0.0
    mask = np.asarray(scl_or_cloud_mask)
    # Sentinel-2 SCL cloud classes: 8 (medium), 9 (high), 10 (cirrus), 3 (cloud shadow)
    if mask.max() > 1:
        cloudy = np.isin(mask, [3, 8, 9, 10])
    else:
        cloudy = mask > 0
    return round(float(cloudy.mean() * 100.0), 3)


def load_tiling_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load tiling section from params.yaml if available, otherwise return defaults."""
    defaults: dict[str, Any] = {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "manifest_path": "data/processed/manifest.csv",
        "tile_size": 256,
        "overlap": 0.25,
        "max_cloud_pct": 20.0,
        "buildings_crs": "EPSG:32614",
        "buildings_gsd_m": 0.5,
        "landscape_gsd_m": 10.0,
        "max_levir_scenes": 60,
        "max_burn2scar_tiles": 200,
    }
    path = Path(params_path)
    if not path.exists():
        return defaults
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return defaults
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = data.get("tiling", {})
    if isinstance(cfg, dict):
        defaults.update(cfg)
    return defaults


def write_geotiff(
    path: Path,
    array: np.ndarray,
    crs: Any,
    transform: Affine,
    compress: str = "deflate",
) -> Path:
    """Write a 2D (H, W) or 3D (C, H, W) array to a compressed GeoTIFF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = array[np.newaxis, :, :] if array.ndim == 2 else array
    count, height, width = data.shape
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
        compress=compress,
    ) as dst:
        dst.write(data)
    return path


def _to_posix_path(path: Path, base_dir: Path | None = None) -> str:
    """Convert path to a portable relative POSIX path whenever possible."""
    resolved = path.resolve()
    ref = (base_dir or Path.cwd()).resolve()
    try:
        return resolved.relative_to(ref).as_posix()
    except ValueError:
        return path.as_posix()


def _decode_image_field(value: Any, mode: str = "RGB") -> np.ndarray:
    """Decode an image cell from a Hugging Face parquet row into CHW or HW numpy array."""
    from PIL import Image

    if isinstance(value, dict) and "bytes" in value:
        raw_bytes = value["bytes"]
    elif isinstance(value, (bytes, bytearray)):
        raw_bytes = bytes(value)
    elif isinstance(value, np.ndarray):
        return value
    else:
        raise TypeError(f"Unsupported image cell type: {type(value)}")

    with Image.open(io.BytesIO(raw_bytes)) as img:
        converted = img.convert(mode)
        arr = np.asarray(converted)

    if mode == "RGB":
        return np.transpose(arr, (2, 0, 1)).astype(np.uint8)
    return arr.astype(np.uint8)


def _select_s2_six_bands(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract [B02, B03, B04, B08, B11, B12] as uint16 CHW and optional SCL/cloud mask."""
    c = arr.shape[0]
    if c == 6:
        return arr.astype(np.uint16), None
    if c == 7:
        return arr[:6].astype(np.uint16), arr[6]
    if c == 12:
        # Sentinel-2 L2A 12-band order: B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12
        idx = [1, 2, 3, 7, 10, 11]
        return arr[idx].astype(np.uint16), None
    if c >= 13:
        # Sentinel-2 L1C 13-band order (e.g. burn2scar): B01..B08,B8A,B09,B10,B11,B12
        idx = [1, 2, 3, 7, 11, 12]
        return arr[idx].astype(np.uint16), None
    raise ValueError(
        f"Unsupported Sentinel-2 band count: {c} (expected 6, 7, 12, or >=13)"
    )


def tile_bitemporal_scene(
    before: np.ndarray,
    after: np.ndarray,
    scene_id: str,
    track: str,
    out_dir: Path,
    crs: Any,
    transform: Affine,
    gsd_m: float,
    tile_size: int = 256,
    overlap: float = 0.25,
    max_cloud_pct: float = 20.0,
    mask: np.ndarray | None = None,
    scl_before: np.ndarray | None = None,
    scl_after: np.ndarray | None = None,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Tile a single aligned bitemporal scene (CHW) into GeoTIFF tiles and manifest rows."""
    if before.shape != after.shape:
        raise ValueError(
            f"Scene {scene_id}: before {before.shape} != after {after.shape}"
        )
    if before.ndim != 3:
        raise ValueError(f"Scene {scene_id}: expected CHW 3D array, got {before.shape}")

    _, height, width = before.shape
    xs = window_starts(width, min(tile_size, width), overlap=overlap)
    ys = window_starts(height, min(tile_size, height), overlap=overlap)
    tw = min(tile_size, width)
    th = min(tile_size, height)

    rows: list[dict[str, Any]] = []
    crs_str = crs.to_string() if hasattr(crs, "to_string") else str(crs)
    scene_dir = out_dir / track / scene_id

    for gy, y0 in enumerate(ys):
        for gx, x0 in enumerate(xs):
            b_tile = before[:, y0 : y0 + th, x0 : x0 + tw]
            a_tile = after[:, y0 : y0 + th, x0 : x0 + tw]

            # Skip mostly nodata tiles for real satellite imagery
            if track == "landscape":
                nodata_ratio = float(
                    np.mean((b_tile.sum(axis=0) == 0) | (a_tile.sum(axis=0) == 0))
                )
                if nodata_ratio > 0.5:
                    continue

            c_before = (
                estimate_cloud_pct(scl_before[y0 : y0 + th, x0 : x0 + tw])
                if scl_before is not None
                else 0.0
            )
            c_after = (
                estimate_cloud_pct(scl_after[y0 : y0 + th, x0 : x0 + tw])
                if scl_after is not None
                else 0.0
            )
            cloud_pct = max(c_before, c_after)
            if cloud_pct > max_cloud_pct:
                continue

            tile_transform = window_transform(Window(x0, y0, tw, th), transform)
            tile_id = f"{track}_{scene_id}_x{gx}_y{gy}"

            before_path = scene_dir / f"{tile_id}_before.tif"
            after_path = scene_dir / f"{tile_id}_after.tif"
            write_geotiff(before_path, b_tile, crs=crs, transform=tile_transform)
            write_geotiff(after_path, a_tile, crs=crs, transform=tile_transform)

            if scl_after is not None:
                scl_tile = scl_after[y0 : y0 + th, x0 : x0 + tw].astype(np.uint8)
                scl_path = scene_dir / f"{tile_id}_after_scl.tif"
                write_geotiff(scl_path, scl_tile, crs=crs, transform=tile_transform)

            mask_path_str = ""
            if mask is not None:
                m_tile = (mask[y0 : y0 + th, x0 : x0 + tw] > 0).astype(np.uint8)
                mask_path = scene_dir / f"{tile_id}_mask.tif"
                write_geotiff(mask_path, m_tile, crs=crs, transform=tile_transform)
                mask_path_str = _to_posix_path(mask_path, base_dir=base_dir)

            rows.append(
                {
                    "tile_id": tile_id,
                    "track": track,
                    "scene_id": scene_id,
                    "before_path": _to_posix_path(before_path, base_dir=base_dir),
                    "after_path": _to_posix_path(after_path, base_dir=base_dir),
                    "mask_path": mask_path_str,
                    "gx": int(gx),
                    "gy": int(gy),
                    "crs": crs_str,
                    "gsd_m": float(gsd_m),
                    "cloud_pct": float(cloud_pct),
                }
            )
    return rows


def tile_levir_cdplus(
    raw_dir: Path,
    tiles_dir: Path,
    tile_size: int = 256,
    overlap: float = 0.25,
    crs: str = "EPSG:32614",
    gsd_m: float = 0.5,
    max_scenes: int | None = 60,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Convert LEVIR_CDPlus parquet shards into tiled RGB uint8 GeoTIFFs."""
    levir_dir = raw_dir / "levir_cdplus"
    parquet_files = sorted(levir_dir.glob("*.parquet"))
    if not parquet_files:
        print(f"[tile] No LEVIR_CDPlus parquet files found in {levir_dir}, skipping.")
        return []

    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    scene_counter = 0

    for pq_path in parquet_files:
        split_prefix = pq_path.stem.split("-")[0]
        pf = pq.ParquetFile(pq_path)
        col_names = pf.schema_arrow.names

        before_col = next(
            (c for c in ("image1", "before", "A", "img1") if c in col_names), None
        )
        after_col = next(
            (c for c in ("image2", "after", "B", "img2") if c in col_names), None
        )
        mask_col = next(
            (c for c in ("label", "mask", "L", "change_mask") if c in col_names), None
        )
        if not before_col or not after_col:
            raise ValueError(
                f"Cannot detect before/after image columns in {pq_path}: {col_names}"
            )

        read_cols = [before_col, after_col] + ([mask_col] if mask_col else [])
        for batch in pf.iter_batches(batch_size=8, columns=read_cols):
            table_dict = batch.to_pydict()
            batch_len = len(table_dict[before_col])
            for i in range(batch_len):
                if max_scenes is not None and scene_counter >= max_scenes:
                    print(
                        f"[tile] Reached max_levir_scenes={max_scenes}, stopping LEVIR tiling."
                    )
                    return rows

                before_arr = _decode_image_field(table_dict[before_col][i], mode="RGB")
                after_arr = _decode_image_field(table_dict[after_col][i], mode="RGB")
                mask_arr = (
                    _decode_image_field(table_dict[mask_col][i], mode="L")
                    if mask_col
                    else None
                )

                scene_id = f"levir_{split_prefix}_{scene_counter:04d}"
                # Deterministic non-overlapping UTM 14N coordinates per scene
                ox = 620_000.0 + (scene_counter % 20) * 1_000.0
                oy = 3_340_000.0 - (scene_counter // 20) * 1_000.0
                scene_transform = from_origin(ox, oy, gsd_m, gsd_m)

                scene_rows = tile_bitemporal_scene(
                    before=before_arr,
                    after=after_arr,
                    scene_id=scene_id,
                    track="buildings",
                    out_dir=tiles_dir,
                    crs=crs,
                    transform=scene_transform,
                    gsd_m=gsd_m,
                    tile_size=tile_size,
                    overlap=overlap,
                    max_cloud_pct=100.0,
                    mask=mask_arr,
                    base_dir=base_dir,
                )
                rows.extend(scene_rows)
                scene_counter += 1

    print(f"[tile] LEVIR_CDPlus: {scene_counter} scenes -> {len(rows)} tiles.")
    return rows


def tile_copernicus_pairs(
    raw_dir: Path,
    tiles_dir: Path,
    tile_size: int = 256,
    overlap: float = 0.25,
    max_cloud_pct: float = 20.0,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Tile real Sentinel-2 L2A before/after GeoTIFF pairs from data/raw/copernicus/."""
    cop_dir = raw_dir / "copernicus"
    if not cop_dir.exists():
        print(f"[tile] No Copernicus directory at {cop_dir}, skipping.")
        return []

    rows: list[dict[str, Any]] = []
    for pair_dir in sorted(p for p in cop_dir.iterdir() if p.is_dir()):
        before_tif = pair_dir / "before.tif"
        after_tif = pair_dir / "after.tif"
        if not (before_tif.exists() and after_tif.exists()):
            continue

        with rasterio.open(before_tif) as sb, rasterio.open(after_tif) as sa:
            before_raw = sb.read()
            after_raw = sa.read()
            crs = sb.crs
            transform = sb.transform
            gsd_m = float(abs(sb.res[0]))

        if crs is None:
            print(f"[tile] WARNING: {before_tif} has no CRS, skipping.")
            continue

        min_h = min(before_raw.shape[1], after_raw.shape[1])
        min_w = min(before_raw.shape[2], after_raw.shape[2])
        before_raw = before_raw[:, :min_h, :min_w]
        after_raw = after_raw[:, :min_h, :min_w]

        before_6, scl_b = _select_s2_six_bands(before_raw)
        after_6, scl_a = _select_s2_six_bands(after_raw)

        before_scl_path = pair_dir / "before_scl.tif"
        after_scl_path = pair_dir / "after_scl.tif"
        if scl_b is None and before_scl_path.exists():
            with rasterio.open(before_scl_path) as s:
                scl_b = s.read(1, window=Window(0, 0, min_w, min_h))
        if scl_a is None and after_scl_path.exists():
            with rasterio.open(after_scl_path) as s:
                scl_a = s.read(1, window=Window(0, 0, min_w, min_h))

        scene_rows = tile_bitemporal_scene(
            before=before_6,
            after=after_6,
            scene_id=f"cop_{pair_dir.name}",
            track="landscape",
            out_dir=tiles_dir,
            crs=crs,
            transform=transform,
            gsd_m=gsd_m,
            tile_size=tile_size,
            overlap=overlap,
            max_cloud_pct=max_cloud_pct,
            scl_before=scl_b,
            scl_after=scl_a,
            base_dir=base_dir,
        )
        rows.extend(scene_rows)

    print(f"[tile] Copernicus Sentinel-2 pairs -> {len(rows)} tiles.")
    return rows


def tile_burn2scar(
    raw_dir: Path,
    tiles_dir: Path,
    tile_size: int = 256,
    overlap: float = 0.25,
    max_cloud_pct: float = 20.0,
    max_tiles: int | None = 200,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Standardize burn2scar v5.0 extracted GeoTIFFs into 6-band uint16 landscape tiles."""
    b2s_dir = raw_dir / "burn2scar" / "extracted"
    if not b2s_dir.exists():
        print(f"[tile] No extracted burn2scar directory at {b2s_dir}, skipping.")
        return []

    index_candidates = sorted(b2s_dir.rglob("index.csv"))
    if not index_candidates:
        print(f"[tile] No burn2scar index.csv found inside {b2s_dir}, skipping.")
        return []

    index_path = index_candidates[0]
    dataset_root = index_path.parent
    index_df = pd.read_csv(index_path)

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx_row, rec in index_df.iterrows():
        if max_tiles is not None and len(rows) >= max_tiles:
            break

        img_path = dataset_root / str(rec["image_path"])
        mask_src_path = (
            dataset_root / str(rec["mask_path"])
            if pd.notna(rec.get("mask_path"))
            else None
        )
        if not img_path.exists():
            continue

        try:
            with rasterio.open(img_path) as src:
                raw_s2 = src.read()
                crs = src.crs
                transform = src.transform
                gsd_m = float(abs(src.res[0])) if src.res[0] else 10.0

            if crs is None:
                continue

            bands_6, _ = _select_s2_six_bands(raw_s2)

            cloud_pct = 0.0
            burn_mask: np.ndarray | None = None
            if mask_src_path is not None and mask_src_path.exists():
                with rasterio.open(mask_src_path) as sm:
                    raw_mask = sm.read(1)
                # burn2scar mask classes: 4=cloud, 5=cloud_shadow; 2=fresh, 3=old, 7=older burn
                cloud_binary = np.isin(raw_mask, [4, 5]).astype(np.uint8)
                cloud_pct = estimate_cloud_pct(cloud_binary)
                burn_mask = np.isin(raw_mask, [2, 3, 7]).astype(np.uint8)

            if cloud_pct > max_cloud_pct:
                continue

            fire_id = str(rec.get("fire_id", f"fire_{idx_row:04d}"))
            ts_clean = (
                str(rec.get("ts", str(idx_row))).replace(":", "-").replace("/", "_")
            )
            scene_id = f"b2s_{fire_id}"
            tile_id = f"landscape_{scene_id}_{ts_clean}"
            if tile_id in seen_ids:
                tile_id = f"{tile_id}_{idx_row}"
            seen_ids.add(tile_id)

            out_scene_dir = tiles_dir / "landscape" / scene_id
            img_out = out_scene_dir / f"{tile_id}_s2.tif"
            write_geotiff(img_out, bands_6, crs=crs, transform=transform)

            mask_out_str = ""
            if burn_mask is not None:
                mask_out = out_scene_dir / f"{tile_id}_mask.tif"
                write_geotiff(mask_out, burn_mask, crs=crs, transform=transform)
                mask_out_str = _to_posix_path(mask_out, base_dir=base_dir)

            img_rel = _to_posix_path(img_out, base_dir=base_dir)
            crs_str = crs.to_string() if hasattr(crs, "to_string") else str(crs)
            rows.append(
                {
                    "tile_id": tile_id,
                    "track": "landscape",
                    "scene_id": scene_id,
                    "before_path": img_rel,
                    "after_path": img_rel,
                    "mask_path": mask_out_str,
                    "gx": 0,
                    "gy": 0,
                    "crs": crs_str,
                    "gsd_m": gsd_m,
                    "cloud_pct": float(cloud_pct),
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[tile] WARNING: skipped burn2scar row {idx_row}: {exc}")

    print(
        f"[tile] burn2scar -> {len(rows)} tiles (filtered cloud_pct <= {max_cloud_pct}%)."
    )
    return rows


def build_manifest(
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
    manifest_path: str | Path | None = None,
    tile_size: int = 256,
    overlap: float = 0.25,
    max_cloud_pct: float = 20.0,
    buildings_crs: str = "EPSG:32614",
    buildings_gsd_m: float = 0.5,
    max_levir_scenes: int | None = 60,
    max_burn2scar_tiles: int | None = 200,
    sources: tuple[str, ...] = ("levir", "copernicus", "burn2scar"),
) -> Path:
    """Run tiling across available raw datasets and write a validated manifest.csv."""
    raw_root = Path(raw_dir)
    proc_root = Path(processed_dir)
    tiles_dir = proc_root / "tiles"
    out_manifest = (
        Path(manifest_path) if manifest_path else (proc_root / "manifest.csv")
    )
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    if "levir" in sources:
        rows.extend(
            tile_levir_cdplus(
                raw_dir=raw_root,
                tiles_dir=tiles_dir,
                tile_size=tile_size,
                overlap=overlap,
                crs=buildings_crs,
                gsd_m=buildings_gsd_m,
                max_scenes=max_levir_scenes,
            )
        )
    if "copernicus" in sources:
        rows.extend(
            tile_copernicus_pairs(
                raw_dir=raw_root,
                tiles_dir=tiles_dir,
                tile_size=tile_size,
                overlap=overlap,
                max_cloud_pct=max_cloud_pct,
            )
        )
    if "burn2scar" in sources:
        rows.extend(
            tile_burn2scar(
                raw_dir=raw_root,
                tiles_dir=tiles_dir,
                tile_size=tile_size,
                overlap=overlap,
                max_cloud_pct=max_cloud_pct,
                max_tiles=max_burn2scar_tiles,
            )
        )

    if not rows:
        raise RuntimeError(
            f"No tiles generated from {raw_root}. Run `python -m src.data.fetch` first."
        )

    df = pd.DataFrame(rows, columns=list(MANIFEST_REQUIRED_COLUMNS))
    validate_manifest_df(df)
    df.to_csv(out_manifest, index=False)
    validated = validate_manifest_csv(out_manifest)
    print(
        f"[tile] Wrote validated manifest with {len(validated)} tiles -> {out_manifest}"
    )
    return out_manifest


def main() -> None:
    cfg = load_tiling_params("params.yaml")
    parser = argparse.ArgumentParser(
        description="Tile raw satellite scenes and build manifest.csv"
    )
    parser.add_argument("--raw-dir", default=cfg["raw_dir"])
    parser.add_argument("--processed-dir", default=cfg["processed_dir"])
    parser.add_argument("--manifest", default=cfg["manifest_path"])
    parser.add_argument("--tile-size", type=int, default=int(cfg["tile_size"]))
    parser.add_argument("--overlap", type=float, default=float(cfg["overlap"]))
    parser.add_argument(
        "--max-cloud-pct", type=float, default=float(cfg["max_cloud_pct"])
    )
    parser.add_argument(
        "--max-levir-scenes", type=int, default=int(cfg["max_levir_scenes"])
    )
    parser.add_argument(
        "--max-burn2scar-tiles", type=int, default=int(cfg["max_burn2scar_tiles"])
    )
    args = parser.parse_args()

    build_manifest(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        manifest_path=args.manifest,
        tile_size=args.tile_size,
        overlap=args.overlap,
        max_cloud_pct=args.max_cloud_pct,
        buildings_crs=str(cfg["buildings_crs"]),
        buildings_gsd_m=float(cfg["buildings_gsd_m"]),
        max_levir_scenes=args.max_levir_scenes,
        max_burn2scar_tiles=args.max_burn2scar_tiles,
    )


if __name__ == "__main__":
    main()
