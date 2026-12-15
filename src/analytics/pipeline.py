"""Spectral indices, noise filtering, GeoJSON vectorization, and UTM area reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.features import shapes
from shapely.geometry import box, mapping, shape
from shapely.ops import transform as shapely_transform

from src.analytics.indices import (
    compute_dnbr,
    compute_dndvi,
    compute_nbr,
    compute_ndbi,
    compute_ndvi,
)
from src.contracts import ChangeReport, TrackMode, save_report_json

_SCL_CLOUD_SHADOW_CODES = {3, 8, 9, 10}
DEFAULT_MIN_AREA_M2: dict[TrackMode, float] = {
    "buildings": 25.0,
    "landscape": 500.0,
}


def _utm_crs_for_lonlat(lon: float, lat: float) -> CRS:
    zone = int((lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return CRS.from_epsg(epsg)


def _morph_clean(binary: np.ndarray) -> np.ndarray:
    """Apply morphological opening and closing to suppress isolated noise and small gaps."""
    mask = (binary > 0).astype(np.uint8)
    if not np.any(mask):
        return mask

    try:
        from scipy.ndimage import binary_closing, binary_opening

        structure = np.ones((3, 3), dtype=bool)
        cleaned = binary_opening(mask.astype(bool), structure=structure)
        cleaned = binary_closing(cleaned, structure=structure)
        if not np.any(cleaned) and np.count_nonzero(mask) >= 4:
            return mask
        return cleaned.astype(np.uint8)
    except ImportError:
        h, w = mask.shape
        if h < 3 or w < 3:
            return mask
        padded = np.pad(mask, 1, mode="constant", constant_values=0)
        neighbors = (
            padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
        )
        return np.where((mask == 1) & (neighbors >= 1), 1, 0).astype(np.uint8)


def _scl_invalid_mask(
    scl_mask: np.ndarray | None,
    before_scl_mask: np.ndarray | None,
    expected_shape: tuple[int, int],
) -> np.ndarray | None:
    """Combine cloud/shadow pixels (SCL codes {3, 8, 9, 10}) from before and after masks."""
    invalid: np.ndarray | None = None
    codes = list(_SCL_CLOUD_SHADOW_CODES)
    for mask in (before_scl_mask, scl_mask):
        if mask is not None and mask.shape == expected_shape:
            part = np.isin(mask, codes)
            invalid = part if invalid is None else (invalid | part)
    return invalid


def _filter_mask_and_seasonality(
    prob_mask: np.ndarray,
    threshold: float,
    before: np.ndarray,
    after: np.ndarray,
    mode: TrackMode,
    cloud_mask: np.ndarray | None = None,
    scl_mask: np.ndarray | None = None,
    before_scl_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Binarize probability map, mask clouds/shadows, and filter seasonal false positives."""
    clean_prob = np.nan_to_num(
        prob_mask.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0
    )
    binary = (clean_prob >= threshold).astype(np.uint8)

    if cloud_mask is not None and cloud_mask.shape == binary.shape:
        binary = np.where(cloud_mask.astype(bool), 0, binary).astype(np.uint8)

    invalid_scl = _scl_invalid_mask(scl_mask, before_scl_mask, binary.shape)
    if invalid_scl is not None:
        binary = np.where(invalid_scl, 0, binary).astype(np.uint8)

    if (
        mode == "landscape"
        and before.shape[0] >= 6
        and after.shape[0] >= 6
        and np.any(binary == 1)
    ):
        nbr_b = compute_nbr(before[3], before[5])
        nbr_a = compute_nbr(after[3], after[5])
        dnbr = compute_dnbr(nbr_b, nbr_a)
        ndvi_b = compute_ndvi(before[2], before[3])
        ndvi_a = compute_ndvi(after[2], after[3])
        dndvi = compute_dndvi(ndvi_b, ndvi_a)

        plausible_change = (dnbr > 0.05) | (dndvi < -0.05)
        binary = np.where((binary == 1) & plausible_change, 1, 0).astype(np.uint8)

    return _morph_clean(binary)


def _simplify_valid_geometry(geom: Any, tolerance: float = 0.0) -> Any:
    """Simplify geometry while preserving validity."""
    if geom.is_empty:
        return geom
    simplified = (
        geom.simplify(tolerance, preserve_topology=True) if tolerance > 0 else geom
    )
    if not simplified.is_valid:
        simplified = simplified.buffer(0)
    return simplified


def analyze_change(
    before_tif: str | Path,
    after_tif: str | Path,
    prob_mask: np.ndarray,
    case_id: str,
    mode: TrackMode = "buildings",
    threshold: float = 0.5,
    min_area_m2: float | None = None,
    cloud_pct: float = 0.0,
    cloud_mask: np.ndarray | None = None,
    scl_mask: np.ndarray | None = None,
    before_scl_mask: np.ndarray | None = None,
    simplify_tolerance_m: float = 0.0,
    report_path: str | Path | None = None,
) -> tuple[dict[str, Any], ChangeReport]:
    """Vectorize predicted change mask into RFC 7946 EPSG:4326 GeoJSON and compute UTM area stats."""
    with rasterio.open(before_tif) as src_b, rasterio.open(after_tif) as src_a:
        before = src_b.read()
        after = src_a.read()
        raster_crs = src_b.crs
        raster_transform = src_b.transform
        bounds = src_b.bounds

    if raster_crs is None:
        raise ValueError(f"GeoTIFF {before_tif} has no CRS defined")

    if prob_mask.shape != (before.shape[1], before.shape[2]):
        raise ValueError(
            f"prob_mask shape {prob_mask.shape} != raster HW {(before.shape[1], before.shape[2])}"
        )

    src_crs_obj = CRS.from_user_input(raster_crs)
    wgs84 = CRS.from_epsg(4326)
    to_wgs84 = Transformer.from_crs(src_crs_obj, wgs84, always_xy=True)

    cx = (bounds.left + bounds.right) / 2.0
    cy = (bounds.bottom + bounds.top) / 2.0
    center_lon, center_lat = to_wgs84.transform(cx, cy)

    area_crs = (
        src_crs_obj
        if src_crs_obj.is_projected
        else _utm_crs_for_lonlat(center_lon, center_lat)
    )
    to_area = (
        Transformer.from_crs(src_crs_obj, area_crs, always_xy=True)
        if src_crs_obj != area_crs
        else None
    )

    scl_invalid = _scl_invalid_mask(
        scl_mask, before_scl_mask, (before.shape[1], before.shape[2])
    )
    binary = _filter_mask_and_seasonality(
        prob_mask=prob_mask,
        threshold=threshold,
        before=before,
        after=after,
        mode=mode,
        cloud_mask=cloud_mask,
        scl_mask=scl_mask,
        before_scl_mask=before_scl_mask,
    )

    effective_min_area_m2 = (
        min_area_m2 if min_area_m2 is not None else DEFAULT_MIN_AREA_M2[mode]
    )
    to_wgs_from_area = (
        to_wgs84
        if area_crs == src_crs_obj
        else Transformer.from_crs(area_crs, wgs84, always_xy=True)
    )

    features: list[dict[str, Any]] = []
    total_changed_m2 = 0.0

    for geom_dict, value in shapes(
        binary, mask=binary == 1, transform=raster_transform
    ):
        if int(value) != 1:
            continue
        geom = shape(geom_dict)
        if geom.is_empty:
            continue

        geom_area = shapely_transform(to_area.transform, geom) if to_area else geom
        geom_area = _simplify_valid_geometry(geom_area, tolerance=simplify_tolerance_m)
        if geom_area.is_empty:
            continue

        area_m2 = float(geom_area.area)
        if area_m2 < effective_min_area_m2:
            continue

        geom_wgs = shapely_transform(to_wgs_from_area.transform, geom_area)
        if not geom_wgs.is_valid:
            geom_wgs = geom_wgs.buffer(0)
        if geom_wgs.is_empty:
            continue

        total_changed_m2 += area_m2
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "case_id": case_id,
                    "mode": mode,
                    "area_m2": round(area_m2, 2),
                    "area_ha": round(area_m2 / 10_000.0, 6),
                },
                "geometry": mapping(geom_wgs),
            }
        )

    footprint = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
    footprint_area = (
        shapely_transform(to_area.transform, footprint) if to_area else footprint
    )
    total_area_m2 = max(float(footprint_area.area), 1e-6)

    mean_ndvi_diff: float | None = None
    mean_dnbr: float | None = None
    mean_ndbi_diff: float | None = None
    extra: dict[str, Any] = {}

    if mode == "landscape" and before.shape[0] >= 6 and after.shape[0] >= 6:
        ndvi_b = compute_ndvi(before[2], before[3])
        ndvi_a = compute_ndvi(after[2], after[3])
        nbr_b = compute_nbr(before[3], before[5])
        nbr_a = compute_nbr(after[3], after[5])
        dnbr = compute_dnbr(nbr_b, nbr_a)
        ndbi_b = compute_ndbi(before[4], before[3])
        ndbi_a = compute_ndbi(after[4], after[3])

        mean_ndvi_diff = round(float(np.nanmean(ndvi_a - ndvi_b)), 4)
        mean_dnbr = round(float(np.nanmean(dnbr)), 4)
        mean_ndbi_diff = round(float(np.nanmean(ndbi_a - ndbi_b)), 4)
        extra["indices"] = ["NDVI", "NBR", "dNBR", "NDBI"]

    geojson: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": features,
    }
    clamped_cloud = (
        round(float(scl_invalid.mean() * 100.0), 3)
        if scl_invalid is not None
        else float(np.clip(cloud_pct, 0.0, 100.0))
    )
    report = ChangeReport(
        case_id=case_id,
        mode=mode,
        crs_area=area_crs.to_string(),
        threshold=threshold,
        polygons_count=len(features),
        changed_area_m2=round(total_changed_m2, 2),
        changed_area_ha=round(total_changed_m2 / 10_000.0, 6),
        total_area_m2=round(total_area_m2, 2),
        changed_ratio_pct=round(
            min(100.0, (total_changed_m2 / total_area_m2) * 100.0), 4
        ),
        cloud_pct=clamped_cloud,
        mean_ndvi_diff=mean_ndvi_diff,
        mean_dnbr=mean_dnbr,
        mean_ndbi_diff=mean_ndbi_diff,
        extra=extra,
    )

    if report_path is not None:
        save_report_json(report, report_path)

    return geojson, report


def save_geojson(geojson: dict[str, Any], path: str | Path) -> Path:
    """Save GeoJSON FeatureCollection to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(geojson, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
