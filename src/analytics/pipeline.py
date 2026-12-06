"""Spectral indices, GeoJSON vectorization, and UTM area reporting (stub for feat/geo-analytics)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.features import shapes
from shapely.geometry import mapping, shape
from shapely.ops import transform as shapely_transform

from src.contracts import ChangeReport, TrackMode


def compute_ndvi(red: np.ndarray, nir: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    r = red.astype(np.float32)
    n = nir.astype(np.float32)
    return (n - r) / (n + r + eps)


def compute_nbr(nir: np.ndarray, swir2: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = nir.astype(np.float32)
    s = swir2.astype(np.float32)
    return (n - s) / (n + s + eps)


def compute_ndbi(swir1: np.ndarray, nir: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    s = swir1.astype(np.float32)
    n = nir.astype(np.float32)
    return (s - n) / (s + n + eps)


def _utm_crs_for_lonlat(lon: float, lat: float) -> CRS:
    zone = int((lon + 180.0) // 6.0) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return CRS.from_epsg(epsg)


def analyze_change(
    before_tif: str | Path,
    after_tif: str | Path,
    prob_mask: np.ndarray,
    case_id: str,
    mode: TrackMode = "buildings",
    threshold: float = 0.5,
    min_area_m2: float = 1.0,
    cloud_pct: float = 0.0,
) -> tuple[dict[str, Any], ChangeReport]:
    """Vectorize predicted change mask into EPSG:4326 GeoJSON and compute UTM area stats."""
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

    area_crs = src_crs_obj if src_crs_obj.is_projected else _utm_crs_for_lonlat(center_lon, center_lat)
    to_area = (
        Transformer.from_crs(src_crs_obj, area_crs, always_xy=True)
        if src_crs_obj != area_crs
        else None
    )

    binary = (prob_mask >= threshold).astype(np.uint8)
    features: list[dict[str, Any]] = []
    total_changed_m2 = 0.0

    for geom_dict, value in shapes(binary, mask=binary == 1, transform=raster_transform):
        if int(value) != 1:
            continue
        geom = shape(geom_dict)
        geom_area = shapely_transform(to_area.transform, geom) if to_area else geom
        area_m2 = float(geom_area.area)
        if area_m2 < min_area_m2:
            continue

        geom_wgs = shapely_transform(to_wgs84.transform, geom)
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

    # Total raster footprint area in area_crs
    from shapely.geometry import box

    footprint = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
    footprint_area = shapely_transform(to_area.transform, footprint) if to_area else footprint
    total_area_m2 = max(float(footprint_area.area), 1e-6)

    mean_ndvi_diff: float | None = None
    mean_dnbr: float | None = None
    mean_ndbi_diff: float | None = None
    if mode == "landscape" and before.shape[0] >= 6 and after.shape[0] >= 6:
        # Band order [B02, B03, B04(Red), B08(NIR), B11(SWIR1), B12(SWIR2)]
        ndvi_b = compute_ndvi(before[2], before[3])
        ndvi_a = compute_ndvi(after[2], after[3])
        nbr_b = compute_nbr(before[3], before[5])
        nbr_a = compute_nbr(after[3], after[5])
        ndbi_b = compute_ndbi(before[4], before[3])
        ndbi_a = compute_ndbi(after[4], after[3])
        mean_ndvi_diff = round(float(np.mean(ndvi_a - ndvi_b)), 4)
        mean_dnbr = round(float(np.mean(nbr_b - nbr_a)), 4)
        mean_ndbi_diff = round(float(np.mean(ndbi_a - ndbi_b)), 4)

    geojson: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": features,
    }
    report = ChangeReport(
        case_id=case_id,
        mode=mode,
        crs_area=area_crs.to_string(),
        threshold=threshold,
        polygons_count=len(features),
        changed_area_m2=round(total_changed_m2, 2),
        changed_area_ha=round(total_changed_m2 / 10_000.0, 6),
        total_area_m2=round(total_area_m2, 2),
        changed_ratio_pct=round(min(100.0, (total_changed_m2 / total_area_m2) * 100.0), 4),
        cloud_pct=cloud_pct,
        mean_ndvi_diff=mean_ndvi_diff,
        mean_dnbr=mean_dnbr,
        mean_ndbi_diff=mean_ndbi_diff,
    )
    return geojson, report
