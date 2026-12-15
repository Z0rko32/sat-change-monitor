"""Spectral indices and burn/degradation probability helpers for Sentinel-2 landscape mode."""

from __future__ import annotations

import numpy as np


def _safe_norm_diff(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute (a - b) / (a + b) safely handling zeros, NaNs, and infinities."""
    arr_a = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr_b = np.nan_to_num(b.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    denom = arr_a + arr_b
    valid = np.abs(denom) > eps
    out = np.zeros_like(arr_a, dtype=np.float32)
    out[valid] = (arr_a[valid] - arr_b[valid]) / denom[valid]
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def compute_ndvi(red: np.ndarray, nir: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalized Difference Vegetation Index: (NIR - Red) / (NIR + Red)."""
    return _safe_norm_diff(nir, red, eps=eps)


def compute_nbr(nir: np.ndarray, swir2: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalized Burn Ratio: (NIR - SWIR2) / (NIR + SWIR2)."""
    return _safe_norm_diff(nir, swir2, eps=eps)


def compute_dnbr(nbr_before: np.ndarray, nbr_after: np.ndarray) -> np.ndarray:
    """Delta Normalized Burn Ratio: NBR_before - NBR_after."""
    b = np.nan_to_num(nbr_before.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    a = np.nan_to_num(nbr_after.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (b - a).astype(np.float32)


def compute_ndbi(swir1: np.ndarray, nir: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalized Difference Built-up Index: (SWIR1 - NIR) / (SWIR1 + NIR)."""
    return _safe_norm_diff(swir1, nir, eps=eps)


def compute_dndvi(ndvi_before: np.ndarray, ndvi_after: np.ndarray) -> np.ndarray:
    """Delta NDVI: NDVI_after - NDVI_before (negative values indicate vegetation loss)."""
    b = np.nan_to_num(ndvi_before.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    a = np.nan_to_num(ndvi_after.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (a - b).astype(np.float32)


def estimate_burn_degradation_prob(
    before: np.ndarray,
    after: np.ndarray,
) -> np.ndarray:
    """Estimate burn/vegetation-degradation probability map in [0.0, 1.0] from dNBR and dNDVI.

    Expects CHW arrays with at least 6 bands: [B02, B03, B04(Red), B08(NIR), B11(SWIR1), B12(SWIR2)].
    """
    h, w = before.shape[1], before.shape[2]
    if before.shape[0] < 6 or after.shape[0] < 6:
        return np.zeros((h, w), dtype=np.float32)

    ndvi_b = compute_ndvi(before[2], before[3])
    ndvi_a = compute_ndvi(after[2], after[3])
    dndvi = compute_dndvi(ndvi_b, ndvi_a)

    nbr_b = compute_nbr(before[3], before[5])
    nbr_a = compute_nbr(after[3], after[5])
    dnbr = compute_dnbr(nbr_b, nbr_a)

    burn_score = np.clip((dnbr - 0.10) / 0.40, 0.0, 1.0)
    veg_loss_score = np.clip((-dndvi - 0.05) / 0.35, 0.0, 1.0)
    prob = 0.65 * burn_score + 0.35 * veg_loss_score
    return np.clip(prob, 0.0, 1.0).astype(np.float32)
