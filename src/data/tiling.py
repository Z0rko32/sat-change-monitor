"""Tiling and cloud estimation utilities (stub for feat/data-tiling)."""

from __future__ import annotations

import numpy as np


def window_starts(length: int, tile: int, overlap: float = 0.25) -> list[int]:
    """Compute tile start offsets guaranteeing 100% edge coverage."""
    if length <= tile:
        return [0]
    step = max(1, int(round(tile * (1.0 - overlap))))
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
