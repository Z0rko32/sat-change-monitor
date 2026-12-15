"""Bitemporal GeoTIFF dataset and synchronous geometric augmentations."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import rasterio

from src.contracts import TrackMode, validate_manifest_df, validate_split_df

NormMode = Literal["uint8_div255", "s2_div10000", "minmax"]


def normalize_tile(
    arr: np.ndarray, normalization: NormMode = "uint8_div255"
) -> np.ndarray:
    """Normalize CHW raster array into float32 [0.0, 1.0]."""
    x = arr.astype(np.float32)
    if normalization == "uint8_div255":
        return np.clip(x / 255.0, 0.0, 1.0)
    if normalization == "s2_div10000":
        return np.clip(x / 10000.0, 0.0, 1.0)
    max_val = float(np.max(np.abs(x)))
    if max_val > 1e-6:
        return np.clip(x / max_val, 0.0, 1.0)
    return np.zeros_like(x, dtype=np.float32)


def sync_geometric_augment(
    before: np.ndarray,
    after: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply identical geometric transforms (hflip, vflip, rot90) to before, after, and mask.

    Intentionally avoids per-channel photometric jitter so spectral ratios stay physically valid.
    Expects before/after of shape (C, H, W) and mask of shape (H, W).
    """
    b, a, m = before, after, mask

    if rng.random() < 0.5:
        b = np.flip(b, axis=2)
        a = np.flip(a, axis=2)
        m = np.flip(m, axis=1)

    if rng.random() < 0.5:
        b = np.flip(b, axis=1)
        a = np.flip(a, axis=1)
        m = np.flip(m, axis=0)

    k = int(rng.integers(0, 4))
    if k > 0:
        b = np.rot90(b, k=k, axes=(1, 2))
        a = np.rot90(a, k=k, axes=(1, 2))
        m = np.rot90(m, k=k, axes=(0, 1))

    return np.ascontiguousarray(b), np.ascontiguousarray(a), np.ascontiguousarray(m)


def independent_exposure_augment(
    before: np.ndarray,
    after: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply independent scalar gain/bias per date to mimic illumination shifts."""

    def _shift(img: np.ndarray) -> np.ndarray:
        if rng.random() >= 0.7:
            return img
        gain = float(rng.uniform(0.85, 1.15))
        bias = float(rng.uniform(-0.05, 0.05))
        return np.clip(img * gain + bias, 0.0, 1.0).astype(np.float32)

    return _shift(before), _shift(after)


class BitemporalChangeDataset:
    """PyTorch-compatible dataset reading aligned GeoTIFF pairs from manifest + split CSV."""

    def __init__(
        self,
        manifest_path: str | Path,
        split_path: str | Path,
        split: Literal["train", "val", "test"] = "train",
        track: TrackMode = "buildings",
        normalization: NormMode = "uint8_div255",
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        manifest_df = pd.read_csv(manifest_path)
        split_df = pd.read_csv(split_path)
        validate_manifest_df(manifest_df)
        validate_split_df(split_df)

        merged = manifest_df.merge(
            split_df[["tile_id", "split", "group_id"]], on="tile_id", how="inner"
        )
        # Strictly exclude buffer ('drop') tiles and filter by requested split & track
        filtered = merged[
            (merged["split"] == split) & (merged["track"] == track)
        ].reset_index(drop=True)

        self.df = filtered
        self.track = track
        self.normalization: NormMode = normalization
        self.augment = augment and (split == "train")
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray, str]:
        row = self.df.iloc[idx]
        with rasterio.open(row["before_path"]) as sb:
            before = sb.read()
        with rasterio.open(row["after_path"]) as sa:
            after = sa.read()

        mask_path = str(row["mask_path"]) if pd.notna(row["mask_path"]) else ""
        if mask_path and Path(mask_path).exists():
            with rasterio.open(mask_path) as sm:
                mask = (sm.read(1) > 0).astype(np.float32)
        else:
            mask = np.zeros((before.shape[1], before.shape[2]), dtype=np.float32)

        before_n = normalize_tile(before, self.normalization)
        after_n = normalize_tile(after, self.normalization)

        if self.augment:
            before_n, after_n, mask = sync_geometric_augment(
                before_n, after_n, mask, self.rng
            )
            if self.track == "buildings":
                before_n, after_n = independent_exposure_augment(
                    before_n, after_n, self.rng
                )

        x = np.concatenate([before_n, after_n], axis=0).astype(np.float32)
        y = mask[np.newaxis, :, :].astype(np.float32)
        return x, y, str(row["tile_id"])
