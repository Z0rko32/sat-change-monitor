"""Model inference interface and dummy baseline (stub for feat/cv-model)."""

from __future__ import annotations

import numpy as np

from src.contracts import ModelConfig, TrackMode


def dummy_predict(
    before: np.ndarray,
    after: np.ndarray,
    mode: TrackMode = "buildings",
    config: ModelConfig | None = None,
) -> np.ndarray:
    """Return a deterministic change probability map (H, W) in [0.0, 1.0].

    Expects CHW arrays of identical shape (C, H, W).
    In feat/cv-model this stub will be replaced/extended with real U-Net inference.
    """
    _ = config
    if before.shape != after.shape:
        raise ValueError(f"Shape mismatch: before={before.shape} vs after={after.shape}")
    if before.ndim != 3:
        raise ValueError(f"Expected CHW 3D arrays, got shape {before.shape}")

    b = before.astype(np.float32)
    a = after.astype(np.float32)

    scale = max(float(np.max(np.abs(b))), float(np.max(np.abs(a))), 1.0)
    b_norm = b / scale
    a_norm = a / scale

    if mode == "landscape" and b.shape[0] >= 6:
        # Channels assumed [B02, B03, B04, B08, B11, B12] -> NBR = (B08 - B12) / (B08 + B12)
        eps = 1e-6
        nbr_before = (b_norm[3] - b_norm[5]) / (b_norm[3] + b_norm[5] + eps)
        nbr_after = (a_norm[3] - a_norm[5]) / (a_norm[3] + a_norm[5] + eps)
        dnbr = np.clip(nbr_before - nbr_after, 0.0, 1.0)
        return dnbr.astype(np.float32)

    diff = np.mean(np.abs(a_norm - b_norm), axis=0)
    max_val = float(diff.max())
    if max_val > 1e-6:
        prob = np.clip(diff / max_val, 0.0, 1.0)
    else:
        prob = np.zeros_like(diff, dtype=np.float32)
    return prob.astype(np.float32)
