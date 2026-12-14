"""Model inference interface: U-Net inference with graceful fallback to dummy baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.contracts import ModelConfig, TrackMode, load_model_config
from src.data.tiling import tile_windows
from src.model.dataset import normalize_tile

_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}


def dummy_predict(
    before: np.ndarray,
    after: np.ndarray,
    mode: TrackMode = "buildings",
    config: ModelConfig | None = None,
) -> np.ndarray:
    """Return a deterministic change probability map (H, W) in [0.0, 1.0].

    Expects CHW arrays of identical shape (C, H, W).
    """
    _ = config
    if before.shape != after.shape:
        raise ValueError(
            f"Shape mismatch: before={before.shape} vs after={after.shape}"
        )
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


def _load_torch_model(config: ModelConfig) -> tuple[Any, Any] | None:
    """Load and cache trained U-Net checkpoint if weights and torch/smp are available."""
    if config.architecture == "dummy" or not config.weights_path:
        return None
    weights_file = Path(config.weights_path)
    if not weights_file.exists():
        return None

    cache_key = str(weights_file.resolve())
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    try:
        import segmentation_models_pytorch as smp
        import torch
    except ImportError:
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_file, map_location=device, weights_only=True)
    encoder = ckpt.get("encoder", config.encoder)
    in_channels = int(ckpt.get("in_channels", config.in_channels))
    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=in_channels,
        classes=1,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    _MODEL_CACHE[cache_key] = (model, device)
    return model, device


def predict_tile(
    before: np.ndarray,
    after: np.ndarray,
    mode: TrackMode = "buildings",
    config: ModelConfig | None = None,
    config_path: str | Path | None = None,
) -> np.ndarray:
    """Predict change probability map (H, W) in [0.0, 1.0] for one CHW tile pair.

    Uses trained U-Net when config.weights_path exists and PyTorch/smp are installed;
    otherwise falls back cleanly to dummy_predict() so lightweight CI stays green.
    """
    if before.shape != after.shape:
        raise ValueError(
            f"Shape mismatch: before={before.shape} vs after={after.shape}"
        )
    if before.ndim != 3:
        raise ValueError(f"Expected CHW 3D arrays, got shape {before.shape}")

    cfg = config
    if cfg is None and config_path is not None and Path(config_path).exists():
        cfg = load_model_config(config_path)

    if cfg is None or cfg.mode != mode:
        return dummy_predict(before, after, mode=mode, config=cfg)

    loaded = _load_torch_model(cfg)
    if loaded is None:
        return dummy_predict(before, after, mode=mode, config=cfg)

    import torch

    model, device = loaded
    b_norm = normalize_tile(before, cfg.normalization)
    a_norm = normalize_tile(after, cfg.normalization)
    x = np.concatenate([b_norm, a_norm], axis=0).astype(np.float32)

    # Pad spatial dims to a multiple of 32 (required by U-Net/ResNet encoder), then crop back
    _, orig_h, orig_w = x.shape
    pad_h = (32 - orig_h % 32) % 32
    pad_w = (32 - orig_w % 32) % 32
    if pad_h > 0 or pad_w > 0:
        x = np.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")

    x_batch = x[np.newaxis, ...]
    with torch.no_grad():
        tensor = torch.from_numpy(x_batch).to(device)
        prob = torch.sigmoid(model(tensor))[0, 0, :orig_h, :orig_w].cpu().numpy()
    return np.clip(prob, 0.0, 1.0).astype(np.float32)


def predict_scene_tiled(
    before: np.ndarray,
    after: np.ndarray,
    mode: TrackMode = "buildings",
    config: ModelConfig | None = None,
    tile_size: int = 256,
    overlap: float = 0.25,
) -> np.ndarray:
    """Run overlapping tiled inference across a full (C, H, W) scene and average overlaps."""
    if before.shape != after.shape:
        raise ValueError(
            f"Shape mismatch: before={before.shape} vs after={after.shape}"
        )
    _, height, width = before.shape
    windows = tile_windows(width=width, height=height, tile=tile_size, overlap=overlap)

    prob_sum = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)

    for x0, y0, tw, th in windows:
        b_crop = before[:, y0 : y0 + th, x0 : x0 + tw]
        a_crop = after[:, y0 : y0 + th, x0 : x0 + tw]
        tile_prob = predict_tile(b_crop, a_crop, mode=mode, config=config)
        prob_sum[y0 : y0 + th, x0 : x0 + tw] += tile_prob
        weight_sum[y0 : y0 + th, x0 : x0 + tw] += 1.0

    return (prob_sum / np.maximum(weight_sum, 1.0)).astype(np.float32)
