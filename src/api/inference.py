"""Tiled scene inference, GeoTIFF bounds extraction, and PNG preview rendering."""

from __future__ import annotations

import importlib.util
import struct
import zlib
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio
from pyproj import CRS, Transformer

from src.contracts import ModelConfig, TrackMode, load_model_config
from src.data.tiling import tile_windows
from src.model import infer as model_infer


def load_runtime_model_config(
    config_path: Path = Path("models/config.json"),
) -> ModelConfig | None:
    """Load model configuration if present on disk."""
    if not config_path.exists():
        return None
    return load_model_config(config_path)


def detect_model_backend(config: ModelConfig | None = None) -> Literal["unet", "dummy"]:
    """Return active inference backend ('unet' if weights + torch/smp + predict_tile are ready, else 'dummy')."""
    cfg = config if config is not None else load_runtime_model_config()
    if cfg is None or cfg.architecture == "dummy" or not cfg.weights_path:
        return "dummy"
    if not Path(cfg.weights_path).is_file():
        return "dummy"
    if getattr(model_infer, "predict_tile", None) is None:
        return "dummy"
    if (
        importlib.util.find_spec("torch") is None
        or importlib.util.find_spec("segmentation_models_pytorch") is None
    ):
        return "dummy"
    return "unet"


def predict_scene(
    before: np.ndarray,
    after: np.ndarray,
    mode: TrackMode = "buildings",
    config: ModelConfig | None = None,
    overlap: float = 0.25,
) -> np.ndarray:
    """Run tiled change-detection inference across a full CHW scene with overlap averaging."""
    if before.shape != after.shape:
        raise ValueError(
            f"Shape mismatch: before={before.shape} vs after={after.shape}"
        )
    if before.ndim != 3:
        raise ValueError(f"Expected CHW 3D arrays, got shape {before.shape}")

    _, height, width = before.shape
    tile_size = config.tile_size if config is not None else 256
    windows = tile_windows(width=width, height=height, tile=tile_size, overlap=overlap)

    predict_fn = getattr(model_infer, "predict_tile", model_infer.dummy_predict)

    prob_sum = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)

    for x0, y0, tw, th in windows:
        b_tile = before[:, y0 : y0 + th, x0 : x0 + tw]
        a_tile = after[:, y0 : y0 + th, x0 : x0 + tw]
        tile_prob = predict_fn(b_tile, a_tile, mode=mode, config=config)
        prob_sum[y0 : y0 + th, x0 : x0 + tw] += tile_prob.astype(np.float32)
        weight_sum[y0 : y0 + th, x0 : x0 + tw] += 1.0

    return np.clip(prob_sum / np.maximum(weight_sum, 1.0), 0.0, 1.0).astype(np.float32)


def raster_bounds_wgs84(tif_path: str | Path) -> list[list[float]]:
    """Return [[south, west], [north, east]] bounds in EPSG:4326 for Leaflet overlays."""
    with rasterio.open(tif_path) as src:
        if src.crs is None:
            raise ValueError(f"GeoTIFF {tif_path} has no CRS defined")
        bounds = src.bounds
        transformer = Transformer.from_crs(
            CRS.from_user_input(src.crs),
            CRS.from_epsg(4326),
            always_xy=True,
        )
        west, south = transformer.transform(bounds.left, bounds.bottom)
        east, north = transformer.transform(bounds.right, bounds.top)
    return [[float(south), float(west)], [float(north), float(east)]]


def _encode_rgb_png(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 array into PNG bytes using stdlib zlib."""
    height, width, channels = rgb.shape
    if channels != 3:
        raise ValueError(f"Expected 3 channels for PNG encoding, got {channels}")

    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))
    compressed = zlib.compress(raw_rows, level=6)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _stretch_channel_to_uint8(channel: np.ndarray) -> np.ndarray:
    """Stretch a 2D numeric array to uint8 using 2-98% percentile clipping."""
    arr = channel.astype(np.float32)
    lo = float(np.percentile(arr, 2.0))
    hi = float(np.percentile(arr, 98.0))
    if hi - lo < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return scaled.astype(np.uint8)


def render_geotiff_png(tif_path: str | Path, mode: TrackMode) -> bytes:
    """Render a GeoTIFF raster to RGB PNG bytes for web map visualization."""
    with rasterio.open(tif_path) as src:
        data = src.read()

    if data.ndim != 3 or data.shape[0] == 0:
        raise ValueError(f"Invalid raster shape {data.shape} in {tif_path}")

    if mode == "landscape" and data.shape[0] >= 3:
        # Sentinel-2 order [B02, B03, B04, B08, B11, B12] -> natural RGB [B04, B03, B02]
        rgb_chw = np.stack(
            [
                _stretch_channel_to_uint8(data[2]),
                _stretch_channel_to_uint8(data[1]),
                _stretch_channel_to_uint8(data[0]),
            ],
            axis=0,
        )
    elif data.shape[0] >= 3:
        if data.dtype == np.uint8:
            rgb_chw = data[:3]
        else:
            rgb_chw = np.stack(
                [_stretch_channel_to_uint8(data[i]) for i in range(3)], axis=0
            )
    else:
        gray = data[0] if data.dtype == np.uint8 else _stretch_channel_to_uint8(data[0])
        rgb_chw = np.stack([gray, gray, gray], axis=0)

    rgb_hwc = np.ascontiguousarray(np.transpose(rgb_chw, (1, 2, 0)), dtype=np.uint8)
    return _encode_rgb_png(rgb_hwc)
