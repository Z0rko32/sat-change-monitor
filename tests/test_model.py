"""Unit tests for CV model dataset, augmentations, metrics, threshold sweep, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.contracts import ModelConfig
from src.geo.split import make_stub_group_split
from src.model.dataset import (
    BitemporalChangeDataset,
    independent_exposure_augment,
    normalize_tile,
    sync_geometric_augment,
)
from src.model.infer import predict_scene_tiled, predict_tile
from src.model.train import compute_binary_metrics, sweep_best_threshold
from tests.fixtures.generate_fixtures import generate_synthetic_fixtures


@pytest.fixture(scope="module")
def model_fixtures(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("model_fixtures")
    manifest_path = generate_synthetic_fixtures(out_dir=root, tile_size=64, seed=7)
    manifest_df = pd.read_csv(manifest_path)
    split_df = make_stub_group_split(manifest_df)
    # Mark one tile as 'drop' to ensure dataset strictly excludes buffer tiles
    split_df.loc[split_df["split"] == "test", "split"] = "drop"
    split_path = root / "split.csv"
    split_df.to_csv(split_path, index=False)
    return manifest_path, split_path


def test_normalize_tile_modes() -> None:
    arr = np.array([[[0, 255]]], dtype=np.uint8)
    out = normalize_tile(arr, "uint8_div255")
    assert out.dtype == np.float32
    assert float(out.min()) == pytest.approx(0.0)
    assert float(out.max()) == pytest.approx(1.0)

    s2 = np.array([[[0, 5000, 12000]]], dtype=np.uint16)
    out_s2 = normalize_tile(s2, "s2_div10000")
    assert float(out_s2[0, 0, 1]) == pytest.approx(0.5)
    assert float(out_s2[0, 0, 2]) == pytest.approx(1.0)


def test_sync_geometric_augment_keeps_alignment() -> None:
    rng = np.random.default_rng(123)
    before = np.zeros((3, 16, 16), dtype=np.float32)
    after = np.zeros((3, 16, 16), dtype=np.float32)
    mask = np.zeros((16, 16), dtype=np.float32)

    before[:, 2:6, 3:7] = 0.2
    after[:, 2:6, 3:7] = 0.9
    mask[2:6, 3:7] = 1.0

    for _ in range(10):
        b_aug, a_aug, m_aug = sync_geometric_augment(before, after, mask, rng)
        assert b_aug.shape == before.shape
        assert m_aug.shape == mask.shape
        # Exact pixel alignment: changed pixels in after must match mask == 1
        assert np.array_equal((a_aug[0] > 0.5), (m_aug > 0.5))


def test_independent_exposure_augment_bounds_and_channel_ratio() -> None:
    rng = np.random.default_rng(7)
    before = np.full((3, 8, 8), 0.4, dtype=np.float32)
    after = np.stack(
        [
            np.full((8, 8), 0.2, dtype=np.float32),
            np.full((8, 8), 0.4, dtype=np.float32),
            np.full((8, 8), 0.6, dtype=np.float32),
        ]
    )
    b_aug, a_aug = independent_exposure_augment(before, after, rng)
    assert b_aug.shape == before.shape and a_aug.shape == after.shape
    assert b_aug.dtype == np.float32 and a_aug.dtype == np.float32
    assert 0.0 <= float(b_aug.min()) <= float(b_aug.max()) <= 1.0
    assert 0.0 <= float(a_aug.min()) <= float(a_aug.max()) <= 1.0
    # Scalar shift preserves monotonic ordering across RGB channels
    assert float(a_aug[0].mean()) < float(a_aug[1].mean()) < float(a_aug[2].mean())


def test_bitemporal_dataset_excludes_drop(model_fixtures: tuple[Path, Path]) -> None:
    manifest_path, split_path = model_fixtures
    ds_train = BitemporalChangeDataset(
        manifest_path, split_path, split="train", track="buildings", augment=True
    )
    ds_test = BitemporalChangeDataset(
        manifest_path, split_path, split="test", track="buildings", augment=False
    )
    assert len(ds_train) >= 1
    assert len(ds_test) == 0  # all test rows were turned into 'drop'

    x, y, tile_id = ds_train[0]
    assert x.shape == (6, 64, 64)
    assert y.shape == (1, 64, 64)
    assert x.dtype == np.float32
    assert 0.0 <= float(x.min()) <= float(x.max()) <= 1.0
    assert isinstance(tile_id, str) and len(tile_id) > 0


def test_metrics_and_threshold_sweep() -> None:
    gt = np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
    probs = np.array([0.05, 0.10, 0.20, 0.35, 0.45, 0.80], dtype=np.float32)

    m50 = compute_binary_metrics(probs, gt, threshold=0.5)
    best_th, best_m = sweep_best_threshold(probs, gt)

    assert best_m["f1"] >= m50["f1"]
    assert best_m["f1"] == pytest.approx(1.0, abs=1e-3)
    assert 0.20 < best_th <= 0.35


def test_predict_tile_and_tiled_scene_fallback() -> None:
    before = np.full((3, 96, 128), 50, dtype=np.uint8)
    after = before.copy()
    after[:, 20:50, 40:80] = 220

    cfg = ModelConfig(
        mode="buildings", architecture="unet", weights_path="models/nonexistent.pt"
    )
    prob_tile = predict_tile(before, after, mode="buildings", config=cfg)
    assert prob_tile.shape == (96, 128)
    assert prob_tile.dtype == np.float32
    assert 0.0 <= float(prob_tile.min()) <= float(prob_tile.max()) <= 1.0
    assert float(prob_tile[30, 60]) > float(prob_tile[5, 5])

    prob_scene = predict_scene_tiled(
        before, after, mode="buildings", config=cfg, tile_size=64, overlap=0.25
    )
    assert prob_scene.shape == (96, 128)
    assert float(prob_scene[30, 60]) > 0.5
