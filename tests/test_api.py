"""Tests for FastAPI demo service, tiled inference, image overlays, and Leaflet UI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from fastapi.testclient import TestClient

from src.api import app as api_app_module
from src.api import inference as api_inference_module
from src.api.app import app
from src.api.inference import detect_model_backend, predict_scene
from src.contracts import ModelConfig
from tests.fixtures.generate_fixtures import generate_synthetic_fixtures


@pytest.fixture(scope="module")
def api_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    out_dir = tmp_path_factory.mktemp("api_fixtures")
    manifest = generate_synthetic_fixtures(out_dir=out_dir, tile_size=64, seed=123)
    app.state.manifest_path = manifest
    return TestClient(app)


def test_index_serves_leaflet_ui(api_client: TestClient) -> None:
    resp = api_client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Sat Change Monitor" in resp.text
    if 'id="root"' in resp.text:
        assert "/assets/" in resp.text
    else:
        assert "leaflet" in resp.text.lower()
        assert "autoThreshold" in resp.text
        assert "@media (max-width: 768px)" in resp.text
        assert "invalidateSize" in resp.text


def test_index_and_assets_serve_built_react_spa(
    api_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text(
        '<!doctype html><title>Sat Change Monitor</title><div id="root"></div>'
        '<script type="module" src="/assets/app.js"></script>',
        encoding="utf-8",
    )
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")
    monkeypatch.setattr(api_app_module, "FRONTEND_DIST_DIR", dist_dir)

    resp_idx = api_client.get("/")
    assert resp_idx.status_code == 200
    assert 'id="root"' in resp_idx.text
    assert "/assets/app.js" in resp_idx.text

    resp_js = api_client.get("/assets/app.js")
    assert resp_js.status_code == 200
    assert "console.log('ok')" in resp_js.text

    assert api_client.get("/assets/missing.js").status_code == 404
    assert api_client.get("/assets/../index.html").status_code == 404


def test_cases_include_bounds_wgs84(api_client: TestClient) -> None:
    resp = api_client.get("/cases")
    assert resp.status_code == 200
    cases = resp.json()["cases"]
    assert len(cases) == 6
    for item in cases:
        bounds = item["bounds_wgs84"]
        assert isinstance(bounds, list) and len(bounds) == 2
        (south, west), (north, east) = bounds
        assert south < north
        assert west < east


@pytest.mark.parametrize("track", ["buildings", "landscape"])
def test_case_images_render_valid_png(api_client: TestClient, track: str) -> None:
    cases = api_client.get("/cases").json()["cases"]
    case_id = next(c["case_id"] for c in cases if c["track"] == track)

    for stage in ("before", "after"):
        resp = api_client.get(f"/cases/{case_id}/image/{stage}")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/png"
        assert resp.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_case_image_error_handling(api_client: TestClient) -> None:
    assert api_client.get("/cases/nonexistent_case/image/before").status_code == 404
    cases = api_client.get("/cases").json()["cases"]
    case_id = cases[0]["case_id"]
    assert api_client.get(f"/cases/{case_id}/image/invalid_stage").status_code == 422


def test_analyze_buildings_and_landscape(api_client: TestClient) -> None:
    cases = api_client.get("/cases").json()["cases"]
    bld_id = next(c["case_id"] for c in cases if c["track"] == "buildings")
    lnd_id = next(c["case_id"] for c in cases if c["track"] == "landscape")

    r_bld = api_client.post("/analyze", json={"case_id": bld_id, "threshold": 0.5})
    assert r_bld.status_code == 200
    p_bld = r_bld.json()
    assert p_bld["report"]["mode"] == "buildings"
    assert p_bld["report"]["polygons_count"] >= 1
    assert p_bld["geojson"]["type"] == "FeatureCollection"
    assert len(p_bld["bounds_wgs84"]) == 2

    r_lnd = api_client.post("/analyze", json={"case_id": lnd_id, "threshold": 0.4})
    assert r_lnd.status_code == 200
    p_lnd = r_lnd.json()
    assert p_lnd["report"]["mode"] == "landscape"
    assert p_lnd["report"]["polygons_count"] >= 1
    assert p_lnd["report"]["mean_dnbr"] is not None

    assert (
        api_client.post("/analyze", json={"case_id": "missing_id"}).status_code == 404
    )


def test_tiled_predict_scene_multi_window() -> None:
    before = np.full((3, 96, 96), 50, dtype=np.uint8)
    after = before.copy()
    after[:, 32:64, 32:64] = 220

    cfg = ModelConfig(mode="buildings", tile_size=64, threshold=0.5)
    prob = predict_scene(before, after, mode="buildings", config=cfg, overlap=0.25)

    assert prob.shape == (96, 96)
    assert prob.dtype == np.float32
    assert float(prob.min()) >= 0.0
    assert float(prob.max()) <= 1.0
    assert float(prob[48, 48]) > 0.8
    assert float(prob[4, 4]) < 0.2


def test_health_reports_model_backend(
    api_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_backend"] in {"unet", "dummy"}
    assert "default_threshold" in data
    assert data["default_thresholds"]["landscape"] == pytest.approx(0.25)

    # Verify detect_model_backend returns "unet" only when weights, predict_tile, and torch/smp exist
    weights_file = tmp_path / "best.pt"
    weights_file.write_bytes(b"stub")
    unet_cfg = ModelConfig(
        mode="buildings",
        architecture="unet",
        encoder="resnet34",
        threshold=0.65,
        weights_path=str(weights_file),
    )

    monkeypatch.setattr(
        api_inference_module.model_infer,
        "predict_tile",
        lambda *a, **kw: None,
        raising=False,
    )
    monkeypatch.setattr(
        api_inference_module.importlib.util, "find_spec", lambda name: object()
    )
    assert detect_model_backend(unet_cfg) == "unet"

    monkeypatch.setattr(
        api_inference_module.importlib.util, "find_spec", lambda name: None
    )
    assert detect_model_backend(unet_cfg) == "dummy"


def test_analyze_uses_config_threshold_when_omitted(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = api_client.get("/cases").json()["cases"]
    bld_id = next(c["case_id"] for c in cases if c["track"] == "buildings")

    custom_cfg = ModelConfig(mode="buildings", tile_size=64, threshold=0.65)
    monkeypatch.setattr(api_app_module, "load_runtime_model_config", lambda: custom_cfg)

    resp_default = api_client.post("/analyze", json={"case_id": bld_id})
    assert resp_default.status_code == 200
    assert resp_default.json()["report"]["threshold"] == pytest.approx(0.65)

    resp_override = api_client.post(
        "/analyze", json={"case_id": bld_id, "threshold": 0.35}
    )
    assert resp_override.status_code == 200
    assert resp_override.json()["report"]["threshold"] == pytest.approx(0.35)

    lnd_id = next(c["case_id"] for c in cases if c["track"] == "landscape")
    resp_lnd = api_client.post("/analyze", json={"case_id": lnd_id})
    assert resp_lnd.status_code == 200
    assert resp_lnd.json()["report"]["threshold"] == pytest.approx(0.25)


def test_analyze_landscape_forwards_scl_mask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = generate_synthetic_fixtures(out_dir=tmp_path, tile_size=64, seed=77)
    df = pd.read_csv(manifest)
    lnd_row = df[df["track"] == "landscape"].iloc[0]
    after_path = Path(lnd_row["after_path"])

    # Create a sibling *_scl.tif marking the entire tile as cloud shadow (SCL code 3)
    scl_path = after_path.with_name(f"{after_path.stem}_scl{after_path.suffix}")
    with rasterio.open(after_path) as src:
        profile = src.profile.copy()
        profile.update(count=1, dtype="uint8")
        scl_arr = np.full((src.height, src.width), 3, dtype=np.uint8)
        with rasterio.open(scl_path, "w", **profile) as dst:
            dst.write(scl_arr, 1)

    monkeypatch.setattr(app.state, "manifest_path", manifest, raising=False)
    client = TestClient(app)
    resp = client.post("/analyze", json={"case_id": lnd_row["tile_id"]})
    assert resp.status_code == 200
    report = resp.json()["report"]
    assert report["polygons_count"] == 0
    assert report["changed_area_m2"] == 0.0
