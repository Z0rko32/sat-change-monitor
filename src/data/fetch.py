"""Reproducible data ingestion for buildings (LEVIR_CDPlus) and landscape (burn2scar + Sentinel-2)."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.windows import from_bounds as window_from_bounds

DEFAULT_LEVIR_REPO = "blanchon/LEVIR_CDPlus"
DEFAULT_LEVIR_SHARDS = (
    "data/train-00000-of-00005.parquet",
    "data/test-00000-of-00003.parquet",
)
DEFAULT_BURN2SCAR_URL = (
    "https://zenodo.org/api/records/24397115/files/sample.zip/content"
)
STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"

# Sentinel-2 L2A STAC asset keys mapped to contract band order [B02, B03, B04, B08, B11, B12]
S2_SPECTRAL_ASSETS = ("blue", "green", "red", "nir", "swir16", "swir22")
S2_SCL_ASSET = "scl"

DEFAULT_COPERNICUS_PAIRS: list[dict[str, Any]] = [
    {
        "name": "rhodes_fire_2023",
        "bbox": [27.84, 36.07, 27.93, 36.14],
        "before_range": "2023-07-01/2023-07-16",
        "after_range": "2023-08-01/2023-08-25",
        "max_cloud_cover": 15,
    },
    {
        "name": "maui_fire_2023",
        "bbox": [-156.70, 20.85, -156.63, 20.91],
        "before_range": "2023-07-15/2023-08-06",
        "after_range": "2023-08-12/2023-09-05",
        "max_cloud_cover": 15,
    },
]


def load_fetch_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load fetch section from params.yaml if available, otherwise return defaults."""
    defaults: dict[str, Any] = {
        "raw_dir": "data/raw",
        "levir_repo": DEFAULT_LEVIR_REPO,
        "levir_shards": list(DEFAULT_LEVIR_SHARDS),
        "burn2scar_url": DEFAULT_BURN2SCAR_URL,
        "copernicus_pairs": DEFAULT_COPERNICUS_PAIRS,
    }
    path = Path(params_path)
    if not path.exists():
        return defaults
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return defaults
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    fetch_cfg = data.get("fetch", {})
    if isinstance(fetch_cfg, dict):
        defaults.update(fetch_cfg)
    return defaults


def download_file(
    url: str,
    dest: Path,
    force: bool = False,
    timeout: float = 120.0,
) -> Path:
    """Stream-download a file atomically via a .part temporary file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(
            f"[fetch] Skip existing file: {dest} ({dest.stat().st_size / 1_048_576:.1f} MB)"
        )
        return dest

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    print(f"[fetch] Downloading {url} -> {dest}")
    with (
        httpx.Client(follow_redirects=True, timeout=timeout) as client,
        client.stream("GET", url) as resp,
    ):
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", "0"))
        downloaded = 0
        last_report_mb = -1
        with tmp_path.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                mb = downloaded // (50 * 1_048_576)
                if mb > last_report_mb and total > 0:
                    last_report_mb = mb
                    pct = (downloaded / total) * 100.0
                    print(
                        f"  ... {downloaded / 1_048_576:.1f} / "
                        f"{total / 1_048_576:.1f} MB ({pct:.0f}%)"
                    )
    tmp_path.replace(dest)
    print(f"[fetch] Saved {dest} ({dest.stat().st_size / 1_048_576:.1f} MB)")
    return dest


def fetch_levir_cdplus(
    raw_dir: Path,
    shards: list[str] | tuple[str, ...] = DEFAULT_LEVIR_SHARDS,
    repo: str = DEFAULT_LEVIR_REPO,
    force: bool = False,
) -> list[Path]:
    """Download selected parquet shards of blanchon/LEVIR_CDPlus from Hugging Face."""
    out_dir = raw_dir / "levir_cdplus"
    saved: list[Path] = []
    for shard in shards:
        filename = Path(shard).name
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{shard}"
        dest = out_dir / filename
        saved.append(download_file(url=url, dest=dest, force=force))
    return saved


def fetch_burn2scar(
    raw_dir: Path,
    url: str = DEFAULT_BURN2SCAR_URL,
    force: bool = False,
) -> Path:
    """Download and extract burn2scar sample.zip from Zenodo."""
    out_dir = raw_dir / "burn2scar"
    zip_path = out_dir / "sample.zip"
    extract_dir = out_dir / "extracted"

    download_file(url=url, dest=zip_path, force=force)

    marker = extract_dir / ".extracted"
    if marker.exists() and not force:
        print(f"[fetch] Skip already extracted burn2scar: {extract_dir}")
        return extract_dir

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] Extracting {zip_path} -> {extract_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    marker.write_text("ok\n", encoding="utf-8")
    return extract_dir


def _normalize_stac_datetime(date_range: str) -> str:
    """Convert 'YYYY-MM-DD/YYYY-MM-DD' to RFC 3339 timestamps required by STAC APIs."""
    parts = date_range.split("/")
    if len(parts) != 2:
        return date_range
    start, end = parts[0].strip(), parts[1].strip()
    if len(start) == 10:
        start += "T00:00:00Z"
    if len(end) == 10:
        end += "T23:59:59Z"
    return f"{start}/{end}"


def _search_stac_item(
    bbox: list[float],
    date_range: str,
    max_cloud_cover: float = 20.0,
) -> dict[str, Any]:
    """Find the least-cloudy Sentinel-2 L2A STAC item covering bbox in date_range."""
    dt = _normalize_stac_datetime(date_range)
    queries = [
        {
            "eo:cloud_cover": {"lte": max_cloud_cover},
            "s2:nodata_pixel_percentage": {"lte": 20.0},
        },
        {"eo:cloud_cover": {"lte": max_cloud_cover}},
    ]
    features: list[dict[str, Any]] = []
    with httpx.Client(timeout=60.0) as client:
        for query in queries:
            payload = {
                "collections": ["sentinel-2-l2a"],
                "bbox": bbox,
                "datetime": dt,
                "limit": 20,
                "query": query,
            }
            resp = client.post(STAC_SEARCH_URL, json=payload)
            resp.raise_for_status()
            features = resp.json().get("features", [])
            if features:
                break
    if not features:
        raise RuntimeError(
            f"No Sentinel-2 L2A scenes found for bbox={bbox}, datetime={date_range}, "
            f"cloud<={max_cloud_cover}%"
        )
    features.sort(
        key=lambda f: (
            float(f.get("properties", {}).get("s2:nodata_pixel_percentage", 0.0)),
            float(f.get("properties", {}).get("eo:cloud_cover", 100.0)),
        )
    )
    return features[0]


def _download_s2_crop(
    item: dict[str, Any],
    bbox_wgs84: list[float],
    out_spectral: Path,
    out_scl: Path,
) -> None:
    """Read a cropped 6-band Sentinel-2 L2A GeoTIFF (10m) and SCL mask from COG assets."""
    assets = item.get("assets", {})
    ref_href = assets["blue"]["href"]

    with rasterio.open(ref_href) as ref_src:
        crs = ref_src.crs
        transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        minx, miny = transformer.transform(bbox_wgs84[0], bbox_wgs84[1])
        maxx, maxy = transformer.transform(bbox_wgs84[2], bbox_wgs84[3])

        win = window_from_bounds(minx, miny, maxx, maxy, transform=ref_src.transform)
        win = win.round_offsets().round_lengths()
        height = int(win.height)
        width = int(win.width)
        if height < 32 or width < 32:
            raise RuntimeError(
                f"Cropped Sentinel-2 window too small: {(height, width)}"
            )
        bounds = ref_src.window_bounds(win)
        out_transform = from_bounds(*bounds, width=width, height=height)

    bands: list[np.ndarray] = []
    for asset_key in S2_SPECTRAL_ASSETS:
        href = assets[asset_key]["href"]
        with rasterio.open(href) as src:
            src_win = window_from_bounds(*bounds, transform=src.transform)
            arr = src.read(
                1,
                window=src_win,
                out_shape=(height, width),
                resampling=Resampling.bilinear,
                boundless=True,
                fill_value=0,
            )
            bands.append(arr.astype(np.uint16))

    stack = np.stack(bands, axis=0)
    out_spectral.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_spectral,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=len(S2_SPECTRAL_ASSETS),
        dtype="uint16",
        crs=crs,
        transform=out_transform,
        compress="deflate",
    ) as dst:
        dst.write(stack)

    if S2_SCL_ASSET in assets:
        with rasterio.open(assets[S2_SCL_ASSET]["href"]) as scl_src:
            scl_win = window_from_bounds(*bounds, transform=scl_src.transform)
            scl = scl_src.read(
                1,
                window=scl_win,
                out_shape=(height, width),
                resampling=Resampling.nearest,
                boundless=True,
                fill_value=0,
            ).astype(np.uint8)
        with rasterio.open(
            out_scl,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="uint8",
            crs=crs,
            transform=out_transform,
            compress="deflate",
        ) as dst:
            dst.write(scl, 1)


def fetch_copernicus_pairs(
    raw_dir: Path,
    pairs: list[dict[str, Any]] = DEFAULT_COPERNICUS_PAIRS,
    force: bool = False,
) -> list[Path]:
    """Download 2 real before/after Sentinel-2 L2A fire pairs into data/raw/copernicus/."""
    base_dir = raw_dir / "copernicus"
    base_dir.mkdir(parents=True, exist_ok=True)
    ready_dirs: list[Path] = []

    for pair in pairs:
        name = str(pair["name"])
        pair_dir = base_dir / name
        before_tif = pair_dir / "before.tif"
        after_tif = pair_dir / "after.tif"
        before_scl = pair_dir / "before_scl.tif"
        after_scl = pair_dir / "after_scl.tif"

        if before_tif.exists() and after_tif.exists() and not force:
            print(f"[fetch] Skip existing Copernicus pair: {pair_dir}")
            ready_dirs.append(pair_dir)
            continue

        bbox = list(pair["bbox"])
        max_cloud = float(pair.get("max_cloud_cover", 15))
        print(f"[fetch] Fetching Sentinel-2 L2A pair '{name}' (bbox={bbox})")
        try:
            before_item = _search_stac_item(bbox, str(pair["before_range"]), max_cloud)
            after_item = _search_stac_item(bbox, str(pair["after_range"]), max_cloud)
            _download_s2_crop(before_item, bbox, before_tif, before_scl)
            _download_s2_crop(after_item, bbox, after_tif, after_scl)
            meta = {
                "name": name,
                "bbox": bbox,
                "before_id": before_item.get("id"),
                "before_datetime": before_item.get("properties", {}).get("datetime"),
                "after_id": after_item.get("id"),
                "after_datetime": after_item.get("properties", {}).get("datetime"),
            }
            (pair_dir / "metadata.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
            print(f"[fetch] Saved Sentinel-2 L2A pair '{name}' -> {pair_dir}")
            ready_dirs.append(pair_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"[fetch] WARNING: failed to fetch Sentinel-2 pair '{name}': {exc}")

    return ready_dirs


def run_fetch(
    raw_dir: str | Path = "data/raw",
    only: str = "all",
    force: bool = False,
    params_path: str | Path = "params.yaml",
) -> dict[str, Any]:
    """Run data ingestion stages and write a lightweight fetch summary JSON."""
    cfg = load_fetch_params(params_path)
    root = Path(raw_dir or cfg["raw_dir"])
    root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"raw_dir": root.as_posix()}

    if only in ("all", "levir"):
        shards = fetch_levir_cdplus(
            raw_dir=root,
            shards=cfg["levir_shards"],
            repo=str(cfg["levir_repo"]),
            force=force,
        )
        summary["levir_shards"] = [p.as_posix() for p in shards]

    if only in ("all", "burn2scar"):
        extracted = fetch_burn2scar(
            raw_dir=root,
            url=str(cfg["burn2scar_url"]),
            force=force,
        )
        summary["burn2scar_dir"] = extracted.as_posix()

    if only in ("all", "copernicus"):
        pairs = fetch_copernicus_pairs(
            raw_dir=root,
            pairs=list(cfg["copernicus_pairs"]),
            force=force,
        )
        summary["copernicus_pairs"] = [p.as_posix() for p in pairs]

    marker = root / "fetch_summary.json"
    marker.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch compact satellite dataset slices."
    )
    parser.add_argument(
        "--raw-dir", default="data/raw", help="Target directory for raw data"
    )
    parser.add_argument(
        "--only",
        choices=("all", "levir", "burn2scar", "copernicus"),
        default="all",
        help="Fetch only a specific dataset subset",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download existing files"
    )
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    run_fetch(
        raw_dir=args.raw_dir, only=args.only, force=args.force, params_path=args.params
    )


if __name__ == "__main__":
    main()
