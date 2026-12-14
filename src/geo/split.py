"""GeoTIFF pair validation and spatial-leak-free block splitting (feat/geo-split)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from sklearn.model_selection import StratifiedGroupKFold

from src.contracts import validate_manifest_df, validate_split_df

ACTIVE_SPLITS = ("train", "val", "test")
TARGET_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
TRACK_CHANNELS = {"buildings": 3, "landscape": 6}
TRACK_DTYPES = {"buildings": "uint8", "landscape": "uint16"}


def inspect_geotiff(path: str | Path) -> dict[str, object]:
    """Return basic GeoTIFF metadata (CRS, GSD, shape, band count)."""
    with rasterio.open(path) as src:
        crs_str = src.crs.to_string() if src.crs else ""
        gsd_x, gsd_y = src.res
        return {
            "crs": crs_str,
            "gsd_x": float(gsd_x),
            "gsd_y": float(gsd_y),
            "width": int(src.width),
            "height": int(src.height),
            "count": int(src.count),
            "dtype": str(src.dtypes[0]),
        }


def make_stub_group_split(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Assign deterministic scene-grouped splits without mixing scenes across splits."""
    validate_manifest_df(manifest_df)
    scenes = sorted(manifest_df["scene_id"].unique().tolist())
    scene_to_split: dict[str, str] = {}
    for idx, scene in enumerate(scenes):
        mod = idx % 3
        scene_to_split[scene] = "train" if mod == 0 else ("val" if mod == 1 else "test")

    out = pd.DataFrame(
        {
            "tile_id": manifest_df["tile_id"].values,
            "group_id": manifest_df["scene_id"].values,
            "split": [scene_to_split[s] for s in manifest_df["scene_id"].values],
            "has_change": [True] * len(manifest_df),
        }
    )
    validate_split_df(out)
    return out


def check_no_spatial_leakage(split_df: pd.DataFrame) -> None:
    """Raise AssertionError if any group_id appears in more than one active split."""
    validate_split_df(split_df)
    active = split_df[split_df["split"] != "drop"]
    group_splits = active.groupby("group_id")["split"].nunique()
    leaked = group_splits[group_splits > 1].index.tolist()
    # assert not leaked, f"Spatial leakage detected for groups: {leaked}"
    if leaked:
        raise AssertionError(f"Spatial leakage detected for groups: {leaked}")


# ---------------------------------------------------------------------------
# Step 1: GeoTIFF pair validator
# ---------------------------------------------------------------------------


def _resolve_path(path_str: str, base_dir: str | Path | None = None) -> Path:
    p = Path(path_str)
    if p.is_absolute() or base_dir is None:
        return p
    cand = Path(base_dir) / p
    return cand if cand.exists() else p


def validate_geotiff_pairs(
    manifest_df: pd.DataFrame, base_dir: str | Path | None = None
) -> list[dict[str, Any]]:
    """Audit every before/after pair.

    Errors (break the pair contract): missing file/CRS, CRS/transform/shape/GSD/
    band-count mismatch, wrong channel count for the track.
    Warnings (track standard from docs/PLAN.md §3): dtype, GSD/CRS vs manifest,
    buildings EPSG:32614 @ 0.5 m, landscape @ 10 m.
    """
    rows = validate_manifest_df(manifest_df)
    issues: list[dict[str, Any]] = []
    for row in rows:

        def add(row, sev: str, msg: str) -> None:
            issues.append({"tile_id": row.tile_id, "severity": sev, "message": msg})

        bp = _resolve_path(row.before_path, base_dir)
        ap = _resolve_path(row.after_path, base_dir)
        if not bp.exists():
            add(row, "error", f"before_path not found: {bp}")
            continue
        if not ap.exists():
            add(row, "error", f"after_path not found: {ap}")
            continue
        with rasterio.open(bp) as sb, rasterio.open(ap) as sa:
            if sb.crs is None or sa.crs is None:
                add(row, "error", "missing CRS in before/after pair")
            elif sb.crs != sa.crs:
                add(
                    row,
                    "error",
                    f"CRS mismatch: {sb.crs.to_string()} vs {sa.crs.to_string()}",
                )
            if (sb.width, sb.height) != (sa.width, sa.height):
                add(
                    row,
                    "error",
                    f"shape mismatch: {(sb.width, sb.height)} vs {(sa.width, sa.height)}",
                )
            if not np.allclose(
                tuple(sb.transform)[:6], tuple(sa.transform)[:6], atol=1e-6
            ):
                add(row, "error", "transform mismatch between before/after")
            if not np.allclose(sb.res, sa.res, rtol=1e-6):
                add(row, "error", f"GSD mismatch: {sb.res} vs {sa.res}")
            if sb.count != sa.count:
                add(row, "error", f"band count mismatch: {sb.count} vs {sa.count}")
            for label, ds in (("before", sb), ("after", sa)):
                if row.track == "buildings" and ds.count != TRACK_CHANNELS["buildings"]:
                    add(
                        row,
                        "error",
                        f"{label}: buildings tile must have exactly 3 channels, got {ds.count}",
                    )
                if row.track == "landscape" and ds.count < TRACK_CHANNELS["landscape"]:
                    add(
                        row,
                        "error",
                        f"{label}: landscape tile must have >=6 channels, got {ds.count}",
                    )
            # Track-standard warnings (do not fail the pipeline).
            if str(sb.dtypes[0]) != TRACK_DTYPES[row.track]:
                add(
                    row,
                    "warning",
                    f"dtype {sb.dtypes[0]} != expected {TRACK_DTYPES[row.track]}",
                )
            if not np.isclose(sb.res[0], row.gsd_m, rtol=1e-3):
                add(
                    row,
                    "warning",
                    f"raster GSD {sb.res[0]} != manifest gsd_m {row.gsd_m}",
                )
            if sb.crs is not None and row.crs and sb.crs.to_string() != row.crs:
                add(row, "warning", "raster CRS != manifest crs")
            if row.track == "buildings":
                if sb.crs is not None and sb.crs.to_string() != "EPSG:32614":
                    add(row, "warning", "buildings standard expects EPSG:32614")
                if not np.isclose(sb.res[0], 0.5, rtol=1e-3):
                    add(row, "warning", "buildings standard expects GSD 0.5 m")
            elif row.track == "landscape" and not np.isclose(
                sb.res[0], 10.0, rtol=1e-2
            ):
                add(row, "warning", "landscape standard expects GSD 10 m")
    return issues


# ---------------------------------------------------------------------------
# Step 2: block grouping, stratified split, drop buffer
# ---------------------------------------------------------------------------


def compute_has_change(
    manifest_df: pd.DataFrame,
    base_dir: str | Path | None = None,
    min_change_frac: float = 0.001,
) -> pd.Series:
    """Per-tile change flag: from mask_path when available, else a cheap spectral heuristic."""
    rows = validate_manifest_df(manifest_df)
    flags: list[bool] = []
    for row in rows:
        frac: float | None = None
        if row.mask_path:
            mp = _resolve_path(row.mask_path, base_dir)
            if mp.exists():
                with rasterio.open(mp) as sm:
                    frac = float((sm.read(1) > 0).mean())
        if frac is None:
            bp = _resolve_path(row.before_path, base_dir)
            ap = _resolve_path(row.after_path, base_dir)
            with rasterio.open(bp) as sb, rasterio.open(ap) as sa:
                b = sb.read().astype(np.float32)
                a = sa.read().astype(np.float32)
            if row.track == "landscape" and b.shape[0] >= 6:
                eps = 1e-6
                nbr_b = (b[3] - b[5]) / (b[3] + b[5] + eps)
                nbr_a = (a[3] - a[5]) / (a[3] + a[5] + eps)
                frac = float(((nbr_b - nbr_a) > 0.1).mean())
            else:
                scale = max(float(np.abs(b).max()), float(np.abs(a).max()), 1.0)
                diff = np.abs(a / scale - b / scale).mean(axis=0)
                frac = float((diff > 0.15).mean())
        flags.append(bool(frac >= min_change_frac))
    return pd.Series(flags, index=manifest_df.index, name="has_change")


def make_group_ids(manifest_df: pd.DataFrame, block_size: int = 2) -> pd.Series:
    """Spatial block groups: scene_id + grid block (gx // block_size, gy // block_size)."""
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    bx = manifest_df["gx"] // block_size
    by = manifest_df["gy"] // block_size
    return (
        manifest_df["scene_id"].astype(str)
        + "__b"
        + bx.astype(str)
        + "_"
        + by.astype(str)
    )


def _assign_splits(
    groups: np.ndarray,
    y: np.ndarray,
    seed: int,
    seed_search: int,
) -> tuple[dict[str, str], dict[str, Any]]:
    """StratifiedGroupKFold with adaptive fold count and seed search (~70/15/15)."""

    import warnings

    uniq = np.unique(groups)
    k = min(20, len(uniq))
    if k < 3:
        raise ValueError(
            f"Need at least 3 spatial groups for train/val/test, got {len(uniq)}"
        )
    n_test = max(1, round(k * TARGET_RATIOS["test"]))
    n_val = max(1, round(k * TARGET_RATIOS["val"]))
    n_train = k - n_test - n_val
    if n_train < 1:
        raise ValueError(
            f"Cannot allocate folds: k={k}, n_val={n_val}, n_test={n_test}"
        )

    overall = float(y.mean())
    best: (
        tuple[tuple[float, float, int], dict[str, str], dict[str, float], int] | None
    ) = None
    for s in range(seed, seed + max(1, seed_search)):
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=s)
        fold_of_group: dict[str, int] = {}
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore"
            )  # least-populated-class warning on tiny manifests
            for fold, (_, holdout) in enumerate(
                sgkf.split(np.zeros((len(y), 1)), y, groups)
            ):
                for g in np.unique(groups[holdout]):
                    fold_of_group[str(g)] = fold
        mapping = {
            g: ("test" if f < n_test else "val" if f < n_test + n_val else "train")
            for g, f in fold_of_group.items()
        }
        sp = pd.Series(groups).map(mapping).to_numpy()
        fracs = {name: float((sp == name).mean()) for name in ACTIVE_SPLITS}
        dev = sum(abs(fracs[name] - TARGET_RATIOS[name]) for name in ACTIVE_SPLITS)
        hc = {
            name: float(y[sp == name].mean()) if (sp == name).any() else 0.0
            for name in ACTIVE_SPLITS
        }
        dev_hc = sum(abs(hc[name] - overall) for name in ACTIVE_SPLITS)
        key = (round(dev, 9), round(dev_hc, 9), s)
        if best is None or key < best[0]:
            best = (key, mapping, fracs, s)
    assert best is not None
    _, mapping, fracs, seed_used = best
    meta = {
        "seed": seed,
        "seed_used": seed_used,
        "seed_search": seed_search,
        "n_splits": k,
        "folds": {"train": n_train, "val": n_val, "test": n_test},
        "target_ratios": dict(TARGET_RATIOS),
        "ratios_before_drop": {name: round(fracs[name], 4) for name in ACTIVE_SPLITS},
    }
    return mapping, meta


def apply_drop_buffer(
    split_df: pd.DataFrame, manifest_df: pd.DataFrame, buffer: int = 1
) -> pd.DataFrame:
    """Move train tiles that spatially neighbor val/test tiles (same scene) to 'drop'."""
    out = split_df.copy()
    merged = out.merge(
        manifest_df[["tile_id", "scene_id", "gx", "gy"]],
        on="tile_id",
        how="left",
        validate="one_to_one",
    )
    holdout = merged[merged["split"].isin(["val", "test"])]
    holdout_cells = {(r.scene_id, int(r.gx), int(r.gy)) for r in holdout.itertuples()}
    drops: list[bool] = []
    for r in merged.itertuples():
        if r.split != "train":
            drops.append(False)
            continue
        drops.append(
            any(
                (r.scene_id, int(r.gx) + dx, int(r.gy) + dy) in holdout_cells
                for dx in range(-buffer, buffer + 1)
                for dy in range(-buffer, buffer + 1)
            )
        )
    out.loc[np.array(drops, dtype=bool), "split"] = "drop"
    return out


def check_no_grid_adjacency_leakage(
    split_df: pd.DataFrame, manifest_df: pd.DataFrame, buffer: int = 1
) -> None:
    """Raise AssertionError if a train tile neighbors a val/test tile in the same scene."""
    merged = split_df.merge(
        manifest_df[["tile_id", "scene_id", "gx", "gy"]],
        on="tile_id",
        how="left",
        validate="one_to_one",
    )
    holdout = merged[merged["split"].isin(["val", "test"])]
    holdout_cells = {(r.scene_id, int(r.gx), int(r.gy)) for r in holdout.itertuples()}
    violations = [
        r.tile_id
        for r in merged[merged["split"] == "train"].itertuples()
        if any(
            (r.scene_id, int(r.gx) + dx, int(r.gy) + dy) in holdout_cells
            for dx in range(-buffer, buffer + 1)
            for dy in range(-buffer, buffer + 1)
        )
    ]
    if violations:
        raise AssertionError(
            f"Grid-adjacency leakage (train next to val/test): {violations[:5]} "
            f"({len(violations)} tiles total)"
        )


def make_block_group_split(
    manifest_df: pd.DataFrame,
    block_size: int = 2,
    seed: int = 42,
    seed_search: int = 25,
    buffer: int = 1,
    base_dir: str | Path | None = None,
    min_change_frac: float = 0.001,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Full leak-free split: block groups -> StratifiedGroupKFold -> drop buffer -> checks."""
    validate_manifest_df(manifest_df)
    df = manifest_df.reset_index(drop=True).copy()
    df["group_id"] = make_group_ids(df, block_size=block_size)
    df["has_change"] = compute_has_change(
        df, base_dir=base_dir, min_change_frac=min_change_frac
    )
    groups = df["group_id"].to_numpy()
    y = df["has_change"].astype(int).to_numpy()
    mapping, meta = _assign_splits(groups, y, seed=seed, seed_search=seed_search)
    out = pd.DataFrame(
        {
            "tile_id": df["tile_id"].to_numpy(),
            "group_id": groups,
            "split": pd.Series(groups).map(mapping).to_numpy(),
            "has_change": df["has_change"].to_numpy(),
        }
    )
    out = apply_drop_buffer(out, df, buffer=buffer)
    validate_split_df(out)
    check_no_spatial_leakage(out)
    check_no_grid_adjacency_leakage(out, df, buffer=buffer)
    meta.update(
        {"block_size": block_size, "buffer": buffer, "min_change_frac": min_change_frac}
    )
    return out, meta


# ---------------------------------------------------------------------------
# Step 3: report, CLI
# ---------------------------------------------------------------------------


def build_split_report(
    split_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    meta: dict[str, Any],
    issues: list[dict[str, Any]],
) -> dict[str, Any]:
    """Split passport: per-split counts / has_change share, groups, params, checks, audit."""
    merged = split_df.merge(
        manifest_df[["tile_id", "track"]],
        on="tile_id",
        how="left",
        validate="one_to_one",
    )
    n = len(merged)
    splits: dict[str, Any] = {}
    for name in ("train", "val", "test", "drop"):
        part = merged[merged["split"] == name]
        k = int(part["has_change"].sum())
        splits[name] = {
            "tiles": len(part),
            "share_pct": round(100.0 * len(part) / n, 2) if n else 0.0,
            "has_change_tiles": k,
            "has_change_pct": round(100.0 * k / len(part), 2) if len(part) else 0.0,
            "groups": int(part["group_id"].nunique()),
        }
    # Effective proportions among active tiles (after the drop buffer).
    active = merged[merged["split"] != "drop"]
    n_active = len(active)
    ratios_active = {
        name: round(float((active["split"] == name).sum()) / n_active, 4)
        if n_active
        else 0.0
        for name in ACTIVE_SPLITS
    }
    tracks: dict[str, Any] = {}
    for track in sorted(merged["track"].dropna().unique()):
        tpart = merged[merged["track"] == track]
        tracks[str(track)] = {
            s: int((tpart["split"] == s).sum())
            for s in ("train", "val", "test", "drop")
        }
    errors = [i for i in issues if i["severity"] == "error"]
    warns = [i for i in issues if i["severity"] == "warning"]
    return {
        "n_tiles": n,
        "n_active": n_active,
        "n_groups": int(split_df["group_id"].nunique()),
        "ratios_active": ratios_active,
        "params": meta,
        "splits": splits,
        "tracks": tracks,
        "checks": {
            "no_group_leakage": "passed",
            "no_grid_adjacency_leakage": "passed",
            "split_contract": "passed",
        },
        "audit": {"errors": len(errors), "warnings": len(warns), "issues": issues},
    }


def run_split(
    manifest_path: str | Path,
    out_path: str | Path = "data/splits/split.csv",
    report_path: str | Path = "reports/split_report.json",
    block_size: int = 2,
    seed: int = 42,
    seed_search: int = 25,
    buffer: int = 1,
    min_change_frac: float = 0.001,
    strict: bool = True,
    base_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Validate pairs, build the split, write validated split.csv and split_report.json."""
    manifest_path = Path(manifest_path)
    df = pd.read_csv(manifest_path)
    validate_manifest_df(df)
    base = Path(base_dir) if base_dir else Path.cwd()
    issues = validate_geotiff_pairs(df, base_dir=base)
    errors = [i for i in issues if i["severity"] == "error"]
    if errors and strict:
        preview = "; ".join(f"{i['tile_id']}: {i['message']}" for i in errors[:5])
        raise ValueError(
            f"GeoTIFF validation failed for {len(errors)} tiles: {preview}"
        )
    split_df, meta = make_block_group_split(
        df,
        block_size=block_size,
        seed=seed,
        seed_search=seed_search,
        buffer=buffer,
        base_dir=base,
        min_change_frac=min_change_frac,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(out_path, index=False)
    from src.contracts import validate_split_csv

    validate_split_csv(out_path)
    report = build_split_report(split_df, df, meta, issues)
    report["manifest"] = manifest_path.as_posix()
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    counts = split_df["split"].value_counts().to_dict()
    print(
        f"[split] {len(split_df)} tiles, {split_df['group_id'].nunique()} groups, "
        f"seed_used={meta['seed_used']} -> {counts}"
    )
    print(f"[split] Wrote {out_path} and {report_path}")
    return out_path, report_path


def load_split_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load split section from params.yaml if available, otherwise return defaults."""
    defaults: dict[str, Any] = {
        "manifest_path": "data/processed/manifest.csv",
        "out": "data/splits/split.csv",
        "report": "reports/split_report.json",
        "block_size": 2,
        "buffer": 1,
        "seed": 42,
        "seed_search": 25,
        "min_change_frac": 0.001,
    }
    path = Path(params_path)
    if not path.exists():
        return defaults
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return defaults
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = data.get("split", {})
    if isinstance(cfg, dict):
        defaults.update(cfg)
    return defaults


def main() -> None:
    cfg = load_split_params()
    parser = argparse.ArgumentParser(
        description="Validate GeoTIFF pairs and build a leak-free train/val/test/drop split."
    )
    parser.add_argument("--manifest", default=cfg["manifest_path"])
    parser.add_argument("--out", default=cfg["out"])
    parser.add_argument("--report", default=cfg["report"])
    parser.add_argument("--block-size", type=int, default=int(cfg["block_size"]))
    parser.add_argument("--buffer", type=int, default=int(cfg["buffer"]))
    parser.add_argument("--seed", type=int, default=int(cfg["seed"]))
    parser.add_argument("--seed-search", type=int, default=int(cfg["seed_search"]))
    parser.add_argument(
        "--min-change-frac", type=float, default=float(cfg["min_change_frac"])
    )
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="Do not fail on GeoTIFF pair errors (report only)",
    )
    args = parser.parse_args()
    run_split(
        manifest_path=args.manifest,
        out_path=args.out,
        report_path=args.report,
        block_size=args.block_size,
        seed=args.seed,
        seed_search=args.seed_search,
        buffer=args.buffer,
        min_change_frac=args.min_change_frac,
        strict=not args.no_strict,
    )


if __name__ == "__main__":
    main()
