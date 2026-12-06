"""Unified data contracts and validators shared across all 5 team branches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

TrackMode = Literal["buildings", "landscape"]
SplitName = Literal["train", "val", "test", "drop"]

MANIFEST_REQUIRED_COLUMNS = (
    "tile_id",
    "track",
    "scene_id",
    "before_path",
    "after_path",
    "mask_path",
    "gx",
    "gy",
    "crs",
    "gsd_m",
    "cloud_pct",
)

SPLIT_REQUIRED_COLUMNS = (
    "tile_id",
    "group_id",
    "split",
    "has_change",
)


class ManifestRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tile_id: str = Field(..., min_length=1)
    track: TrackMode
    scene_id: str = Field(..., min_length=1)
    before_path: str = Field(..., min_length=1)
    after_path: str = Field(..., min_length=1)
    mask_path: str = Field(default="")
    gx: int = Field(..., ge=0)
    gy: int = Field(..., ge=0)
    crs: str = Field(..., min_length=3)
    gsd_m: float = Field(..., gt=0)
    cloud_pct: float = Field(..., ge=0.0, le=100.0)


class SplitRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tile_id: str = Field(..., min_length=1)
    group_id: str = Field(..., min_length=1)
    split: SplitName
    has_change: bool


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: TrackMode = "buildings"
    architecture: str = "dummy"
    encoder: str = "none"
    in_channels: int = Field(default=6, ge=1)
    tile_size: int = Field(default=256, ge=32)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    normalization: Literal["uint8_div255", "s2_div10000", "minmax"] = "uint8_div255"
    weights_path: str | None = None


class ChangeReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    case_id: str = Field(..., min_length=1)
    mode: TrackMode
    crs_area: str = Field(..., min_length=3)
    threshold: float = Field(..., ge=0.0, le=1.0)
    polygons_count: int = Field(..., ge=0)
    changed_area_m2: float = Field(..., ge=0.0)
    changed_area_ha: float = Field(..., ge=0.0)
    total_area_m2: float = Field(..., gt=0.0)
    changed_ratio_pct: float = Field(..., ge=0.0, le=100.0)
    cloud_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    mean_ndvi_diff: float | None = None
    mean_dnbr: float | None = None
    mean_ndbi_diff: float | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("changed_area_ha")
    @classmethod
    def _check_ha_non_negative(cls, v: float) -> float:
        return round(v, 6)


def validate_manifest_df(df: pd.DataFrame) -> list[ManifestRow]:
    missing = [col for col in MANIFEST_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"manifest.csv missing required columns: {missing}")
    if df["tile_id"].duplicated().any():
        dups = df.loc[df["tile_id"].duplicated(), "tile_id"].tolist()[:5]
        raise ValueError(f"manifest.csv contains duplicate tile_id values: {dups}")

    rows: list[ManifestRow] = []
    for record in df.fillna({"mask_path": ""}).to_dict(orient="records"):
        rows.append(ManifestRow.model_validate(record))
    return rows


def validate_manifest_csv(path: str | Path) -> list[ManifestRow]:
    df = pd.read_csv(path)
    return validate_manifest_df(df)


def validate_split_df(df: pd.DataFrame) -> list[SplitRow]:
    missing = [col for col in SPLIT_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"split.csv missing required columns: {missing}")
    if df["tile_id"].duplicated().any():
        dups = df.loc[df["tile_id"].duplicated(), "tile_id"].tolist()[:5]
        raise ValueError(f"split.csv contains duplicate tile_id values: {dups}")

    rows: list[SplitRow] = []
    for record in df.to_dict(orient="records"):
        rows.append(SplitRow.model_validate(record))
    return rows


def validate_split_csv(path: str | Path) -> list[SplitRow]:
    df = pd.read_csv(path)
    return validate_split_df(df)


def load_model_config(path: str | Path) -> ModelConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ModelConfig.model_validate(data)


def save_report_json(report: ChangeReport, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return out
