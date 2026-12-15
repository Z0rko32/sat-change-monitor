export type TrackMode = "buildings" | "landscape";

export type BoundsWgs84 = [[number, number], [number, number]];

export interface HealthResponse {
  status: string;
  service: string;
  model_backend: "unet" | "dummy";
  default_threshold: number;
  default_thresholds?: Record<TrackMode, number>;
}

export interface CaseItem {
  case_id: string;
  track: TrackMode;
  scene_id: string;
  crs: string;
  gsd_m: number;
  cloud_pct: number;
  bounds_wgs84: BoundsWgs84 | null;
}

export interface ChangeReport {
  case_id: string;
  mode: TrackMode;
  crs_area: string;
  threshold: number;
  polygons_count: number;
  changed_area_m2: number;
  changed_area_ha: number;
  total_area_m2: number;
  changed_ratio_pct: number;
  cloud_pct: number;
  mean_ndvi_diff: number | null;
  mean_dnbr: number | null;
  mean_ndbi_diff: number | null;
  extra: Record<string, unknown>;
}

export interface GeoJsonFeatureCollection {
  type: "FeatureCollection";
  features: Array<{
    type: "Feature";
    properties?: {
      case_id?: string;
      mode?: TrackMode;
      area_m2?: number;
      area_ha?: number;
      [key: string]: unknown;
    };
    geometry: {
      type: string;
      coordinates: unknown;
    };
  }>;
}

export interface AnalyzeRequestPayload {
  case_id: string;
  mode?: TrackMode;
  threshold?: number;
}

export interface AnalyzeResponse {
  report: ChangeReport;
  geojson: GeoJsonFeatureCollection;
  bounds_wgs84: BoundsWgs84;
}
