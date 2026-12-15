import { useEffect, useRef } from "react";
import L from "leaflet";
import { caseImageUrl } from "../api";
import type {
  BoundsWgs84,
  CaseItem,
  GeoJsonFeatureCollection,
  TrackMode,
} from "../types";

interface MapViewProps {
  selectedCase: CaseItem | null;
  geojson: GeoJsonFeatureCollection | null;
  reportMode: TrackMode | null;
  boundsOverride: BoundsWgs84 | null;
  showBefore: boolean;
  showAfter: boolean;
  afterOpacity: number;
  showGeojson: boolean;
}

export function MapView({
  selectedCase,
  geojson,
  reportMode,
  boundsOverride,
  showBefore,
  showAfter,
  afterOpacity,
  showGeojson,
}: MapViewProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const beforeLayerRef = useRef<L.ImageOverlay | null>(null);
  const afterLayerRef = useRef<L.ImageOverlay | null>(null);
  const geojsonLayerRef = useRef<L.GeoJSON | null>(null);

  // Initialize Leaflet map once
  useEffect(() => {
    const el = containerRef.current;
    if (!el || mapRef.current) return;

    const map = L.map(el, { zoomControl: true }).setView([30.0, -97.0], 12);
    map.attributionControl.setPrefix(false);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 20,
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(map);

    mapRef.current = map;

    const handleResize = () => map.invalidateSize();
    window.addEventListener("resize", handleResize);

    const observer = new ResizeObserver(() => map.invalidateSize());
    observer.observe(el);

    return () => {
      window.removeEventListener("resize", handleResize);
      observer.disconnect();
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Load Before / After raster overlays whenever selectedCase changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    if (beforeLayerRef.current) {
      map.removeLayer(beforeLayerRef.current);
      beforeLayerRef.current = null;
    }
    if (afterLayerRef.current) {
      map.removeLayer(afterLayerRef.current);
      afterLayerRef.current = null;
    }

    if (!selectedCase?.bounds_wgs84) return;
    const bounds = selectedCase.bounds_wgs84;
    const ts = Date.now();

    const beforeOverlay = L.imageOverlay(
      caseImageUrl(selectedCase.case_id, "before", ts),
      bounds,
      { opacity: 1.0 },
    );
    const afterOverlay = L.imageOverlay(
      caseImageUrl(selectedCase.case_id, "after", ts),
      bounds,
      { opacity: afterOpacity },
    );

    beforeLayerRef.current = beforeOverlay;
    afterLayerRef.current = afterOverlay;

    if (showBefore) beforeOverlay.addTo(map);
    if (showAfter) afterOverlay.addTo(map);
    map.fitBounds(bounds, { padding: [30, 30] });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedCase?.case_id]);

  // Toggle Before layer visibility
  useEffect(() => {
    const map = mapRef.current;
    const layer = beforeLayerRef.current;
    if (!map || !layer) return;
    if (showBefore) {
      if (!map.hasLayer(layer)) layer.addTo(map);
    } else if (map.hasLayer(layer)) {
      map.removeLayer(layer);
    }
  }, [showBefore]);

  // Toggle After layer visibility and opacity
  useEffect(() => {
    const map = mapRef.current;
    const layer = afterLayerRef.current;
    if (!map || !layer) return;
    layer.setOpacity(afterOpacity);
    if (showAfter) {
      if (!map.hasLayer(layer)) layer.addTo(map);
    } else if (map.hasLayer(layer)) {
      map.removeLayer(layer);
    }
  }, [showAfter, afterOpacity]);

  // Render GeoJSON polygons overlay
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    if (geojsonLayerRef.current) {
      map.removeLayer(geojsonLayerRef.current);
      geojsonLayerRef.current = null;
    }

    if (!geojson) return;

    const layer = L.geoJSON(geojson as unknown as GeoJSON.GeoJsonObject, {
      style: {
        color: "#ef4444",
        weight: 2,
        fillColor: "#f97316",
        fillOpacity: 0.35,
      },
      onEachFeature: (feature, featLayer) => {
        const p = (feature.properties ?? {}) as Record<string, unknown>;
        const cid = String(p.case_id ?? selectedCase?.case_id ?? "");
        const mode = String(p.mode ?? reportMode ?? "");
        const areaM2 = p.area_m2 ?? "—";
        const areaHa = p.area_ha ?? "—";
        featLayer.bindPopup(
          `<strong>${cid}</strong><br/>` +
            `Режим: ${mode}<br/>` +
            `Площадь: ${areaM2} м² (${areaHa} га)`,
        );
      },
    });

    geojsonLayerRef.current = layer;
    if (showGeojson) layer.addTo(map);
    if (boundsOverride) {
      map.fitBounds(boundsOverride, { padding: [30, 30] });
    }
  }, [geojson, reportMode, boundsOverride, selectedCase?.case_id, showGeojson]);

  // Toggle GeoJSON visibility
  useEffect(() => {
    const map = mapRef.current;
    const layer = geojsonLayerRef.current;
    if (!map || !layer) return;
    if (showGeojson) {
      if (!map.hasLayer(layer)) layer.addTo(map);
    } else if (map.hasLayer(layer)) {
      map.removeLayer(layer);
    }
  }, [showGeojson]);

  return (
    <main className="relative flex-none w-full h-[55vh] min-h-[320px] md:flex-1 md:h-screen bg-[#0b1120]">
      <div ref={containerRef} id="map" className="w-full h-full" />
    </main>
  );
}
