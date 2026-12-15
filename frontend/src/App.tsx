import { useCallback, useEffect, useMemo, useState } from "react";
import { analyzeCase, fetchCases, fetchHealth } from "./api";
import { ControlPanel } from "./components/ControlPanel";
import { MapView } from "./components/MapView";
import { ReportPanel } from "./components/ReportPanel";
import type {
  BoundsWgs84,
  CaseItem,
  ChangeReport,
  GeoJsonFeatureCollection,
  TrackMode,
} from "./types";

export default function App() {
  const [cases, setCases] = useState<CaseItem[]>([]);
  const [selectedCaseId, setSelectedCaseId] = useState<string>("");
  const [modeOverride, setModeOverride] = useState<TrackMode | "">("");
  const [autoThreshold, setAutoThreshold] = useState<boolean>(true);
  const [defaultThresholds, setDefaultThresholds] = useState<
    Record<TrackMode, number>
  >({
    buildings: 0.6,
    landscape: 0.25,
  });
  const [manualThreshold, setManualThreshold] = useState<number>(0.6);
  const [modelBackend, setModelBackend] = useState<"unet" | "dummy" | null>(
    null,
  );

  const [showBefore, setShowBefore] = useState<boolean>(true);
  const [showAfter, setShowAfter] = useState<boolean>(true);
  const [afterOpacity, setAfterOpacity] = useState<number>(1.0);
  const [showGeojson, setShowGeojson] = useState<boolean>(true);

  const [loading, setLoading] = useState<boolean>(false);
  const [statusText, setStatusText] = useState<string>(
    "Загрузка списка кейсов...",
  );
  const [report, setReport] = useState<ChangeReport | null>(null);
  const [geojson, setGeojson] = useState<GeoJsonFeatureCollection | null>(null);
  const [boundsOverride, setBoundsOverride] = useState<BoundsWgs84 | null>(
    null,
  );

  const selectedCase = useMemo(
    () => cases.find((c) => c.case_id === selectedCaseId) ?? null,
    [cases, selectedCaseId],
  );

  const effectiveMode: TrackMode = useMemo(() => {
    if (modeOverride) return modeOverride;
    return selectedCase?.track ?? "buildings";
  }, [modeOverride, selectedCase]);

  const displayedThreshold = autoThreshold
    ? (defaultThresholds[effectiveMode] ?? 0.5)
    : manualThreshold;

  const runAnalyze = useCallback(
    async (
      targetCaseId: string,
      opts?: {
        mode?: TrackMode | "";
        isAuto?: boolean;
        thr?: number;
      },
    ) => {
      if (!targetCaseId) return;
      const effMode = opts?.mode !== undefined ? opts.mode : modeOverride;
      const isAuto = opts?.isAuto !== undefined ? opts.isAuto : autoThreshold;
      const thr = opts?.thr !== undefined ? opts.thr : manualThreshold;

      setLoading(true);
      setStatusText(`Выполняется анализ ${targetCaseId}...`);
      try {
        const data = await analyzeCase({
          case_id: targetCaseId,
          ...(effMode ? { mode: effMode } : {}),
          ...(!isAuto ? { threshold: thr } : {}),
        });
        setReport(data.report);
        setGeojson(data.geojson);
        setBoundsOverride(data.bounds_wgs84);
        setStatusText(
          `Готово: найдено полигонов — ${data.report.polygons_count}`,
        );
      } catch (err) {
        const message = err instanceof Error ? err.message : "Ошибка анализа";
        setStatusText(`Ошибка: ${message}`);
      } finally {
        setLoading(false);
      }
    },
    [modeOverride, autoThreshold, manualThreshold],
  );

  // Initial load: /health + /cases + first analysis
  useEffect(() => {
    let cancelled = false;

    async function init() {
      try {
        const health = await fetchHealth();
        if (!cancelled) {
          setModelBackend(health.model_backend);
          if (health.default_thresholds) {
            setDefaultThresholds((prev) => ({
              ...prev,
              ...health.default_thresholds,
            }));
            setManualThreshold(health.default_thresholds.buildings ?? 0.6);
          } else if (typeof health.default_threshold === "number") {
            setDefaultThresholds((prev) => ({
              ...prev,
              buildings: health.default_threshold,
            }));
            setManualThreshold(health.default_threshold);
          }
        }
      } catch {
        // Non-fatal if /health fails transiently
      }

      try {
        const list = await fetchCases();
        if (cancelled) return;
        setCases(list);
        if (list.length === 0) {
          setStatusText("Демо-кейсы не найдены.");
          return;
        }
        const firstId = list[0].case_id;
        setSelectedCaseId(firstId);
        await runAnalyze(firstId, { mode: "", isAuto: true });
      } catch (err) {
        if (!cancelled) {
          const message =
            err instanceof Error ? err.message : "Ошибка инициализации";
          setStatusText(`Ошибка инициализации: ${message}`);
        }
      }
    }

    void init();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSelectCase = (nextCaseId: string) => {
    setSelectedCaseId(nextCaseId);
    setGeojson(null);
    setBoundsOverride(null);
    void runAnalyze(nextCaseId);
  };

  const handleAutoThresholdChange = (enabled: boolean) => {
    setAutoThreshold(enabled);
    if (!enabled) {
      setManualThreshold(defaultThresholds[effectiveMode] ?? 0.5);
    }
  };

  return (
    <div className="min-h-screen md:h-screen flex flex-col md:flex-row md:overflow-hidden bg-slate-950 text-slate-100">
      <aside className="w-full md:w-[360px] md:min-w-[320px] bg-slate-900 border-b md:border-b-0 md:border-r border-slate-700 p-4 md:overflow-y-auto flex flex-col gap-3.5">
        <header className="flex items-start justify-between gap-2">
          <div>
            <h1 className="text-lg font-bold text-sky-400 leading-tight">
              Sat Change Monitor
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Мониторинг застройки и ландшафта «до / после»
            </p>
          </div>
          {modelBackend && (
            <span
              className={`shrink-0 text-[11px] font-semibold uppercase px-2 py-0.5 rounded-full border ${
                modelBackend === "unet"
                  ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
                  : "bg-amber-500/15 text-amber-300 border-amber-500/40"
              }`}
              title="Активный бэкенд модели из /health"
            >
              {modelBackend}
            </span>
          )}
        </header>

        <ControlPanel
          cases={cases}
          selectedCaseId={selectedCaseId}
          onSelectCase={handleSelectCase}
          modeOverride={modeOverride}
          onModeChange={setModeOverride}
          autoThreshold={autoThreshold}
          onAutoThresholdChange={handleAutoThresholdChange}
          threshold={displayedThreshold}
          onThresholdChange={setManualThreshold}
          loading={loading}
          statusText={statusText}
          onRunAnalyze={() => void runAnalyze(selectedCaseId)}
          showBefore={showBefore}
          onShowBeforeChange={setShowBefore}
          showAfter={showAfter}
          onShowAfterChange={setShowAfter}
          afterOpacity={afterOpacity}
          onAfterOpacityChange={setAfterOpacity}
          showGeojson={showGeojson}
          onShowGeojsonChange={setShowGeojson}
        />

        <ReportPanel report={report} />
      </aside>

      <MapView
        selectedCase={selectedCase}
        geojson={geojson}
        reportMode={report?.mode ?? null}
        boundsOverride={boundsOverride}
        showBefore={showBefore}
        showAfter={showAfter}
        afterOpacity={afterOpacity}
        showGeojson={showGeojson}
      />
    </div>
  );
}
