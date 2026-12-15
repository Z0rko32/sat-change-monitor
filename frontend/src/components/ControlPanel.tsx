import type { CaseItem, TrackMode } from "../types";

interface ControlPanelProps {
  cases: CaseItem[];
  selectedCaseId: string;
  onSelectCase: (caseId: string) => void;
  modeOverride: TrackMode | "";
  onModeChange: (mode: TrackMode | "") => void;
  autoThreshold: boolean;
  onAutoThresholdChange: (enabled: boolean) => void;
  threshold: number;
  onThresholdChange: (value: number) => void;
  loading: boolean;
  statusText: string;
  onRunAnalyze: () => void;
  showBefore: boolean;
  onShowBeforeChange: (v: boolean) => void;
  showAfter: boolean;
  onShowAfterChange: (v: boolean) => void;
  afterOpacity: number;
  onAfterOpacityChange: (v: number) => void;
  showGeojson: boolean;
  onShowGeojsonChange: (v: boolean) => void;
}

export function ControlPanel({
  cases,
  selectedCaseId,
  onSelectCase,
  modeOverride,
  onModeChange,
  autoThreshold,
  onAutoThresholdChange,
  threshold,
  onThresholdChange,
  loading,
  statusText,
  onRunAnalyze,
  showBefore,
  onShowBeforeChange,
  showAfter,
  onShowAfterChange,
  afterOpacity,
  onAfterOpacityChange,
  showGeojson,
  onShowGeojsonChange,
}: ControlPanelProps) {
  return (
    <>
      <section className="bg-slate-900/60 border border-slate-700 rounded-xl p-3 flex flex-col gap-2.5">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Демо-кейс и параметры
        </div>

        <label className="text-[13px] flex flex-col gap-1">
          <span>Сцена (кейс)</span>
          <select
            id="caseSelect"
            value={selectedCaseId}
            onChange={(e) => onSelectCase(e.target.value)}
            className="w-full bg-slate-950 text-slate-100 border border-slate-700 rounded-md px-2 py-2 text-[13px] focus:outline-none focus:border-sky-400"
          >
            {cases.map((c) => (
              <option key={c.case_id} value={c.case_id}>
                {c.case_id} [{c.track}, {c.gsd_m} м/px]
              </option>
            ))}
          </select>
        </label>

        <label className="text-[13px] flex flex-col gap-1">
          <span>Режим анализа</span>
          <select
            id="modeSelect"
            value={modeOverride}
            onChange={(e) => onModeChange(e.target.value as TrackMode | "")}
            className="w-full bg-slate-950 text-slate-100 border border-slate-700 rounded-md px-2 py-2 text-[13px] focus:outline-none focus:border-sky-400"
          >
            <option value="">Авто (из манифеста)</option>
            <option value="buildings">buildings (RGB, 0.5 м/px)</option>
            <option value="landscape">landscape (Sentinel-2, 10 м/px)</option>
          </select>
        </label>

        <label className="flex items-center gap-2 text-[13px] cursor-pointer select-none">
          <input
            id="autoThreshold"
            type="checkbox"
            checked={autoThreshold}
            onChange={(e) => onAutoThresholdChange(e.target.checked)}
            className="accent-sky-400"
          />
          <span>Авто-порог (по режиму)</span>
        </label>

        <label className="text-[13px] flex flex-col gap-1">
          <div className="flex justify-between items-center">
            <span>Порог вероятности</span>
            <strong id="thresholdVal" className="text-sky-300">
              {threshold.toFixed(2)}
              {autoThreshold ? " (авто)" : ""}
            </strong>
          </div>
          <input
            id="thresholdInput"
            type="range"
            min={0.05}
            max={0.95}
            step={0.05}
            value={threshold}
            disabled={autoThreshold}
            onChange={(e) => onThresholdChange(Number(e.target.value))}
            className="w-full accent-sky-400 disabled:opacity-50"
          />
        </label>

        <button
          id="analyzeBtn"
          type="button"
          disabled={loading || !selectedCaseId}
          onClick={onRunAnalyze}
          className="w-full bg-sky-400 hover:bg-sky-300 text-slate-950 font-bold text-sm rounded-lg py-2.5 px-3.5 transition disabled:opacity-60 disabled:cursor-wait"
        >
          {loading ? "Анализ..." : "Запустить анализ"}
        </button>

        <div id="statusText" className="text-xs text-slate-400">
          {statusText}
        </div>
      </section>

      <section className="bg-slate-900/60 border border-slate-700 rounded-xl p-3 flex flex-col gap-2.5">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Слои карты «До / После»
        </div>

        <label className="flex items-center gap-2 text-[13px] cursor-pointer select-none">
          <input
            id="toggleBefore"
            type="checkbox"
            checked={showBefore}
            onChange={(e) => onShowBeforeChange(e.target.checked)}
            className="accent-sky-400"
          />
          <span>Слой «До» (before)</span>
        </label>

        <label className="flex items-center gap-2 text-[13px] cursor-pointer select-none">
          <input
            id="toggleAfter"
            type="checkbox"
            checked={showAfter}
            onChange={(e) => onShowAfterChange(e.target.checked)}
            className="accent-sky-400"
          />
          <span>Слой «После» (after)</span>
        </label>

        <label className="text-[13px] flex flex-col gap-1">
          <div className="flex justify-between items-center">
            <span>Прозрачность «После»</span>
            <strong id="opacityVal" className="text-sky-300">
              {Math.round(afterOpacity * 100)}%
            </strong>
          </div>
          <input
            id="afterOpacity"
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={afterOpacity}
            onChange={(e) => onAfterOpacityChange(Number(e.target.value))}
            className="w-full accent-sky-400"
          />
        </label>

        <label className="flex items-center gap-2 text-[13px] cursor-pointer select-none">
          <input
            id="toggleGeojson"
            type="checkbox"
            checked={showGeojson}
            onChange={(e) => onShowGeojsonChange(e.target.checked)}
            className="accent-sky-400"
          />
          <span>Полигоны изменений (GeoJSON)</span>
        </label>
      </section>
    </>
  );
}
