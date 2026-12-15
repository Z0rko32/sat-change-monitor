import type { ChangeReport } from "../types";

interface ReportPanelProps {
  report: ChangeReport | null;
}

export function ReportPanel({ report }: ReportPanelProps) {
  const items: Array<[string, string | number]> = report
    ? [
        ["Полигонов", report.polygons_count],
        ["Площадь (м²)", report.changed_area_m2],
        ["Площадь (га)", report.changed_area_ha],
        ["Доля (%)", `${report.changed_ratio_pct}%`],
        ["Всего (м²)", report.total_area_m2],
        ["Облачность", `${report.cloud_pct}%`],
        ["CRS площади", report.crs_area],
        ["Режим", report.mode],
      ]
    : [
        ["Полигонов", "—"],
        ["Площадь (м²)", "—"],
        ["Площадь (га)", "—"],
        ["Доля (%)", "—"],
      ];

  if (report?.mean_dnbr !== null && report?.mean_dnbr !== undefined) {
    items.push(["mean dNBR", report.mean_dnbr]);
  }
  if (report?.mean_ndvi_diff !== null && report?.mean_ndvi_diff !== undefined) {
    items.push(["mean dNDVI", report.mean_ndvi_diff]);
  }
  if (report?.mean_ndbi_diff !== null && report?.mean_ndbi_diff !== undefined) {
    items.push(["mean dNDBI", report.mean_ndbi_diff]);
  }

  return (
    <section className="bg-slate-900/60 border border-slate-700 rounded-xl p-3 flex flex-col gap-2.5">
      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
        Отчёт (ChangeReport)
      </div>
      <div id="reportMetrics" className="grid grid-cols-2 gap-2">
        {items.map(([label, val]) => (
          <div
            key={label}
            className="bg-slate-950 border border-slate-700/80 rounded-md p-2"
          >
            <div className="text-[11px] text-slate-400">{label}</div>
            <div className="text-[15px] font-bold mt-0.5 text-slate-100 break-words">
              {val}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
