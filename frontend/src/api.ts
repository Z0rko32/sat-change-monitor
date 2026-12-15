import type {
  AnalyzeRequestPayload,
  AnalyzeResponse,
  CaseItem,
  HealthResponse,
} from "./types";

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch("/health");
  if (!resp.ok) {
    throw new Error(`Ошибка /health (${resp.status})`);
  }
  return (await resp.json()) as HealthResponse;
}

export async function fetchCases(): Promise<CaseItem[]> {
  const resp = await fetch("/cases");
  if (!resp.ok) {
    throw new Error(`Ошибка /cases (${resp.status})`);
  }
  const data = (await resp.json()) as { cases?: CaseItem[] };
  return data.cases ?? [];
}

export async function analyzeCase(
  payload: AnalyzeRequestPayload,
): Promise<AnalyzeResponse> {
  const resp = await fetch("/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    let detail = `Ошибка анализа (${resp.status})`;
    try {
      const err = (await resp.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // Ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await resp.json()) as AnalyzeResponse;
}

export function caseImageUrl(
  caseId: string,
  stage: "before" | "after",
  cacheBuster: number,
): string {
  return `/cases/${encodeURIComponent(caseId)}/image/${stage}?t=${cacheBuster}`;
}
