// Typed client for the VisionGuard FastAPI service. All calls go to /api (proxied to the service).
const BASE = "/api";

export type Verdict = "PASS" | "FAIL" | "REFER";

export interface Health { status: string; model_version: string; products: string[] }

export interface ModelInfo {
  version: string; arch: string; family: string | null; seed: number | null; products: string[];
  raw_threshold: number; temperature: number; t_low: number; t_high: number;
  threshold_rule: string | null; refer_rule: string | null; sha256_model: string | null;
}

export interface Metrics { recall: number; false_reject_rate: number; precision: number; f1: number; auroc: number; pr_auc: number; cost_per_image: number }

export interface ModelEntry {
  version: string; name: string; family: string; description: string; arch: string; seed: number; source_run: string;
  heatmap: boolean; decision: string; params: number; params_trainable: number | null; size_mb: number;
  gflops_per_image: number; train_pflops: number; train_time_s: number; train_peak_gpu_mb: number; train_device: string;
  epochs: number | null; n_train: number; adversarial_training: boolean; gpu_ms_per_image: number | null; cpu_ms_per_image: number;
  val_pr_auc_mean: number; val_pr_auc_std: number; test: Metrics; test_pgd2: { recall: number; false_reject_rate: number } | null;
}

export interface ModelList { active: string; note: string; models: ModelEntry[] }

export interface Inspection {
  image_id: string; product: string; score: number; raw_score: number; verdict: Verdict; model_version: string;
  threshold: { t_low: number; t_high: number; raw_threshold: number; temperature: number };
  latency_ms: number; heatmap: string; heatmap_note: string; uncertainty_note: string;
}

export interface HistoryRow {
  image_id: string; image_sha256: string; product: string; model_version: string; t_low: number; t_high: number;
  score: number; verdict: Verdict; latency_ms: number; ts: string;
  reviewer_verdict: "defective" | "normal" | null; reviewer_id: string | null; feedback_ts: string | null;
}

export interface Monitoring {
  n_inspections: number; verdicts: Partial<Record<Verdict, number>>; with_feedback: number;
  false_accepts: number; false_rejects: number; refer_resolved_defective: number; refer_resolved_normal: number;
  latency_ms_p50: number | null; latency_ms_p95: number | null; score_mean_recent: number | null;
  score_mean_reference: number; score_psi_recent_vs_reference: number | null; drift_rule: string; model_version: string;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(BASE + path, init);
  } catch {
    throw new ApiError(0, "The inspection service is not reachable. Is the API running?");
  }
  if (!r.ok) {
    let detail = r.statusText;
    try { const j = await r.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* not JSON */ }
    throw new ApiError(r.status, detail || `HTTP ${r.status}`);
  }
  return r.json() as Promise<T>;
}

export const api = {
  health: () => call<Health>("/health"),
  model: (version?: string) => call<ModelInfo>(version ? `/model?version=${encodeURIComponent(version)}` : "/model"),
  models: () => call<ModelList>("/models"),
  history: (limit = 500) => call<HistoryRow[]>(`/history?limit=${limit}`),
  monitoring: () => call<Monitoring>("/monitoring"),
  predict: (file: File, product: string, imageId?: string, modelVersion?: string) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("product", product);
    if (imageId) fd.append("image_id", imageId);
    if (modelVersion) fd.append("model_version", modelVersion);
    return call<Inspection>("/predict", { method: "POST", body: fd });
  },
  feedback: (imageId: string, verdict: "defective" | "normal", note: string, token: string) =>
    call<{ ok: boolean; reviewer: string }>("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Reviewer-Token": token },
      body: JSON.stringify({ image_id: imageId, reviewer_verdict: verdict, note }),
    }),
  reportUrl: (imageId: string) => `${BASE}/report/${encodeURIComponent(imageId)}`,
};
