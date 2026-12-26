import { useEffect, useState } from "react";
import { api, ApiError, type HistoryRow, type Monitoring as M } from "../api";
import { Refresh } from "../components/Icons";
import { LineChart } from "../components/ui";

function psiStatus(psi: number | null) {
  if (psi === null) return { text: "Needs ≥ 20 inspections", color: "var(--muted)" };
  if (psi > 0.25) return { text: "Significant drift — re-validate", color: "var(--fail)" };
  if (psi > 0.1) return { text: "Watch", color: "var(--refer)" };
  return { text: "Stable", color: "var(--pass)" };
}

export default function Monitoring() {
  const [m, setM] = useState<M | null>(null);
  const [h, setH] = useState<HistoryRow[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setError(null);
    Promise.all([api.monitoring(), api.history(500)])
      .then(([mm, hh]) => { setM(mm); setH([...hh].reverse()); })
      .catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  };
  useEffect(load, []);

  if (error) return <div className="card"><div className="note warn">{error}</div></div>;
  if (!m) return <div className="grid grid-4">{[0, 1, 2, 3].map((i) => <div key={i} className="card skeleton" style={{ height: 110 }} />)}</div>;

  const v = m.verdicts, total = m.n_inspections || 1;
  const st = psiStatus(m.score_psi_recent_vs_reference);
  const band = h.length ? ([h[h.length - 1].t_low, h[h.length - 1].t_high] as [number, number]) : undefined;

  return (
    <div className="grid" style={{ gap: 20 }}>
      <div className="row" style={{ justifyContent: "flex-end" }}>
        <button className="btn" onClick={load}><Refresh size={16} /> Refresh</button>
      </div>
      <div className="grid grid-4">
        <div className="card stat"><div className="label">Inspections</div><div className="value">{m.n_inspections}</div><div className="sub">model {m.model_version}</div></div>
        <div className="card stat"><div className="label">With reviewer feedback</div><div className="value">{m.with_feedback}</div><div className="sub">{((m.with_feedback / total) * 100).toFixed(0)}% of inspections</div></div>
        <div className="card stat"><div className="label">False accepts</div><div className="value" style={{ color: m.false_accepts ? "var(--fail)" : undefined }}>{m.false_accepts}</div><div className="sub">PASS later confirmed defective</div></div>
        <div className="card stat"><div className="label">False rejects</div><div className="value">{m.false_rejects}</div><div className="sub">FAIL later confirmed normal</div></div>
      </div>
      <div className="grid grid-4">
        <div className="card stat"><div className="label">Latency p50</div><div className="value">{m.latency_ms_p50 != null ? `${m.latency_ms_p50.toFixed(0)} ms` : "—"}</div></div>
        <div className="card stat"><div className="label">Latency p95</div><div className="value">{m.latency_ms_p95 != null ? `${m.latency_ms_p95.toFixed(0)} ms` : "—"}</div></div>
        <div className="card stat"><div className="label">Score drift (PSI)</div><div className="value">{m.score_psi_recent_vs_reference != null ? m.score_psi_recent_vs_reference.toFixed(3) : "—"}</div><div className="sub" style={{ color: st.color, fontWeight: 600 }}>{st.text}</div></div>
        <div className="card stat"><div className="label">Mean score recent / validation</div><div className="value">{(m.score_mean_recent ?? 0).toFixed(3)}</div><div className="sub">validation reference {m.score_mean_reference.toFixed(3)}</div></div>
      </div>

      <div className="card">
        <h2>Verdict distribution</h2>
        <div className="bar-stack" aria-label="verdict distribution">
          <div style={{ flex: v.PASS ?? 0, background: "var(--pass)" }} />
          <div style={{ flex: v.REFER ?? 0, background: "var(--refer)" }} />
          <div style={{ flex: v.FAIL ?? 0, background: "var(--fail)" }} />
        </div>
        <div className="legend">
          <span><i style={{ background: "var(--pass)" }} />PASS {v.PASS ?? 0}</span>
          <span><i style={{ background: "var(--refer)" }} />REFER {v.REFER ?? 0}</span>
          <span><i style={{ background: "var(--fail)" }} />FAIL {v.FAIL ?? 0}</span>
          <span>REFER resolved: {m.refer_resolved_defective} defective · {m.refer_resolved_normal} normal</span>
        </div>
      </div>

      <div className="grid grid-2">
        <div className="card"><h2>Calibrated score per inspection</h2><LineChart values={h.map((r) => r.score)} format={(x) => x.toFixed(2)} band={band} /><p className="small muted">Shaded: REFER band.</p></div>
        <div className="card"><h2>Processing time per inspection</h2><LineChart values={h.map((r) => r.latency_ms)} format={(x) => `${x.toFixed(0)} ms`} /></div>
      </div>
      <p className="small muted">{m.drift_rule}. False accept/reject counts only cover inspections a reviewer has confirmed.</p>
    </div>
  );
}
