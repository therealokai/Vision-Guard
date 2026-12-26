import { useEffect, useMemo, useState } from "react";
import { api, ApiError, type HistoryRow, type Verdict } from "../api";
import { Download, Refresh, Search } from "../components/Icons";
import { VerdictChip, fmtTime } from "../components/ui";

const FILTERS: (Verdict | "ALL")[] = ["ALL", "PASS", "REFER", "FAIL"];

export default function History() {
  const [rows, setRows] = useState<HistoryRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<Verdict | "ALL">("ALL");
  const [q, setQ] = useState("");
  const [shown, setShown] = useState(50);

  const load = () => {
    setError(null);
    api.history(500).then(setRows).catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  };
  useEffect(load, []);

  const view = useMemo(() => (rows ?? []).filter((r) =>
    (filter === "ALL" || r.verdict === filter) &&
    (!q || r.image_id.toLowerCase().includes(q.toLowerCase()) || r.image_sha256.startsWith(q.toLowerCase()))), [rows, filter, q]);

  return (
    <section className="card">
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 14 }}>
        <h2 style={{ margin: 0 }}>Audit log</h2>
        <div className="row">
          <div className="segmented" role="tablist" aria-label="Filter by verdict">
            {FILTERS.map((f) => (
              <button key={f} className={filter === f ? "on" : ""} onClick={() => { setFilter(f); setShown(50); }}>
                {f === "ALL" ? "All" : f} {rows && <span className="muted">{f === "ALL" ? rows.length : rows.filter((r) => r.verdict === f).length}</span>}
              </button>
            ))}
          </div>
          <div style={{ position: "relative" }}>
            <span style={{ position: "absolute", left: 10, top: 9, color: "var(--muted)" }}><Search size={16} /></span>
            <input className="input" style={{ paddingLeft: 34, width: 230 }} placeholder="Search image ID or hash" value={q} onChange={(e) => setQ(e.target.value)} />
          </div>
          <button className="btn" onClick={load} aria-label="Refresh"><Refresh size={16} /></button>
        </div>
      </div>
      <p className="small muted" style={{ marginTop: 0 }}>
        Stored per inspection: image ID, SHA-256 of the file (no file names, no pixels), model version, thresholds, score, verdict, latency, time and reviewer feedback.
      </p>
      {error && <div className="note warn">{error}</div>}
      {!rows && !error && <div className="skeleton" style={{ height: 260 }} />}
      {rows && (
        view.length === 0 ? <div className="empty">No inspections match.</div> : (
          <>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Time</th><th>Image ID</th><th>Verdict</th><th>Score</th><th>Model</th><th>Latency</th><th>Reviewer</th><th>SHA-256</th><th /></tr></thead>
                <tbody>
                  {view.slice(0, shown).map((r) => (
                    <tr key={r.image_id}>
                      <td>{fmtTime(r.ts)}</td>
                      <td className="mono" title={r.image_id}>{r.image_id.length > 14 ? r.image_id.slice(0, 12) + "…" : r.image_id}</td>
                      <td><VerdictChip v={r.verdict} /></td>
                      <td>{r.score.toFixed(3)}</td>
                      <td>{r.model_version}</td>
                      <td>{r.latency_ms.toFixed(0)} ms</td>
                      <td>{r.reviewer_verdict ? <span title={r.feedback_ts ?? ""}>{r.reviewer_id}: <b>{r.reviewer_verdict}</b></span> : <span className="muted">—</span>}</td>
                      <td className="mono muted" title={r.image_sha256}>{r.image_sha256.slice(0, 10)}…</td>
                      <td><a className="btn" style={{ padding: "5px 9px" }} href={api.reportUrl(r.image_id)} download aria-label="Download report"><Download size={15} /></a></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {view.length > shown && (
              <div style={{ textAlign: "center", marginTop: 14 }}>
                <button className="btn" onClick={() => setShown((s) => s + 50)}>Show more ({view.length - shown} left)</button>
              </div>
            )}
          </>
        )
      )}
    </section>
  );
}
