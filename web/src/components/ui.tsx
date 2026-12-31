// Small shared UI pieces: toasts, verdict chip, decision scale, line chart.
import { createContext, useCallback, useContext, useState, type ReactNode } from "react";
import type { Verdict } from "../api";
import { Alert, Check, X } from "./Icons";

/* ---------------- toasts ---------------- */
type Toast = { id: number; kind: "ok" | "err"; text: string };
const ToastCtx = createContext<(kind: Toast["kind"], text: string) => void>(() => {});
export const useToast = () => useContext(ToastCtx);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([]);
  const push = useCallback((kind: Toast["kind"], text: string) => {
    const id = Date.now() + Math.random();
    setItems((t) => [...t, { id, kind, text }]);
    setTimeout(() => setItems((t) => t.filter((x) => x.id !== id)), 4500);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="toasts" role="status" aria-live="polite">
        {items.map((t) => (
          <div key={t.id} className={`toast ${t.kind}`}>
            {t.kind === "ok" ? <Check size={18} /> : <Alert size={18} />}
            <span>{t.text}</span>
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}

/* ---------------- verdict chip ---------------- */
export function VerdictChip({ v }: { v: Verdict | null | undefined }) {
  if (!v) return <span className="chip chip-neutral">—</span>;
  return <span className={`chip chip-${v}`}>{v}</span>;
}

export const VERDICT_TEXT: Record<Verdict, string> = {
  PASS: "No defect detected. The board can continue on the line.",
  FAIL: "Defect detected. Remove the board for rework or scrap.",
  REFER: "Uncertain. A quality engineer must inspect this board.",
};

export function VerdictIcon({ v }: { v: Verdict }) {
  return v === "PASS" ? <Check size={28} /> : v === "FAIL" ? <X size={28} /> : <Alert size={28} />;
}

/* ---------------- decision scale ----------------
   Piecewise scale so the narrow REFER band is visible: [0, t_low] -> 0-40%, [t_low, t_high] -> 40-60%, [t_high, 1] -> 60-100%. */
export function scalePos(p: number, lo: number, hi: number): number {
  if (p < lo) return (p / Math.max(lo, 1e-9)) * 40;
  if (p < hi) return 40 + ((p - lo) / Math.max(hi - lo, 1e-9)) * 20;
  return 60 + ((p - hi) / Math.max(1 - hi, 1e-9)) * 40;
}

export function DecisionScale({ p, lo, hi }: { p: number; lo: number; hi: number }) {
  const band = hi > lo;  // models without a REFER band: one threshold at the middle of the scale
  const pos = band ? scalePos(p, lo, hi) : p < lo ? (p / Math.max(lo, 1e-9)) * 50 : 50 + ((p - lo) / Math.max(1 - lo, 1e-9)) * 50;
  const mid = { transform: "translateX(-50%)" };
  return (
    <div className="scale" aria-label={`defect probability ${p.toFixed(3)}`}>
      <div className="scale-marker"><span style={{ left: `${pos}%` }} /></div>
      <div className="scale-bar">
        <div className="z-pass" style={band ? undefined : { flex: 50 }} />{band && <div className="z-refer" />}<div className="z-fail" style={band ? undefined : { flex: 50 }} />
      </div>
      <div className="scale-labels">
        <span style={{ left: 0 }}>0 · PASS</span>
        {band ? <>
          <span style={{ left: "40%", ...mid }}>{lo.toFixed(3)}</span>
          <span style={{ left: "50%", ...mid }}>REFER</span>
          <span style={{ left: "60%", ...mid }}>{hi.toFixed(3)}</span>
        </> : <span style={{ left: "50%", ...mid }}>threshold {lo.toFixed(3)}</span>}
        <span style={{ right: 0 }}>FAIL · 1</span>
      </div>
      <div className="small muted" style={{ marginTop: 6 }}>
        {band ? "Scale is not linear: the REFER band is widened so it is visible." : "Scale is not linear: the threshold sits in the middle."}
      </div>
    </div>
  );
}

/* ---------------- line chart (SVG, no library) ---------------- */
export function LineChart({ values, format, band }: { values: number[]; format: (v: number) => string; band?: [number, number] }) {
  const W = 640, H = 200, P = { l: 66, r: 12, t: 12, b: 24 };
  if (values.length < 2) return <div className="empty small">Not enough inspections yet to draw a trend.</div>;
  const max = Math.max(...values, band ? band[1] : 0) * 1.1 || 1;
  const x = (i: number) => P.l + (i / (values.length - 1)) * (W - P.l - P.r);
  const y = (v: number) => H - P.b - (v / max) * (H - P.t - P.b);
  const pts = values.map((v, i) => `${x(i)},${y(v)}`).join(" ");
  const ticks = [0, 0.5, 1].map((f) => f * max);
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img">
      {ticks.map((t) => (
        <g key={t}>
          <line className="grid-line" x1={P.l} x2={W - P.r} y1={y(t)} y2={y(t)} />
          <text className="axis" x={P.l - 8} y={y(t) + 4} textAnchor="end">{format(t)}</text>
        </g>
      ))}
      {band && <rect className="band" x={P.l} width={W - P.l - P.r} y={y(band[1])} height={Math.max(1, y(band[0]) - y(band[1]))} />}
      <polygon className="area" points={`${x(0)},${H - P.b} ${pts} ${x(values.length - 1)},${H - P.b}`} />
      <polyline className="line" points={pts} />
      {values.length <= 60 && values.map((v, i) => <circle key={i} cx={x(i)} cy={y(v)} r={2.6}><title>{format(v)}</title></circle>)}
      <text className="axis" x={P.l} y={H - 6}>oldest</text>
      <text className="axis" x={W - P.r} y={H - 6} textAnchor="end">latest</text>
    </svg>
  );
}

export function fmtTime(ts: string) {
  const d = new Date(ts);
  return isNaN(d.getTime()) ? ts : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}
