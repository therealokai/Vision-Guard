import { useEffect, useState } from "react";
import { api, type ModelInfo } from "../api";
import { Cpu, Info, Mail, Shield, Users } from "../components/Icons";
import { COURSE, TEAM } from "../team";

const initials = (n: string) => n.split(" ").filter(Boolean).slice(0, 2).map((w) => w[0]).join("").toUpperCase();

export default function About() {
  const [m, setM] = useState<ModelInfo | null>(null);
  useEffect(() => { api.model().then(setM).catch(() => setM(null)); }, []);

  return (
    <div className="grid" style={{ gap: 20 }}>
      <section className="card">
        <h2><Users size={18} /> Team</h2>
        <p className="muted small" style={{ marginTop: -6 }}>{COURSE}</p>
        <div className="team">
          {TEAM.map((t) => (
            <div className="member" key={t.id}>
              <div className="avatar">{initials(t.name)}</div>
              <div style={{ minWidth: 0 }}>
                <div className="name">{t.name}</div>
                <div className="meta">ID {t.id}</div>
                <div className="meta"><a href={`mailto:${t.email}`}><Mail size={12} /> {t.email}</a></div>
              </div>
            </div>
          ))}
        </div>
      </section>

      <div className="grid grid-2">
        <section className="card">
          <h2><Info size={18} /> What VisionGuard does</h2>
          <p>VisionGuard AI turns a photo of a printed circuit board into a <b>PASS / FAIL / REFER</b> decision with a calibrated
            defect probability, an approximate heatmap and an audit record.</p>
          <ul className="small" style={{ paddingLeft: 18, color: "var(--muted)" }}>
            <li><b style={{ color: "var(--text)" }}>Supported:</b> VisA pcb1 boards in the validated camera setup. Other products are rejected.</li>
            <li><b style={{ color: "var(--text)" }}>REFER</b> means the model is uncertain: a quality engineer decides.</li>
            <li><b style={{ color: "var(--text)" }}>Heatmaps are approximate</b> (Grad-CAM) and are not defect masks.</li>
            <li><b style={{ color: "var(--text)" }}>Decision support, not autonomous rejection:</b> every verdict can be overridden by an authorised reviewer and is logged.</li>
          </ul>
        </section>
        <section className="card">
          <h2><Cpu size={18} /> Active model</h2>
          {!m ? <div className="skeleton" style={{ height: 160 }} /> : (
            <dl className="kv">
              <dt>Version</dt><dd><b>{m.version}</b>{m.family ? ` · family ${m.family}` : ""}{m.seed != null ? ` · seed ${m.seed}` : ""}</dd>
              <dt>Architecture</dt><dd>{m.arch}</dd>
              <dt>Products</dt><dd>{m.products.join(", ")}</dd>
              <dt>Raw threshold</dt><dd>{m.raw_threshold.toFixed(4)}</dd>
              <dt>Temperature</dt><dd>{m.temperature.toFixed(4)}</dd>
              <dt>REFER band</dt><dd>{m.t_low === m.t_high ? "none (PASS / FAIL only)" : `${m.t_low.toFixed(4)} – ${m.t_high.toFixed(4)}`}</dd>
              <dt>Threshold rule</dt><dd className="small">{m.threshold_rule ?? "—"}</dd>
              <dt>SHA-256</dt><dd className="mono small">{m.sha256_model ?? "—"}</dd>
            </dl>
          )}
        </section>
      </div>

      <section className="card">
        <h2><Shield size={18} /> Robustness and limits</h2>
        <div className="grid grid-2" style={{ gap: 14 }}>
          <div className="note">Tested against bounded <b>digital</b> perturbations (L∞, ε ≤ 8/255) with white-box, transfer, adaptive and
            gradient-free attacks. Attacks rarely hide a defect, but they can force false rejects. No claim against physical tampering.</div>
          <div className="note">Validated on one board type with 21 defective boards per evaluation split. Blur or a new camera, board or
            lighting setup needs new pilot images and re-validation.</div>
        </div>
        <p className="small muted" style={{ marginBottom: 0 }}>
          Data: VisA dataset by Amazon, licensed <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>.
          Backbone initialised from ImageNet-pretrained torchvision weights (see the licence note in the repository).
        </p>
      </section>
    </div>
  );
}
