import { useEffect, useRef, useState, type DragEvent } from "react";
import { api, ApiError, type Inspection, type ModelEntry } from "../api";
import { Check, Download, Scan, Shield, Upload, X } from "../components/Icons";
import { DecisionScale, VERDICT_TEXT, VerdictIcon, useToast } from "../components/ui";

const ACCEPT = ["image/png", "image/jpeg", "image/bmp"];
const MAX_MB = 20;

export const MODEL_KEY = "vg-model";

export default function Inspect({ products }: { products: string[] }) {
  const toast = useToast();
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [model, setModel] = useState(() => localStorage.getItem(MODEL_KEY) ?? "");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [product, setProduct] = useState(products[0] ?? "pcb1");
  const [imageId, setImageId] = useState("");
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [res, setRes] = useState<Inspection | null>(null);
  const [resPreview, setResPreview] = useState<string | null>(null);
  const [token, setToken] = useState(() => sessionStorage.getItem("vg-token") ?? "");
  const [note, setNote] = useState("");
  const [sending, setSending] = useState<"defective" | "normal" | null>(null);
  const [recorded, setRecorded] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.models().then((l) => {
      setModels(l.models);
      setModel((m) => (l.models.some((x) => x.version === m) ? m : l.active));
    }).catch(() => setModels([]));
  }, []);
  useEffect(() => { if (model) localStorage.setItem(MODEL_KEY, model); }, [model]);
  const chosen = models.find((m) => m.version === model);
  useEffect(() => { if (products.length && !products.includes(product)) setProduct(products[0]); }, [products, product]);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  function pick(f: File | undefined) {
    if (!f) return;
    if (!ACCEPT.includes(f.type)) { setError(`Unsupported file type "${f.type || "unknown"}". Use PNG, JPEG or BMP.`); return; }
    if (f.size > MAX_MB * 1024 * 1024) { setError(`File is larger than ${MAX_MB} MB.`); return; }
    setError(null); setFile(f); setPreview(URL.createObjectURL(f));
  }

  function onDrop(e: DragEvent) { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]); }

  async function run() {
    if (!file) return;
    setBusy(true); setError(null);
    try {
      const r = await api.predict(file, product, imageId.trim() || undefined, model || undefined);
      setRes(r); setResPreview(preview); setRecorded(null); setNote(""); setImageId("");
      toast("ok", `Inspection complete: ${r.verdict}`);
    } catch (e) {
      setError(e instanceof ApiError ? `Rejected (${e.status || "network"}): ${e.message}` : String(e));
    } finally { setBusy(false); }
  }

  async function sendFeedback(v: "defective" | "normal") {
    if (!res) return;
    if (!token) { toast("err", "Enter your reviewer token first."); return; }
    setSending(v);
    try {
      const r = await api.feedback(res.image_id, v, note, token);
      sessionStorage.setItem("vg-token", token);
      setRecorded(`Recorded by ${r.reviewer}: board confirmed ${v.toUpperCase()}.`);
      toast("ok", `Feedback recorded by ${r.reviewer}`);
    } catch (e) {
      toast("err", e instanceof ApiError ? `Not recorded (${e.status}): ${e.message}` : String(e));
    } finally { setSending(null); }
  }

  return (
    <div className="grid grid-2">
      <section className="card">
        <h2><Upload size={18} /> Upload a board image</h2>
        <div
          className={`dropzone ${drag ? "drag" : ""}`} role="button" tabIndex={0} aria-label="Choose or drop a PCB image"
          onClick={() => input.current?.click()} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={onDrop}
        >
          {preview ? <img src={preview} alt="Selected board" /> : (
            <div>
              <Upload size={34} />
              <div style={{ fontWeight: 600, marginTop: 8 }}>Drop an image here, or click to browse</div>
              <div className="hint">PNG · JPEG · BMP · up to {MAX_MB} MB · full-resolution photos are fine</div>
            </div>
          )}
          <input ref={input} type="file" accept={ACCEPT.join(",")} hidden data-testid="file-input"
            onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
        </div>
        {file && (
          <div className="file-meta">
            <span className="mono" data-testid="file-name">{file.name}</span>
            <span>{(file.size / 1024 / 1024).toFixed(2)} MB</span>
          </div>
        )}

        <div className="field" style={{ marginTop: 18 }}>
          <label htmlFor="model">Model</label>
          <select id="model" className="input" value={model} onChange={(e) => setModel(e.target.value)} disabled={!models.length}>
            {!models.length && <option value="">active model</option>}
            {models.map((m) => <option key={m.version} value={m.version}>{m.name} — {m.version}</option>)}
          </select>
          {chosen && (
            <div className="small muted" data-testid="model-desc">
              {chosen.description} Test PR-AUC <b>{chosen.test.pr_auc.toFixed(3)}</b> · {chosen.size_mb.toFixed(1)} MB ·{" "}
              <a href="#/models">compare all models</a>
            </div>
          )}
        </div>

        <div className="grid grid-2" style={{ gap: 14 }}>
          <div className="field">
            <label htmlFor="product">Product profile</label>
            <select id="product" className="input" value={product} onChange={(e) => setProduct(e.target.value)}>
              {products.map((p) => <option key={p}>{p}</option>)}
            </select>
          </div>
          <div className="field">
            <label htmlFor="imgid">Image ID (optional)</label>
            <input id="imgid" className="input" placeholder="auto-generated" value={imageId} onChange={(e) => setImageId(e.target.value)} />
          </div>
        </div>

        {error && <div className="note warn" role="alert" style={{ marginBottom: 14 }}>{error}</div>}
        <button className="btn btn-primary btn-block" disabled={!file || busy} onClick={run}>
          {busy ? <><span className="spinner" /> Inspecting…</> : <><Scan size={18} /> Run inspection</>}
        </button>
        <p className="small muted" style={{ marginTop: 14, marginBottom: 0 }}>
          Validated for VisA <b>pcb1</b> boards in the validated camera setup. Other products are rejected by the service.
        </p>
      </section>

      <section className="card" aria-live="polite">
        <h2><Shield size={18} /> Result</h2>
        {!res && !busy && (
          <div className="empty">
            <Scan size={44} />
            <div style={{ fontWeight: 600, color: "var(--text)" }}>No inspection yet</div>
            <div className="small">Upload a board and run an inspection to see the verdict, the calibrated score and the heatmap.</div>
          </div>
        )}
        {busy && !res && (
          <div>
            <div className="skeleton" style={{ height: 88 }} />
            <div className="skeleton" style={{ height: 14, marginTop: 24 }} />
            <div className="skeleton" style={{ height: 220, marginTop: 24 }} />
          </div>
        )}
        {res && (
          <div style={{ opacity: busy ? 0.5 : 1, transition: "opacity .2s" }}>
            <div className={`verdict-hero ${res.verdict}`} data-testid="verdict">
              <div className="verdict-icon"><VerdictIcon v={res.verdict} /></div>
              <div>
                <div className="verdict-word">{res.verdict}</div>
                <div className="verdict-desc">{VERDICT_TEXT[res.verdict]}</div>
              </div>
              <div className="score-big">
                <div className="small muted">Defect probability</div>
                <div className="v" data-testid="score">{res.score.toFixed(3)}</div>
              </div>
            </div>

            <DecisionScale p={res.score} lo={res.threshold.t_low} hi={res.threshold.t_high} />

            <div className={`note ${res.verdict === "REFER" ? "warn" : ""}`} style={{ marginTop: 16 }}>{res.uncertainty_note}</div>

            <h3>Evidence</h3>
            <div className="images">
              <figure>{resPreview && <img src={resPreview} alt="Uploaded board" />}<figcaption>Uploaded image</figcaption></figure>
              <figure><img src={`data:image/png;base64,${res.heatmap}`} alt="Approximate heatmap" /><figcaption>{res.model_version === "svm_v1" ? "No heatmap for this model" : "Approximate heatmap (Grad-CAM × score)"}</figcaption></figure>
            </div>
            <p className="small muted">{res.heatmap_note}</p>

            <h3>Details</h3>
            <dl className="kv">
              <dt>Image ID</dt><dd className="mono" data-testid="image-id">{res.image_id}</dd>
              <dt>Model</dt><dd>{res.model_version} · product {res.product}</dd>
              <dt>Raw score</dt><dd>{res.raw_score.toFixed(4)} (threshold {res.threshold.raw_threshold.toFixed(3)}, temperature {res.threshold.temperature.toFixed(3)})</dd>
              <dt>REFER band</dt><dd>{res.threshold.t_low === res.threshold.t_high ? "none: this model gives PASS / FAIL only" : `${res.threshold.t_low.toFixed(4)} – ${res.threshold.t_high.toFixed(4)} (calibrated)`}</dd>
              <dt>Processing time</dt><dd>{res.latency_ms.toFixed(0)} ms</dd>
            </dl>

            <h3>Reviewer decision</h3>
            <div className="grid grid-2" style={{ gap: 14 }}>
              <div className="field">
                <label htmlFor="token">Reviewer token</label>
                <input id="token" type="password" className="input" autoComplete="off" value={token} onChange={(e) => setToken(e.target.value)} placeholder="required to record a decision" />
              </div>
              <div className="field">
                <label htmlFor="note">Note (optional)</label>
                <input id="note" className="input" value={note} maxLength={500} onChange={(e) => setNote(e.target.value)} placeholder="e.g. confirmed bent pin" />
              </div>
            </div>
            <div className="row">
              <button className="btn btn-fail" disabled={!!sending} onClick={() => sendFeedback("defective")}>
                {sending === "defective" ? <span className="spinner" /> : <X size={16} />} Confirm defective
              </button>
              <button className="btn btn-pass" disabled={!!sending} onClick={() => sendFeedback("normal")}>
                {sending === "normal" ? <span className="spinner" /> : <Check size={16} />} Confirm normal
              </button>
              <a className="btn" href={api.reportUrl(res.image_id)} download><Download size={16} /> Download report</a>
            </div>
            {recorded && <div className="note" style={{ marginTop: 12 }} data-testid="recorded"><Check size={14} /> {recorded}</div>}
          </div>
        )}
      </section>
    </div>
  );
}
