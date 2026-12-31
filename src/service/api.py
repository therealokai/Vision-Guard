"""VisionGuard inspection API.

Run:  uvicorn src.service.api:app --port 8000
Docs: http://localhost:8000/docs (OpenAPI, request/response schemas)

POST /predict   multipart: file=<image>, product=pcb1, image_id=<optional client id>  -> InspectionResult JSON
POST /feedback  JSON {image_id, reviewer_verdict: defective|normal, note}, header X-Reviewer-Token
GET  /history?limit=100      audit log rows (no image data, no file names)
GET  /report/{image_id}      downloadable HTML inspection report
GET  /monitoring             feedback-based false accept / reject counts, latency, score drift
GET  /health                 active model version
GET  /models                 every registered model + comparison numbers (models/registry/compare.json)
GET  /model?version=…        facts about one model version (default: the active one)
"""
import base64
import datetime as dt
import functools
import hashlib
import html
import json
import os
import sqlite3
import time
import uuid

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.service import registry
from src.utils import ROOT, load_config

CFG = load_config(ROOT / "configs/service.yaml")
MODEL = registry.load(os.environ.get("VG_MODEL_VERSION"))  # active version: default for /predict, drift reference
VERSIONS = registry.versions()
COMPARE = json.loads((ROOT / "models/registry/compare.json").read_text())
NO_HEATMAP_NOTE = "This model (HOG + SVM) has no heatmap: the image is shown without an overlay."


def heatmap_note(version):
    return NO_HEATMAP_NOTE if version == "svm_v1" else HEATMAP_NOTE


@functools.lru_cache(maxsize=None)
def _load(version):
    return MODEL if version == MODEL.version else registry.load(version)


def get_model(version: str | None):
    """Other versions load on first use (and download from Hugging Face if needed). Only registered names are accepted."""
    if not version:
        return MODEL
    if version not in VERSIONS:
        raise HTTPException(422, f"unknown model_version '{version}'; available {VERSIONS}")
    return _load(version)
DB = ROOT / os.environ.get("VG_DB_PATH", CFG["db_path"])
TOKENS = dict(reversed(kv.split(":", 1)) for kv in os.environ.get("VG_REVIEWER_TOKENS", "").split(",") if ":" in kv)  # token -> reviewer
HEATMAP_NOTE = ("Approximate explanation (Grad-CAM scaled by the score): shows which regions raised the defect score. "
                "It is NOT a defect segmentation and can miss or misplace defects.")
ATTRIBUTION = "Model trained on VisA (Amazon), CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/"

app = FastAPI(title="VisionGuard AI — PCB inspection API", version="1.0",
              description="Image in → defect score, PASS / FAIL / REFER verdict, approximate heatmap, audit record.")


def db():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS inspections (
        image_id TEXT PRIMARY KEY, image_sha256 TEXT, product TEXT, model_version TEXT,
        raw_threshold REAL, t_low REAL, t_high REAL, temperature REAL, score REAL, raw_score REAL, verdict TEXT,
        latency_ms REAL, ts TEXT, reviewer_verdict TEXT, reviewer_id TEXT, reviewer_note TEXT, feedback_ts TEXT,
        overlay_png BLOB)""")
    return con


def reference_scores():
    """Calibrated validation scores of the active model (for drift monitoring)."""
    v = pd.read_csv(ROOT / MODEL.card["source_run"] / "val_scores.csv")
    return np.array([MODEL.calibrated(s) for s in v.score])


REF = reference_scores()


class InspectionResult(BaseModel):
    image_id: str
    product: str
    score: float            # calibrated defect probability
    raw_score: float        # model output before temperature scaling
    verdict: str            # PASS | FAIL | REFER
    model_version: str
    threshold: dict         # {t_low, t_high, raw_threshold, temperature}
    latency_ms: float
    heatmap: str            # base64 PNG overlay (384x384)
    heatmap_note: str
    uncertainty_note: str


class Feedback(BaseModel):
    image_id: str
    reviewer_verdict: str   # defective | normal
    note: str = ""


def overlay_png(img384, heat, score):
    if heat is None:  # model without a heatmap (SVM): the plain image, no colour overlay
        return cv2.imencode(".png", cv2.cvtColor(img384, cv2.COLOR_RGB2BGR))[1].tobytes()
    h = (np.clip(heat * score, 0, 1) * 255).astype(np.uint8)
    color = cv2.cvtColor(cv2.applyColorMap(h, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    mix = (0.65 * img384 + 0.35 * color).astype(np.uint8)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(mix, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def uncertainty_note(p, verdict, model):
    lo, hi = model.band
    if verdict == "REFER":
        return f"Uncertain (calibrated score {p:.3f} inside REFER band [{lo:.3f}, {hi:.3f})): a human must inspect this board."
    dist = min(abs(p - lo), abs(p - hi))
    kind = "Calibrated defect probability" if "refer_band" in model.card else "Defect score (not calibrated)"
    return (f"{kind} {p:.3f}; {dist:.3f} from the nearest decision boundary. Valid only for "
            f"{', '.join(model.products)} under the validated camera setup; not robust to physical tampering.")


def decode_and_validate(data: bytes, content_type: str, product: str, model) -> np.ndarray:
    if product not in model.products:
        raise HTTPException(422, f"unsupported product '{product}'; this model supports {model.products}")
    if content_type not in CFG["allowed_types"]:
        raise HTTPException(415, f"unsupported file type {content_type}; allowed {CFG['allowed_types']}")
    if len(data) > CFG["max_upload_mb"] * 2**20:
        raise HTTPException(413, f"file larger than {CFG['max_upload_mb']} MB")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(422, "file could not be decoded as an image")
    h, w = img.shape[:2]
    if min(h, w) < CFG["min_side_px"] or max(h, w) > CFG["max_side_px"]:
        raise HTTPException(422, f"image {w}x{h} outside allowed size ({CFG['min_side_px']}–{CFG['max_side_px']} px per side)")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL.version, "products": MODEL.products}


@app.get("/models")
def models():
    """All registered versions with the comparison numbers shown in the web UI."""
    return {"active": MODEL.version, "note": COMPARE["note"],
            "models": [m for m in COMPARE["models"] if m["version"] in VERSIONS]}


@app.get("/model")
def model_info(version: str | None = None):
    """Public facts about one model version (default: the active one)."""
    m = get_model(version)
    c = m.card
    lo, hi = m.band
    return {"version": m.version, "arch": c.get("arch"), "family": c.get("family"), "seed": c.get("seed"),
            "products": m.products, "raw_threshold": c["threshold"], "temperature": c.get("temperature", 1.0),
            "t_low": lo, "t_high": hi, "threshold_rule": c.get("threshold_rule"), "refer_rule": c.get("refer_rule"),
            "sha256_model": c.get("sha256_model")}


@app.post("/predict", response_model=InspectionResult)
async def predict(file: UploadFile = File(...), product: str = Form("pcb1"), image_id: str | None = Form(None),
                  model_version: str | None = Form(None)):
    model = get_model(model_version)
    t0 = time.perf_counter()
    data = await file.read()
    rgb = decode_and_validate(data, file.content_type, product, model)
    out = model.infer(rgb)
    png = overlay_png(out["input_384"], out["heatmap"], out["score"])
    latency = (time.perf_counter() - t0) * 1000
    image_id = image_id or uuid.uuid4().hex
    lo, hi = model.band
    T = model.card.get("temperature", 1.0)
    with db() as con:
        try:
            con.execute("INSERT INTO inspections (image_id, image_sha256, product, model_version, raw_threshold, t_low, t_high,"
                        " temperature, score, raw_score, verdict, latency_ms, ts, overlay_png) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (image_id, hashlib.sha256(data).hexdigest(), product, model.version, model.card["threshold"], lo, hi, T,
                         out["score"], out["raw_score"], out["verdict"], latency, dt.datetime.now(dt.timezone.utc).isoformat(), png))
        except sqlite3.IntegrityError:
            raise HTTPException(409, f"image_id '{image_id}' already exists")
    return InspectionResult(image_id=image_id, product=product, score=out["score"], raw_score=out["raw_score"],
                            verdict=out["verdict"], model_version=model.version,
                            threshold={"t_low": lo, "t_high": hi, "raw_threshold": model.card["threshold"], "temperature": T},
                            latency_ms=latency, heatmap=base64.b64encode(png).decode(), heatmap_note=heatmap_note(model.version),
                            uncertainty_note=uncertainty_note(out["score"], out["verdict"], model))


@app.post("/feedback")
def feedback(fb: Feedback, x_reviewer_token: str = Header(...)):
    reviewer = TOKENS.get(x_reviewer_token)
    if reviewer is None:
        raise HTTPException(403, "not an authorized reviewer")
    if fb.reviewer_verdict not in ("defective", "normal"):
        raise HTTPException(422, "reviewer_verdict must be 'defective' or 'normal'")
    with db() as con:
        n = con.execute("UPDATE inspections SET reviewer_verdict=?, reviewer_id=?, reviewer_note=?, feedback_ts=? WHERE image_id=?",
                        (fb.reviewer_verdict, reviewer, fb.note[:500], dt.datetime.now(dt.timezone.utc).isoformat(), fb.image_id)).rowcount
    if n == 0:
        raise HTTPException(404, "unknown image_id")
    return {"ok": True, "image_id": fb.image_id, "reviewer": reviewer}


@app.get("/history")
def history(limit: int = 100):
    with db() as con:
        df = pd.read_sql("SELECT image_id, image_sha256, product, model_version, t_low, t_high, score, verdict, latency_ms, ts,"
                         " reviewer_verdict, reviewer_id, feedback_ts FROM inspections ORDER BY ts DESC LIMIT ?", con, params=(limit,))
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")  # SQL NULL -> JSON null (NaN is not JSON)


@app.get("/monitoring")
def monitoring():
    with db() as con:
        df = pd.read_sql("SELECT score, verdict, latency_ms, reviewer_verdict, ts, model_version FROM inspections ORDER BY ts", con)
    fb = df[df.reviewer_verdict.notna()]
    recent = df.score.tail(200).to_numpy()
    def psi(a, b, bins=10):  # population stability index of recent scores vs validation reference
        if len(a) < 20:
            return None
        e = np.quantile(b, np.linspace(0, 1, bins + 1)); e[0], e[-1] = -1, 2
        pa = np.histogram(a, e)[0] / len(a) + 1e-4; pb = np.histogram(b, e)[0] / len(b) + 1e-4
        return float(np.sum((pa - pb) * np.log(pa / pb)))
    return {
        "n_inspections": int(len(df)), "verdicts": df.verdict.value_counts().to_dict(),
        "with_feedback": int(len(fb)),
        "false_accepts": int(((fb.verdict == "PASS") & (fb.reviewer_verdict == "defective")).sum()),
        "false_rejects": int(((fb.verdict == "FAIL") & (fb.reviewer_verdict == "normal")).sum()),
        "refer_resolved_defective": int(((fb.verdict == "REFER") & (fb.reviewer_verdict == "defective")).sum()),
        "refer_resolved_normal": int(((fb.verdict == "REFER") & (fb.reviewer_verdict == "normal")).sum()),
        "latency_ms_p50": float(df.latency_ms.median()) if len(df) else None,
        "latency_ms_p95": float(df.latency_ms.quantile(0.95)) if len(df) else None,
        "score_mean_recent": float(recent.mean()) if len(recent) else None, "score_mean_reference": float(REF.mean()),
        "score_psi_recent_vs_reference": psi(recent, REF),
        "drift_rule": "PSI > 0.25 = significant drift (re-validate the model); 0.1–0.25 = watch",
        "model_version": MODEL.version,
    }


@app.get("/report/{image_id}", response_class=HTMLResponse)
def report(image_id: str):
    with db() as con:
        r = con.execute("SELECT * FROM inspections WHERE image_id=?", (image_id,)).fetchone()
        cols = [c[0] for c in con.execute("SELECT * FROM inspections LIMIT 0").description]
    if r is None:
        raise HTTPException(404, "unknown image_id")
    r = dict(zip(cols, r))
    e = lambda v: html.escape(str(v))
    color = {"PASS": "#1a7f37", "FAIL": "#cf222e", "REFER": "#9a6700"}[r["verdict"]]
    fbk = (f"<tr><th>Reviewer decision</th><td>{e(r['reviewer_verdict'])} by {e(r['reviewer_id'])} at {e(r['feedback_ts'])}"
           f"<br>{e(r['reviewer_note'] or '')}</td></tr>") if r["reviewer_verdict"] else "<tr><th>Reviewer decision</th><td>none yet</td></tr>"
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>VisionGuard report {e(image_id)}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:820px;margin:2em auto;padding:0 1em;color:#1f2328}}
th{{text-align:left;padding:4px 12px 4px 0;vertical-align:top}} td{{padding:4px 0}} .v{{font-size:2em;font-weight:700;color:{color}}}
.note{{background:#fff8c5;padding:8px 12px;border-radius:6px}} img{{max-width:100%;border-radius:6px}}</style></head><body>
<h1>VisionGuard AI — inspection report</h1><p class="v">{e(r['verdict'])}</p>
<table><tr><th>Image ID</th><td>{e(image_id)}</td></tr><tr><th>Image SHA-256</th><td><code>{e(r['image_sha256'])}</code></td></tr>
<tr><th>Product</th><td>{e(r['product'])}</td></tr><tr><th>Calibrated defect score</th><td>{r['score']:.4f}</td></tr>
<tr><th>Decision rule</th><td>PASS &lt; {r['t_low']:.3f} ≤ REFER &lt; {r['t_high']:.3f} ≤ FAIL (temperature {r['temperature']:.3f})</td></tr>
<tr><th>Model version</th><td>{e(r['model_version'])}</td></tr><tr><th>Timestamp (UTC)</th><td>{e(r['ts'])}</td></tr>
<tr><th>Processing time</th><td>{r['latency_ms']:.1f} ms</td></tr>{fbk}</table>
<h2>Approximate heatmap</h2><img alt="Grad-CAM overlay" src="data:image/png;base64,{base64.b64encode(r['overlay_png']).decode()}">
<p class="note">{e(heatmap_note(r["model_version"]))}</p>
<p class="note">Limitations: validated only for {e(', '.join(MODEL.products))} with the VisA camera setup. Robustness to
digital perturbations is bounded (see model card); no claim of robustness to physical tampering. REFER and FAIL decisions
should be confirmed by a quality engineer.</p><p><small>{e(ATTRIBUTION)}</small></p></body></html>"""
    return HTMLResponse(page, headers={"Content-Disposition": f'attachment; filename="visionguard_{image_id}.html"'})
