import { useEffect, useState } from "react";
import { api, type ModelEntry, type ModelList } from "../api";
import { Activity, Cpu, Info, Scan, Shield } from "../components/Icons";
import { MODEL_KEY } from "./Inspect";

const f3 = (v: number) => v.toFixed(3);
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const params = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(2)} M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)} k` : `${n}`);
const secs = (s: number) => (s >= 60 ? `${(s / 60).toFixed(1)} min` : `${s.toFixed(0)} s`);
const flops = (pf: number) => (pf >= 1 ? `${pf.toFixed(2)} PFLOP` : pf >= 1e-3 ? `${(pf * 1e3).toFixed(0)} TFLOP` : `${(pf * 1e6).toFixed(0)} GFLOP`);
const gflops = (g: number) => (g >= 0.1 ? `${g.toFixed(2)} GFLOP` : `${(g * 1e3).toFixed(1)} MFLOP`);

function use(version: string) {
  localStorage.setItem(MODEL_KEY, version);
  window.location.hash = "/inspect";
}

function Bars({ title, rows, value, fmt, better }: {
  title: string; rows: ModelEntry[]; value: (m: ModelEntry) => number; fmt: (v: number) => string; better: "high" | "low";
}) {
  const max = Math.max(...rows.map(value));
  const best = better === "high" ? Math.max(...rows.map(value)) : Math.min(...rows.map(value));
  return (
    <section className="card">
      <h2>{title}</h2>
      <div className="bars">
        {rows.map((m) => (
          <div className="bar-row" key={m.version}>
            <span className="bar-name" title={m.version}>{m.name}</span>
            <span className="bar-track">
              <span className={`bar-fill ${value(m) === best ? "best" : ""}`} style={{ width: `${Math.max((value(m) / max) * 100, 1.5)}%` }} />
            </span>
            <span className="bar-val">{fmt(value(m))}</span>
          </div>
        ))}
      </div>
      <div className="small muted" style={{ marginTop: 8 }}>{better === "high" ? "Higher is better" : "Lower is better"} · best highlighted</div>
    </section>
  );
}

export default function Models() {
  const [data, setData] = useState<ModelList | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.models().then(setData).catch((e) => setErr(String(e.message ?? e))); }, []);

  if (err) return <div className="note warn">{err}</div>;
  if (!data) return <div className="grid">{[0, 1, 2].map((i) => <div key={i} className="skeleton" style={{ height: 180 }} />)}</div>;

  const ms = data.models;
  const by = (k: (m: ModelEntry) => number, dir = 1) => [...ms].sort((a, b) => dir * (k(b) - k(a)))[0];
  const bestClean = by((m) => -m.test.cost_per_image);
  const robust = ms.filter((m) => m.test_pgd2).sort((a, b) => b.test_pgd2!.recall - a.test_pgd2!.recall)[0];
  const smallest = by((m) => (m.heatmap ? -m.size_mb : -1e9));
  const cpu = ms.find((m) => !m.heatmap);
  const picks = [
    { m: robust, icon: <Shield size={18} />, tag: "Deployed · most robust",
      why: `The only model that still catches every defective test board under a PGD attack at ε = 2/255 (recall ${pct(robust.test_pgd2!.recall)}). It pays for this with more false rejects and a REFER band for uncertain boards.` },
    { m: bestClean, icon: <Activity size={18} />, tag: "Best clean accuracy",
      why: `Lowest error cost on the test set (${f3(bestClean.test.cost_per_image)} per board, PR-AUC ${f3(bestClean.test.pr_auc)}). Best when no one can tamper with the images.` },
    { m: smallest, icon: <Cpu size={18} />, tag: "Smallest neural network",
      why: `${smallest.size_mb.toFixed(1)} MB and ${gflops(smallest.gflops_per_image)} per image: easy to run on cheap hardware, with lower accuracy than transfer learning.` },
    ...(cpu ? [{ m: cpu, icon: <Cpu size={18} />, tag: "No GPU needed",
      why: `Trains in ${secs(cpu.train_time_s)} on a CPU and runs in ${cpu.cpu_ms_per_image.toFixed(1)} ms per board. No heatmap and lower recall.` }] : []),
  ];

  return (
    <div className="grid" style={{ gap: 20 }}>
      <section className="card">
        <h2><Info size={18} /> The project</h2>
        <p style={{ marginTop: 0 }}>
          VisionGuard AI inspects printed circuit boards from a single photo (VisA <b>pcb1</b>: 1,004 good and 100 defective boards).
          A missed defect costs <b>5×</b> a false alarm, so every model's threshold is chosen to minimise
          5·missed + 1·false alarms on the validation set. Seven of the trained models can be selected here, from a classical HOG + SVM baseline to an
          adversarially trained ResNet-18 that also learns from GAN-made defect images.
        </p>
        <div className="grid grid-4 steps">
          <div><b>1 · Baselines</b><span>HOG + SVM, CNN from scratch, ResNet-18/50 transfer learning (frozen, partial, full)</span></div>
          <div><b>2 · Scarce defects</b><span>DCGAN-made defects added to training when real defects are rare</span></div>
          <div><b>3 · Attacks</b><span>FGSM, PGD, transfer, adaptive and gradient-free attacks on the best model</span></div>
          <div><b>4 · Defence</b><span>PGD adversarial training + calibration + a REFER band for uncertain boards</span></div>
        </div>
      </section>

      <div className="grid grid-2">
        {picks.map(({ m, icon, tag, why }) => (
          <section className="card pick" key={tag}>
            <div className="pick-tag">{icon} {tag}</div>
            <div className="pick-name">{m.name} <span className="mono small muted">{m.version}</span></div>
            <p className="small muted">{why}</p>
            <button className="btn" onClick={() => use(m.version)}><Scan size={16} /> Use in Inspect</button>
          </section>
        ))}
      </div>

      <section className="card">
        <h2><Activity size={18} /> Accuracy on the held-out test set</h2>
        <div className="table-wrap">
          <table data-testid="compare-table">
            <thead><tr>
              <th>Model</th><th>PR-AUC</th><th>AUROC</th><th>Defects caught</th><th>Good boards rejected</th><th>Cost / board</th>
              <th>Caught under attack</th><th>Validation PR-AUC (3 seeds)</th><th>Decision</th>
            </tr></thead>
            <tbody>
              {ms.map((m) => (
                <tr key={m.version} className={m.version === data.active ? "active-row" : ""}>
                  <td><b>{m.name}</b>{m.version === data.active && <span className="chip chip-PASS" style={{ marginLeft: 8 }}>active</span>}<div className="small muted mono">{m.version}</div></td>
                  <td>{f3(m.test.pr_auc)}</td><td>{f3(m.test.auroc)}</td><td>{pct(m.test.recall)}</td>
                  <td>{pct(m.test.false_reject_rate)}</td><td>{f3(m.test.cost_per_image)}</td>
                  <td>{m.test_pgd2 ? `${pct(m.test_pgd2.recall)} (rejects ${pct(m.test_pgd2.false_reject_rate)} good)` : "not attacked"}</td>
                  <td>{f3(m.val_pr_auc_mean)} ± {f3(m.val_pr_auc_std)}</td><td className="small">{m.decision}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="small muted" style={{ marginBottom: 0 }}>
          Test set: 21 defective + 199 good boards, evaluated once at each model's own validation threshold. Each model's seed was picked on
          validation (the median of 3 seeds, not the best). "Caught under attack" = PGD-10 at ε = 2/255; on the test set it was run on the
          two ResNet-18 full fine-tune models only. Cost / board = (5·missed + 1·false alarm) / boards.
        </p>
      </section>

      <div className="grid grid-2">
        <Bars title="Test PR-AUC" rows={ms} value={(m) => m.test.pr_auc} fmt={f3} better="high" />
        <Bars title="Error cost per board (test)" rows={ms} value={(m) => m.test.cost_per_image} fmt={f3} better="low" />
        <Bars title="Model size on disk" rows={ms} value={(m) => m.size_mb} fmt={(v) => `${v.toFixed(1)} MB`} better="low" />
        <Bars title="Compute per inspection" rows={ms} value={(m) => m.gflops_per_image} fmt={gflops} better="low" />
        <Bars title="CPU time per inspection (8 threads)" rows={ms} value={(m) => m.cpu_ms_per_image} fmt={(v) => `${v.toFixed(1)} ms`} better="low" />
        <Bars title="Training compute" rows={ms} value={(m) => m.train_pflops} fmt={flops} better="low" />
      </div>

      <section className="card">
        <h2><Cpu size={18} /> Size and resources to train and run</h2>
        <div className="table-wrap">
          <table data-testid="resources-table">
            <thead><tr>
              <th>Model</th><th>Parameters</th><th>Trained</th><th>Size</th><th>FLOPs / image</th><th>Training compute</th>
              <th>Training time</th><th>Training memory</th><th>Hardware</th><th>Epochs × images</th><th>GPU ms / image</th><th>CPU ms / image</th>
            </tr></thead>
            <tbody>
              {ms.map((m) => (
                <tr key={m.version}>
                  <td><b>{m.name}</b></td><td>{params(m.params)}</td>
                  <td>{m.params_trainable == null ? "all (SVM)" : params(m.params_trainable)}</td>
                  <td>{m.size_mb.toFixed(1)} MB</td><td>{gflops(m.gflops_per_image)}</td><td>{flops(m.train_pflops)}</td>
                  <td>{secs(m.train_time_s)}</td><td>{m.train_peak_gpu_mb ? `${m.train_peak_gpu_mb.toFixed(0)} MB GPU` : "CPU RAM"}</td>
                  <td>{m.train_device}{m.adversarial_training ? " · adversarial" : ""}</td>
                  <td>{m.epochs ? `${m.epochs} × ${m.n_train}` : `1 fit × ${m.n_train}`}</td>
                  <td>{m.gpu_ms_per_image == null ? "—" : m.gpu_ms_per_image.toFixed(2)}</td><td>{m.cpu_ms_per_image.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="small muted" style={{ marginBottom: 0 }}>
          All models see 384 × 384 images. FLOPs are counted with PyTorch's FLOP counter on the real networks and multiplied by each run's
          training schedule (optimizer steps × batch, PGD steps for adversarial training, per-epoch validation). Training time and memory were
          logged during training on one RTX 5060 (8 GB). GPU time: batch of 1, bfloat16. CPU time: batch of 1, float32, 8 threads.
        </p>
      </section>

      <section className="card">
        <h2><Scan size={18} /> All models</h2>
        <div className="grid grid-2" style={{ gap: 14 }}>
          {ms.map((m) => (
            <div className="member model-card" key={m.version}>
              <div style={{ minWidth: 0, flex: 1 }}>
                <div className="name">{m.name} <span className="mono small muted">{m.version}</span></div>
                <div className="meta">{m.family} · {m.heatmap ? "with heatmap" : "no heatmap"}</div>
                <p className="small muted" style={{ margin: "6px 0 10px" }}>{m.description}</p>
                <button className="btn" onClick={() => use(m.version)} data-testid={`use-${m.version}`}><Scan size={16} /> Use in Inspect</button>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
