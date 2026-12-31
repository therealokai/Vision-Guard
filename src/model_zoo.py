"""Register every Phase 1 model as a selectable service version and measure the numbers for the web comparison page.

python -m src.model_zoo            # register missing versions + write models/registry/compare.json

Registration uses the same rule as baseline_v1: the seed with the MEDIAN validation PR-AUC (not the best one).
Weights are not copied into git: each card's `weights` points at the trained checkpoint, which the service downloads
from Hugging Face when it is missing (SHA-256 checked against the card).

Numbers in compare.json:
  measured  - params, file size, validation (3 seeds) and test metrics (read from the Step 9 results; the test set is
              NOT re-run), GPU training time and memory (logged during training), CPU latency (timed here).
  computed  - FLOPs: per-image forward / forward+backward FLOPs are counted with torch's FlopCounterMode on the real
              networks, then multiplied by the training schedule in the saved config (steps, batch, epochs, PGD steps,
              per-epoch validation). SVM: kernel FLOPs = 2 x support vectors x feature dims per image; training =
              2 x n_train^2 x dims per C value in the grid (kernel matrix), the dominant term of the SMO solver.
"""
import hashlib
import json
import pickle
import shutil
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode

from src.models.nets import Net
from src.phase1_report import best_seed
from src.utils import ROOT

REG = ROOT / "models/registry"
N_VAL = 217
INFO = {  # version -> (name, family label, one-line description)
    "robust_v1": ("ResNet-18 robust (deployed)", "Adversarially trained CNN + GAN data",
                  "ResNet-18 fully fine-tuned with PGD adversarial training (eps 4/255) and GAN-made defect images; "
                  "temperature-calibrated with a REFER band. The only model that keeps catching defects under attack."),
    "baseline_v1": ("ResNet-18 full fine-tune", "Transfer learning, all layers trained",
                    "ImageNet ResNet-18 with every layer fine-tuned on pcb1. Best clean accuracy of the CNNs; "
                    "rollback model. Not robust to adversarial noise."),
    "r18_partial_v1": ("ResNet-18 partial fine-tune", "Transfer learning, layer4 + head trained",
                       "ImageNet ResNet-18 with only the last residual block and the head trained."),
    "r18_frozen_v1": ("ResNet-18 frozen", "Transfer learning, linear head only",
                      "ImageNet ResNet-18 used as a fixed feature extractor; only a linear head is trained."),
    "r50_frozen_v1": ("ResNet-50 frozen", "Transfer learning, linear head only",
                      "ImageNet ResNet-50 (deeper backbone) as a fixed feature extractor; only a linear head is trained."),
    "scratch_v1": ("Small CNN from scratch", "CNN, random initialisation",
                   "Five-block CNN (0.6 M parameters) trained from random weights on pcb1 only."),
    "svm_v1": ("HOG + SVM (classical)", "Hand-made features + RBF SVM",
               "HOG edges + HSV colour histogram, standard-scaled, RBF-kernel SVM. CPU only, no GPU needed. "
               "No heatmap (not a neural network)."),
}
PHASE1 = {"r18_partial_v1": "r18_partial", "r18_frozen_v1": "r18_frozen", "r50_frozen_v1": "r50_frozen",
          "scratch_v1": "scratch", "svm_v1": "svm"}
ORDER = ["robust_v1", "baseline_v1", "r18_partial_v1", "r18_frozen_v1", "r50_frozen_v1", "scratch_v1", "svm_v1"]


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def register(version, name):
    dst = REG / version
    if (dst / "model.json").exists():
        return
    seed = best_seed("phase1", name)
    src = ROOT / f"results/phase1/{name}/seed{seed}"
    w = src / ("model.pkl" if name == "svm" else "model.pt")
    m = json.loads((src / "metrics.json").read_text())
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    dst.mkdir(parents=True)
    shutil.copy(ROOT / "configs/preprocess.yaml", dst / "preprocess.yaml")
    card = {"version": version, "arch": cfg.get("arch", "svm"), "family": "P1", "source_run": str(src.relative_to(ROOT)),
            "seed": seed, "weights": str(w.relative_to(ROOT)), "threshold": m["threshold"],
            "threshold_rule": "min 5*FN + 1*FP on pcb1 validation", "temperature": 1.0, "products": ["pcb1"],
            "pixel_scale": [0, 1], "sha256_model": sha256(w)}
    (dst / "model.json").write_text(json.dumps(card, indent=2))
    (dst / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (dst / "metrics.json").write_text(json.dumps({k: v for k, v in m.items() if k != "history"}, indent=2))
    print(f"registered {version} <- {src.relative_to(ROOT)}")


def flops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


def cnn_flops(arch):
    """Per-image FLOPs: eval forward, training forward+backward (weights that train), input-gradient pass (PGD)."""
    net = Net(arch, pretrained=False)
    x = torch.rand(1, 3, 384, 384)
    net.eval()
    fwd = flops(lambda: net(x))
    net.train()
    train = flops(lambda: net(x).sum().backward())
    net.zero_grad()
    net.eval()
    xi = x.clone().requires_grad_(True)
    inp = flops(lambda: net(xi).sum().backward())
    return fwd, train, inp


def train_flops(cfg, ops, f):
    fwd, train, inp = f
    steps = ops.get("optimizer_steps") or cfg["epochs"] * int(np.ceil(ops["n_train"] / cfg["batch_size"]))
    samples = steps * cfg["batch_size"]
    adv = cfg.get("adv")
    per_sample = 2 * train + adv["steps"] * inp if adv else train  # adv: clean + adversarial loss, PGD-k input grads
    val = cfg["epochs"] * N_VAL * (fwd + (10 * inp if adv else 0))  # per-epoch validation (+ PGD-10 for selection)
    return samples * per_sample + val


def cpu_ms(score, x, n=20):
    torch.set_num_threads(8)
    with torch.no_grad():
        for _ in range(3):
            score(x)
        t = time.perf_counter()
        for _ in range(n):
            score(x)
    return (time.perf_counter() - t) * 1000 / n


def robust_at_test(target, thr):
    d = pd.read_csv(ROOT / "results/test/attacks/scores.csv")
    a = d[(d.target == target) & (d.attack == "pgd10") & (d.eps255 == 2)]
    pos, neg = a[a.y == 1], a[a.y == 0]
    return {"recall": float((pos.score >= thr).mean()), "false_reject_rate": float((neg.score >= thr).mean())}


def entry(version, test_runs):
    from src.service.registry import load
    card = json.loads((REG / version / "model.json").read_text())
    src = card["source_run"]
    cfg = yaml.safe_load((ROOT / src / "config.yaml").read_text())
    m = json.loads((ROOT / src / "metrics.json").read_text())
    ops = m["ops"]
    fam_dir = (ROOT / src).parent
    val = [json.loads((fam_dir / f"seed{s}/metrics.json").read_text()) for s in (0, 1, 2)]
    wpath = ROOT / card.get("weights", f"models/registry/{version}/model.pt")
    lm = load(version, device="cpu")
    x = torch.rand(1, 3, 384, 384)
    if card["arch"] == "svm":
        pipe = pickle.loads(wpath.read_bytes())
        n_sv, dims = pipe[-1].support_vectors_.shape
        n_c = len(cfg["C_grid"])
        f_inf, f_train = 2 * n_sv * dims, n_c * 2 * ops["n_train"] ** 2 * dims
        params, trainable = int(n_sv * dims + 2 * dims), None
    else:
        f = cnn_flops(card["arch"])
        f_inf, f_train = f[0], train_flops(cfg, ops, f)
        params, trainable = ops["params_total"], ops["params_trainable"]
    t = test_runs[src]
    target = {"baseline_v1": "P1_s2", "robust_v1": "P4G_s2"}.get(version)
    name, fam, desc = INFO[version]
    return {
        "version": version, "name": name, "family": fam, "description": desc, "arch": card["arch"],
        "seed": card["seed"], "source_run": src, "heatmap": card["arch"] != "svm",
        "decision": "PASS / REFER / FAIL (calibrated)" if "refer_band" in card else "PASS / FAIL (one threshold)",
        "params": params, "params_trainable": trainable, "size_mb": wpath.stat().st_size / 2**20,
        "gflops_per_image": f_inf / 1e9, "train_pflops": f_train / 1e15,
        "train_time_s": ops["train_time_s"], "train_peak_gpu_mb": ops.get("train_peak_gpu_mb") or 0,
        "train_device": "CPU" if card["arch"] == "svm" else "GPU (RTX 5060 8 GB)",
        "epochs": cfg.get("epochs"), "n_train": ops["n_train"], "adversarial_training": bool(cfg.get("adv")),
        "gpu_ms_per_image": None if card["arch"] == "svm" else ops["infer_ms_per_image"],
        "cpu_ms_per_image": cpu_ms(lm.det.score, x),
        "val_pr_auc_mean": float(np.mean([v["pr_auc"] for v in val])), "val_pr_auc_std": float(np.std([v["pr_auc"] for v in val])),
        "test": {k: t[k] for k in ("recall", "false_reject_rate", "precision", "f1", "auroc", "pr_auc", "cost_per_image")},
        "test_pgd2": robust_at_test(target, card["threshold"]) if target else None,
    }


def main():
    for v, n in PHASE1.items():
        register(v, n)
    test_runs = json.loads((ROOT / "results/test/classifiers.json").read_text())["runs"]
    rows = [entry(v, test_runs) for v in ORDER]
    for r in rows:
        print(f"{r['version']:15s} {r['gflops_per_image']:8.2f} GFLOP/img  train {r['train_pflops']:8.3f} PFLOP  "
              f"{r['size_mb']:6.1f} MB  cpu {r['cpu_ms_per_image']:6.1f} ms  test PR-AUC {r['test']['pr_auc']:.3f}")
    (REG / "compare.json").write_text(json.dumps({"note": __doc__.split("Numbers in compare.json:")[1].strip(),
                                                   "models": rows}, indent=2))


if __name__ == "__main__":
    main()
