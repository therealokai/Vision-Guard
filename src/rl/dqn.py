"""Phase 5 (BONUS): budgeted sequential tile inspection with DQN vs non-RL baselines.

python -m src.rl.dqn train     # 3 seeds main reward + sensitivity variants -> results/phase5/dqn_*/
python -m src.rl.dqn report    # reports/phase5_rl.md
Needs results/phase5/{tiles_meta.npz, patch_scores.npz, patch_info.json} from src.rl.tiles.
"""
import argparse
import json
import random
import time
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.phase1_report import md_table
from src.utils import ROOT

K = 16
A_PASS, A_FAIL, A_REFER = 16, 17, 18
MAIN = {"tile": 1.0, "correct": 10.0, "fa": 100.0, "fr": 20.0, "refer": 5.0}
SENS = {"fa50": {**MAIN, "fa": 50.0}, "fa200": {**MAIN, "fa": 200.0}, "tile0.5": {**MAIN, "tile": 0.5}, "tile2": {**MAIN, "tile": 2.0}}


class Data:
    def __init__(self):
        m = np.load(ROOT / "results/phase5/tiles_meta.npz", allow_pickle=True)
        self.images, self.y, self.sal = m["image"], m["defect"].astype(int), m["saliency"]
        self.S = np.load(ROOT / "results/phase5/patch_scores.npz")["scores"]
        self.info = json.loads((ROOT / "results/phase5/patch_info.json").read_text())
        self.tau = self.info["tau_fallback"]

    def rows(self, split):
        ids = set((ROOT / f"splits/pcb1_{split}.txt").read_text().split())
        return np.array([i for i, p in enumerate(self.images) if p in ids])


class Env:
    """One image per episode. The label is used ONLY to compute the terminal reward, never in the observation."""

    def __init__(self, data, R):
        self.d, self.R = data, R

    def reset(self, i):
        self.i, self.rev = i, np.zeros(K, bool)
        return self.obs()

    def p(self):
        return float(self.d.S[self.i][self.rev].max()) if self.rev.any() else 0.0

    def obs(self):
        s = np.where(self.rev, self.d.S[self.i], 0.0)
        return np.concatenate([self.d.sal[self.i], self.rev, s, [self.p(), 1 - self.rev.sum() / K]]).astype(np.float32)

    def valid(self):
        return np.concatenate([~self.rev, [True, True, True]])

    def terminal(self, a):
        y = self.d.y[self.i]
        if a == A_REFER:
            return -self.R["refer"], "REFER"
        if a == A_PASS:
            return (-self.R["fa"] if y == 1 else self.R["correct"]), "PASS"
        return (self.R["correct"] if y == 1 else -self.R["fr"]), "FAIL"

    def step(self, a):
        if a < K:
            assert not self.rev[a]
            self.rev[a] = True
            r = -self.R["tile"]
            if self.rev.all():  # mandatory fallback when the budget is exhausted
                rt, dec = self.terminal(A_FAIL if self.p() >= self.d.tau else A_PASS)
                return self.obs(), r + rt, True, dec
            return self.obs(), r, False, None
        r, dec = self.terminal(a)
        return self.obs(), r, True, dec


def qnet():
    return nn.Sequential(nn.Linear(2 * K + K + 2, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, K + 3))


def masked_argmax(q, valid):
    q = q.clone(); q[~valid] = -1e9
    return q.argmax(-1)


def train_dqn(data, R, seed, name, episodes=40000):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    env, rows = Env(data, R), data.rows("train")
    q, qt = qnet(), qnet(); qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), 1e-3)
    buf = deque(maxlen=50000); steps, scale, t0, log = 0, 100.0, time.perf_counter(), []
    for ep in range(episodes):
        eps = max(0.05, 1 - ep / (0.6 * episodes))
        o = env.reset(int(np.random.choice(rows))); done, ret = False, 0.0
        while not done:
            v = env.valid()
            if np.random.rand() < eps:
                a = int(np.random.choice(np.where(v)[0]))
            else:
                with torch.no_grad():
                    a = int(masked_argmax(q(torch.from_numpy(o)), torch.from_numpy(v)))
            o2, r, done, _ = env.step(a); ret += r
            buf.append((o, a, r / scale, o2, done, env.valid()))
            o = o2; steps += 1
            if len(buf) >= 1000:
                b = random.sample(buf, 128)
                O = torch.tensor(np.stack([x[0] for x in b])); Aa = torch.tensor([x[1] for x in b])
                Rr = torch.tensor([x[2] for x in b], dtype=torch.float32); O2 = torch.tensor(np.stack([x[3] for x in b]))
                D = torch.tensor([x[4] for x in b], dtype=torch.float32); V2 = torch.tensor(np.stack([x[5] for x in b]))
                with torch.no_grad():  # Double DQN target, invalid next actions masked, gamma = 1 (finite horizon)
                    a2 = masked_argmax(q(O2), V2)
                    tgt = Rr + (1 - D) * qt(O2).gather(1, a2[:, None])[:, 0]
                loss = nn.functional.smooth_l1_loss(q(O).gather(1, Aa[:, None])[:, 0], tgt)
                opt.zero_grad(); loss.backward(); opt.step()
            if steps % 500 == 0:
                qt.load_state_dict(q.state_dict())
        if ep % 1000 == 999:
            log.append({"episode": ep + 1, "eps": eps, "return": ret})
    out = ROOT / f"results/phase5/dqn_{name}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(q.state_dict(), out / "q.pt")
    (out / "train.json").write_text(json.dumps({"reward": R, "seed": seed, "episodes": episodes, "env_steps": steps,
                                                "train_time_s": time.perf_counter() - t0, "log": log}))
    return q


def run_policy(data, R, rows, choose):
    """choose(env, obs) -> action. Returns per-image records."""
    env, recs = Env(data, R), []
    for i in rows:
        o = env.reset(int(i)); done, ret, n = False, 0.0, 0
        while not done:
            a = choose(env, o); o, r, done, dec = env.step(a); ret += r; n += int(a < K)
        recs.append({"row": int(i), "y": int(data.y[i]), "decision": dec, "tiles": n, "return": ret})
    return pd.DataFrame(recs)


def dqn_chooser(q):
    def f(env, o):
        with torch.no_grad():
            return int(masked_argmax(q(torch.from_numpy(o)), torch.from_numpy(env.valid())))
    return f


def order_chooser(order_fn, k, tau):
    """Inspect the first k tiles of order_fn(env), then decide with the fallback rule."""
    def f(env, o):
        if env.rev.sum() < k:
            return int([t for t in order_fn(env) if not env.rev[t]][0])
        return A_FAIL if env.p() >= tau else A_PASS
    return f


def summarize(df, ms_patch, ms_thumb=0.0):
    d, n = df[df.y == 1], df[df.y == 0]
    return {"recall_fail_or_refer": float((d.decision != "PASS").mean()), "false_accepts": int((d.decision == "PASS").sum()),
            "false_rejects": int((n.decision == "FAIL").sum()), "refer_rate": float((df.decision == "REFER").mean()),
            "mean_tiles": float(df.tiles.mean()), "mean_return": float(df["return"].mean()),
            "est_ms_per_image": float(df.tiles.mean() * ms_patch + ms_thumb)}


def baselines(data, rows, R):
    rng = np.random.default_rng(0)
    perm = {int(i): rng.permutation(K) for i in rows}
    orders = {"random": lambda env: perm[env.i], "fixed raster": lambda env: range(K),
              "saliency-first": lambda env: np.argsort(-data.sal[env.i])}
    res = []
    for name, of in orders.items():
        for k in range(1, K + 1):
            s = summarize(run_policy(data, R, rows, order_chooser(of, k, data.tau)), data.info["ms_patch_call"])
            res.append({"policy": name, "k": k, **s})
    return pd.DataFrame(res)


def full_image_baseline(rows, data):
    """robust CNN on the full image, one pass, its own threshold (and REFER band) from the registry."""
    v = "robust_v1" if (ROOT / "models/registry/robust_v1/model.json").exists() else "baseline_v1"
    card = json.loads((ROOT / f"models/registry/{v}/model.json").read_text())
    from src.attacks.run import load_model, service_scores
    from src.data.cache import VISA, read_rgb
    net, thr = load_model(card["source_run"])
    sc = np.concatenate([service_scores(net, [read_rgb(VISA / data.images[i]) for i in rows[j:j + 16]]) for j in range(0, len(rows), 16)])
    y = data.y[rows]
    dec = np.where(sc >= thr, "FAIL", "PASS")
    return v, {"recall_fail_or_refer": float((dec[y == 1] != "PASS").mean()), "false_accepts": int((dec[y == 1] == "PASS").sum()),
               "false_rejects": int((dec[y == 0] == "FAIL").sum()), "refer_rate": 0.0, "mean_tiles": None,
               "est_ms_per_image": data.info["ms_full_image_call"]}


def train_all():
    data = Data()
    for s in range(3):
        train_dqn(data, MAIN, s, f"main_s{s}"); print("dqn main seed", s, "done", flush=True)
    for name, R in SENS.items():
        train_dqn(data, R, 0, f"sens_{name}"); print("dqn", name, "done", flush=True)


def load_q(name):
    q = qnet(); q.load_state_dict(torch.load(ROOT / f"results/phase5/dqn_{name}/q.pt")); return q.eval()


def evaluate(split="val"):
    data = Data()
    rows = data.rows(split)
    ms = data.info["ms_patch_call"]
    main = [summarize(run_policy(data, MAIN, rows, dqn_chooser(load_q(f"main_s{s}"))), ms) for s in range(3)]
    sens = {n: summarize(run_policy(data, R, rows, dqn_chooser(load_q(f"sens_{n}"))), ms) for n, R in SENS.items()}
    base = baselines(data, rows, MAIN)
    fv, full = full_image_baseline(rows, data)
    return data, rows, main, sens, base, fv, full


def report():
    data, rows, main, sens, base, fv, full = evaluate("val")
    m = pd.DataFrame(main)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for name, g in base.groupby("policy"):
        ax[0].plot(g.k, g.false_accepts, marker=".", label=name); ax[1].plot(g.k, g.mean_return, marker=".", label=name)
    for k_, a_ in enumerate(ax):
        a_.scatter(m.mean_tiles, m.false_accepts if k_ == 0 else m.mean_return, color="k", marker="*", s=120, label="DQN (3 seeds)", zorder=5)
        a_.set_xlabel("tiles inspected per image"); a_.grid(alpha=0.3)
    ax[0].axhline(full["false_accepts"], color="gray", ls="--", label=f"full-image CNN ({fv})")
    ax[0].set_ylabel(f"missed defects (of {int(data.y[rows].sum())})"); ax[1].set_ylabel("mean reward per image")
    ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(ROOT / "reports/figures/phase5_rl.png", dpi=85); plt.close(fig)
    # equal-recall comparison: fewest tiles at which each baseline has no more missed defects than DQN (mean)
    fa_dqn = m.false_accepts.mean()
    eq = []
    for name, g in base.groupby("policy"):
        ok = g[g.false_accepts <= fa_dqn]
        eq.append({"policy": name, "tiles needed for ≤ DQN misses": int(ok.k.min()) if len(ok) else "never",
                   "false rejects there": int(ok.iloc[0].false_rejects) if len(ok) else "-"})
    eq = pd.DataFrame(eq)
    rows_tab = [{"Policy": "DQN (main reward, 3 seeds)", **{k: f"{m[k].mean():.2f} ± {m[k].std():.2f}" for k in m.columns}},
                {"Policy": f"Full-image CNN ({fv})", **{k: ("-" if v is None else f"{v:.2f}") for k, v in full.items()}}]
    for name, g in base.groupby("policy"):
        for k in (2, 4, 8, 16):
            r = g[g.k == k].iloc[0]
            rows_tab.append({"Policy": f"{name}, k={k}", **{c: f"{r[c]:.2f}" for c in m.columns}})
    tab = pd.DataFrame(rows_tab)
    st = pd.DataFrame([{"Variant": n, **{k: f"{v:.2f}" for k, v in s.items()}} for n, s in sens.items()])
    info = data.info
    pre = (ROOT / "reports/phase5_preregistration.md").read_text()
    L = [pre.replace("# Phase 5 (BONUS) — RL budgeted inspection: hypothesis and protocol",
                     "# Phase 5 (BONUS) — RL budgeted inspection (pcb1)\n\n## Hypothesis and protocol"), "",
         "## Patch detector", "",
         f"Initialised from `{info['init']}`. Tile-level validation AUROC {info['tile_level_val']['auroc']:.3f}, "
         f"PR-AUC {info['tile_level_val']['pr_auc']:.3f}. Image-level (max over 16 tiles) validation AUROC "
         f"{info['image_level_val_maxpool']['auroc']:.3f}; out-of-fold TRAIN AUROC {info['image_level_train_oof_maxpool']['auroc']:.3f}. "
         f"Fallback threshold τ = {info['tau_fallback']:.3f}.", "",
         f"**Measured compute (batch 1, GPU, synchronized):** one patch call {info['ms_patch_call']:.2f} ms; one full-image "
         f"call {info['ms_full_image_call']:.2f} ms. So inspecting more than "
         f"{info['ms_full_image_call'] / info['ms_patch_call']:.1f} tiles costs more GPU time than one full-image pass.", "",
         f"## Results (validation, {len(rows)} images, {int(data.y[rows].sum())} defective)", "",
         "recall = defective boards not passed (FAIL or REFER); est. ms = tiles × patch-call time (thumbnail cost ignored).", "",
         md_table(tab, list(tab.columns)), "", "![rl](figures/phase5_rl.png)", "",
         "### Equal-recall comparison (vs DQN mean missed defects)", "", md_table(eq, list(eq.columns)), "",
         "### Reward sensitivity (DQN, seed 0, one factor changed at a time)", "", md_table(st, list(st.columns)), ""]
    c = ROOT / "reports/phase5_conclusion.md"
    L += [c.read_text() if c.exists() else "## Conclusion\n\n_Not written yet._", ""]
    (ROOT / "reports/phase5_rl.md").write_text("\n".join(L))
    print(tab.to_string()); print(eq.to_string()); print(st.to_string()); print(json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "report"])
    {"train": train_all, "report": report}[ap.parse_args().what]()
