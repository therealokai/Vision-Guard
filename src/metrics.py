"""Detection metrics. Positive class = defective. False accept = defective predicted normal."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

COST_FA, COST_FR = 5.0, 1.0  # missed defect costs 5x a false reject (same ratio as brief's RL reward: -100 vs -20)


def at_threshold(y, s, t) -> dict:
    y, s = np.asarray(y).astype(int), np.asarray(s)
    p = (s >= t).astype(int)
    tp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 1)).sum())
    fp, tn = int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 0)).sum())
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    spec = tn / max(tn + fp, 1)
    return {
        "threshold": float(t), "recall": rec, "false_accept_rate": fn / max(tp + fn, 1),
        "false_reject_rate": fp / max(tn + fp, 1), "precision": prec,
        "f1": 2 * prec * rec / max(prec + rec, 1e-12), "balanced_accuracy": (rec + spec) / 2,
        "cost_per_image": (COST_FA * fn + COST_FR * fp) / len(y),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
    }


def choose_threshold(y, s) -> float:
    """Minimize expected cost COST_FA*FN + COST_FR*FP on VALIDATION. Ties -> lower threshold (safer).
    Candidates are MIDPOINTS between consecutive distinct scores, so no validation image sits exactly on
    the threshold (a threshold equal to a defect's score has zero margin and flips on rounding)."""
    u = np.unique(np.asarray(s, np.float64))
    cands = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    costs = [at_threshold(y, s, t)["cost_per_image"] for t in cands]
    return float(cands[int(np.argmin(costs))])


def ranking(y, s) -> dict:
    return {"auroc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s))}


def bootstrap_ci(y, s, t, n=1000, seed=0) -> dict:
    """95% CI over images (resampled with replacement) for recall, AUROC, PR-AUC at fixed threshold t."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    out = {"recall": [], "auroc": [], "pr_auc": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out["recall"].append(at_threshold(y[i], s[i], t)["recall"])
        r = ranking(y[i], s[i])
        out["auroc"].append(r["auroc"]); out["pr_auc"].append(r["pr_auc"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def full_report(y, s, t) -> dict:
    return {**at_threshold(y, s, t), **ranking(y, s), "ci95": bootstrap_ci(y, s, t)}


if __name__ == "__main__":  # self-check
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.6, 0.5, 0.9])
    m = at_threshold(y, s, 0.5)
    assert m["confusion"] == {"tp": 2, "fn": 0, "fp": 1, "tn": 3} and m["recall"] == 1.0
    assert abs(m["false_reject_rate"] - 0.25) < 1e-9 and m["false_accept_rate"] == 0
    # cost rule must prefer catching the 0.5 defect (cost 5) over avoiding the 0.6 false reject (cost 1)
    t = choose_threshold(y, s)
    assert 0.3 < t < 0.5 and t not in s  # catches the 0.5 defect, threshold strictly between scores
    print("metrics self-check OK")
