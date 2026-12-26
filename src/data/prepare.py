"""Step 1: inventory VisA PCB subsets, drop corrupt files, make leakage-free stratified splits.

Usage: python -m src.data.prepare --subsets pcb1 pcb2 pcb3 pcb4
Writes: data/index_<subset>.csv, splits/<subset>_{train,val,test}.txt,
        splits/<subset>_train_defect_{25,50,100}.txt, reports/data_inventory.md
Image ID = path relative to data/raw/VisA (e.g. pcb1/Data/Images/Normal/0000.JPG).
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

from src.utils import ROOT

VISA = ROOT / "data/raw/VisA"
SPLIT_SEED = 0
FRACS = {"train": 0.6, "val": 0.2, "test": 0.2}
THUMB = (64, 48)          # grayscale thumbnail used for similarity
LINK_PCTL = 1.0           # "very similar" = closest 1% of all pairs in the subset

# Near-duplicate rule. All boards in a subset are the same design shot in a fixed pose, so global
# similarity alone cannot separate "same board re-shot" from "identical board, same pose" (many
# unrelated pairs are as close as true re-shots). Re-shots seen by eye (pcb1 0042/0043, 0187/0188,
# pcb2 0442/0443) are always ADJACENT in capture order AND in the top-1% similarity. So we link a pair
# when both hold, and keep linked images in the same split.


def thumb(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L").resize(THUMB, Image.BILINEAR), np.float32).ravel()


def check_image(row) -> dict:
    """Fully decode image (and mask); return size + thumbnail, or the error."""
    try:
        with Image.open(VISA / row.image) as im:
            full_size = im.size
            im.draft("RGB", (im.width // 8, im.height // 8))  # fast JPEG decode for the thumbnail
            t = thumb(im)
        Image.open(VISA / row.image).load()  # catches truncated files
        if row.label != "normal":
            m = np.asarray(Image.open(VISA / row.mask))
            if m.max() == 0:
                return {"error": "empty mask"}
            if m.shape[:2] != full_size[::-1]:
                return {"error": f"mask size {m.shape[:2]} != image {full_size[::-1]}"}
        return {"width": full_size[0], "height": full_size[1], "thumb": t, "error": ""}
    except Exception as e:  # corrupt / missing file
        return {"error": f"{type(e).__name__}: {e}"}


def near_dup_groups(thumbs: np.ndarray, ids: pd.Series):
    """Link adjacent-in-capture-order pairs whose mean abs thumbnail difference is in the closest
    LINK_PCTL% of all pairs. Returns (group id per image, linked pairs, threshold)."""
    n = len(thumbs)
    T = thumbs.astype(np.float32)
    # ponytail: O(n^2) pairwise matrix, fine for ~1.1k images/subset
    dist = np.stack([np.abs(T - t).mean(1) for t in T])
    thr = float(np.percentile(dist[np.triu_indices(n, k=1)], LINK_PCTL))
    folder = ids.str.rsplit("/", n=1).str[0].values
    num = ids.str.extract(r"(\d+)\.\w+$")[0].astype(int).values
    pos = {(f, k): i for i, (f, k) in enumerate(zip(folder, num))}
    links = [(i, pos[(folder[i], num[i] + 1)]) for i in range(n)
             if (folder[i], num[i] + 1) in pos and dist[i, pos[(folder[i], num[i] + 1)]] <= thr]
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in links:
        parent[find(i)] = find(j)
    return np.array([find(i) for i in range(n)]), links, thr


def stratum(label: str) -> str:
    """normal / single defect type / 'multi' for combined defects (too rare to stratify alone)."""
    return label if "," not in label else "multi"


def split_groups(df: pd.DataFrame, rng) -> dict:
    """Stratified split at near-duplicate-group level, so duplicates never cross splits."""
    out = {}
    groups = df.groupby("group").agg(stratum=("stratum", "first"), ids=("image", list))
    for _, g in groups.groupby("stratum"):
        idx = rng.permutation(len(g))
        n = len(g)
        n_tr, n_va = round(n * FRACS["train"]), round(n * FRACS["val"])
        for k, sl in (("train", idx[:n_tr]), ("val", idx[n_tr:n_tr + n_va]), ("test", idx[n_tr + n_va:])):
            for ids in g.iloc[sl].ids:
                for i in ids:
                    out[i] = k
    return out


def scarcity_order(train_defects: pd.DataFrame, rng) -> list:
    """One stratified permutation of train defects; 25/50/100% are prefixes, so subsets are nested."""
    per = {s: list(rng.permutation(g.image.tolist())) for s, g in train_defects.groupby("stratum")}
    order, keys = [], sorted(per, key=lambda s: -len(per[s]))
    while any(per.values()):
        for s in keys:
            if per[s]:
                order.append(per[s].pop())
    return order


def prepare(subset: str) -> dict:
    rng = np.random.default_rng(SPLIT_SEED)
    df = pd.read_csv(VISA / subset / "image_anno.csv").fillna({"mask": ""})
    checks = pd.DataFrame([check_image(r) for r in df.itertuples()])
    df = pd.concat([df, checks], axis=1)
    corrupt = df[df.error != ""][["image", "error"]]
    df = df[df.error == ""].reset_index(drop=True)

    df["defect"] = (df.label != "normal").astype(int)
    df["stratum"] = df.label.map(stratum)
    df["group"], links, thr = near_dup_groups(np.stack(df.thumb.values), df.image)
    df["split"] = df.image.map(split_groups(df, rng))
    assert df.split.notna().all()

    # leakage check: no near-duplicate pair across splits
    s = df.split.values
    cross = [(i, j) for i, j in links if s[i] != s[j]]
    assert not cross, f"near-duplicate leakage: {cross[:5]}"

    (ROOT / "splits").mkdir(exist_ok=True)
    for k in FRACS:
        ids = sorted(df[df.split == k].image)
        (ROOT / f"splits/{subset}_{k}.txt").write_text("\n".join(ids) + "\n")
    order = scarcity_order(df[(df.split == "train") & (df.defect == 1)], rng)
    for pct in (25, 50, 100):
        keep = order[: round(len(order) * pct / 100)]
        (ROOT / f"splits/{subset}_train_defect_{pct}.txt").write_text("\n".join(sorted(keep)) + "\n")

    df.drop(columns=["thumb", "error"]).to_csv(ROOT / f"data/index_{subset}.csv", index=False)
    return {
        "subset": subset, "df": df, "corrupt": corrupt, "n_groups_merged": int((df.group.value_counts() > 1).sum()),
        "n_links": len(links), "link_thr": thr, "largest_group": int(df.group.value_counts().max()),
        "scarcity": {p: round(len(order) * p / 100) for p in (25, 50, 100)},
    }


def write_report(results: list) -> None:
    L = ["# Data inventory (VisA PCB subsets)", "",
         f"Generated by `python -m src.data.prepare`. Split seed {SPLIT_SEED}, "
         f"fractions {FRACS}, stratified by defect type ('multi' = several defect types on one image).",
         f"Near-duplicate rule: two images are linked when they are adjacent in capture order (consecutive "
         f"file numbers in the same folder) AND their mean absolute difference on {THUMB[0]}x{THUMB[1]} grayscale "
         f"thumbnails (0-255 scale) is within the closest {LINK_PCTL:g}% of all pairs in that subset. Linked images "
         "are kept in the same split (group-level split). Global similarity alone was rejected: every board is "
         "the same design in a fixed pose, so unrelated boards are often as similar as true re-shots.", ""]
    L += ["## Totals", "", "| Subset | Images kept | Normal | Defective | Corrupt removed | Resolution(s) |",
          "|---|---|---|---|---|---|"]
    for r in results:
        d = r["df"]
        res = ", ".join(f"{w}x{h}" for w, h in sorted(set(zip(d.width, d.height))))
        L.append(f"| {r['subset']} | {len(d)} | {(d.defect == 0).sum()} | {d.defect.sum()} | {len(r['corrupt'])} | {res} |")
    for r in results:
        d = r["df"]
        L += ["", f"## {r['subset']}", "", "### Counts by defect label and split", "",
              "| Label | train | val | test | total |", "|---|---|---|---|---|"]
        tab = pd.crosstab(d.label, d.split).reindex(columns=list(FRACS), fill_value=0)
        tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index]
        for lab, row in tab.iterrows():
            L.append(f"| {lab} | {row.train} | {row.val} | {row.test} | {row.sum()} |")
        tot = tab.sum()
        L.append(f"| **all** | {tot.train} | {tot.val} | {tot.test} | {tot.sum()} |")
        dt = Counter(t for lab in d.label if lab != "normal" for t in lab.split(","))
        L += ["", "Images containing each defect type (multi-label counted per type): "
              + ", ".join(f"{k} {v}" for k, v in dt.most_common()), "",
              f"Leakage check: {r['n_links']} linked pairs (threshold {r['link_thr']:.1f}) -> "
              f"{r['n_groups_merged']} groups, largest {r['largest_group']} images; "
              "no image ID or linked pair appears in two splits (asserted).", "",
              f"Data-scarcity subsets of TRAIN defects (nested): "
              + ", ".join(f"{p}% = {n}" for p, n in r["scarcity"].items()) + " images; normals unchanged.", ""]
        if len(r["corrupt"]):
            L += ["Removed files:", ""] + [f"- `{x.image}`: {x.error}" for x in r["corrupt"].itertuples()]
        else:
            L.append("Corrupt files: none (every image fully decoded; every anomaly mask non-empty and size-matched).")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/data_inventory.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["pcb1"])
    results = [prepare(s) for s in ap.parse_args().subsets]
    write_report(results)
    for r in results:
        print(r["subset"], r["df"].groupby("split").defect.agg(["count", "sum"]).to_dict(),
              "corrupt:", len(r["corrupt"]), "links:", r["n_links"], "groups:", r["n_groups_merged"], "largest:", r["largest_group"])
