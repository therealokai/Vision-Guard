# Phase 2 — GAN augmentation (pcb1)

## Hypothesis and protocol

Written 2026-12-25, before any GAN was trained and before any G0/G1/G2 detector was run.

**Disclosure — already known when this was written:** all Phase 1 results (`reports/phase1.md`; ResNet-18
full fine-tuning is near-perfect on pcb1 validation at 100% training data), and the defect size statistics
of pcb1 TRAIN masks at 384 px (median component 14 px, 93% fit in 64×64). No synthetic image had been
generated.

**Hypothesis H2.** With scarce defect data (25% of training defects = 14 images), adding audited GAN
defect patches composited onto normal boards (G2) raises validation PR-AUC above ordinary augmentation
alone (G1) by more than one seed standard deviation. At 100% data, G2 shows **no** measurable gain over G1
(ceiling effect from Phase 1). Falsified if, at 25%, mean PR-AUC of G2 ≤ G1, or the gain is within one std.

**H2-null we take seriously.** The brief warns that synthetic data can *hurt* when artifacts teach wrong
cues. A drop of G2 below G1 is a valid, reportable result.

**Ablation (3 arms × 3 data levels × 3 seeds = 27 detector runs).**

| Arm | Training data |
|---|---|
| G0 | real training images, no augmentation |
| G1 | real + ordinary augmentation (h/v flips, brightness ±0.1, contrast 0.85–1.15, shift ≤16 px) |
| G2 | G1 + audited synthetic defects (2 synthetic per real training defect at that level) |

Data levels: `splits/pcb1_train_defect_{25,50,100}.txt` (normals always 100%).

**Fixed protocol.**
- Detector: same architecture and hyper-parameters as baseline_v1 (ResNet-18 full fine-tune, lr 1e-4,
  30 epochs, batch 16, class-weighted BCE, bf16).
- *Matched compute:* every arm runs the same number of optimizer steps per epoch
  (= ceil(real training images / batch size)), so G2 does not get extra steps from extra images.
- *Leakage rules:* the GAN for a data level is trained **only** on that level's training defect images;
  synthetic defects are composited only onto TRAIN normal boards; validation is real images only.
- GAN: DCGAN on 64×64 patches with 4 channels (RGB + defect mask), one GAN per data level, GAN seed 0
  only (compute limit; disclosed). Differentiable augmentation on the discriminator input to fight
  overfitting with very few patches.
- Audit before use (`reports/gan_quality_audit.md`): mask must be non-trivial; nearest-neighbour distance
  to training patches must not be below the train-to-train nearest-neighbour 5th percentile (memorization);
  diversity compared with real patches; visual check of a sample grid, recorded per sample.
- Model selection + threshold exactly as Phase 1 (best validation PR-AUC epoch, 5:1 cost rule).
- Report: per-arm × level table (mean ± std, bootstrap CI), per-defect-type recall on validation (counts
  are tiny: ~3 per type, reported with counts), and selection of the best detector on **validation**,
  never on synthetic accuracy.


GAN details and the quality audit: [`gan_quality_audit.md`](gan_quality_audit.md).

## Results (validation, real images only, 3 seeds, mean ± std)

| Model | Recall | False-accept | False-reject | Precision | F1 | AUROC | PR-AUC | PR-AUC 95% CI | Cost/img |
|---|---|---|---|---|---|---|---|---|---|
| G0 real only — 25% defects | 0.952 ± 0.000 | 0.048 ± 0.000 | 0.019 ± 0.005 | 0.846 ± 0.033 | 0.896 ± 0.019 | 0.989 ± 0.005 | 0.952 ± 0.007 | [0.873, 1.000] | 0.040 ± 0.004 |
| G1 real + ordinary aug — 25% defects | 0.937 ± 0.059 | 0.063 ± 0.059 | 0.034 ± 0.002 | 0.746 ± 0.024 | 0.830 ± 0.038 | 0.986 ± 0.008 | 0.913 ± 0.040 | [0.808, 0.980] | 0.061 ± 0.030 |
| G2 G1 + audited GAN — 25% defects | 0.921 ± 0.022 | 0.079 ± 0.022 | 0.027 ± 0.017 | 0.799 ± 0.099 | 0.851 ± 0.050 | 0.977 ± 0.006 | 0.924 ± 0.003 | [0.822, 0.997] | 0.063 ± 0.006 |
| G0 real only — 50% defects | 0.952 ± 0.000 | 0.048 ± 0.000 | 0.009 ± 0.005 | 0.925 ± 0.039 | 0.938 ± 0.020 | 0.993 ± 0.003 | 0.969 ± 0.006 | [0.903, 1.000] | 0.031 ± 0.004 |
| G1 real + ordinary aug — 50% defects | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.037 ± 0.002 | 0.741 ± 0.012 | 0.851 ± 0.008 | 0.996 ± 0.001 | 0.969 ± 0.008 | [0.911, 1.000] | 0.034 ± 0.002 |
| G2 G1 + audited GAN — 50% defects | 0.984 ± 0.022 | 0.016 ± 0.022 | 0.024 ± 0.002 | 0.816 ± 0.017 | 0.892 ± 0.018 | 0.996 ± 0.002 | 0.972 ± 0.010 | [0.921, 1.000] | 0.029 ± 0.012 |
| G0 real only — 100% defects | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.003 ± 0.002 | 0.970 ± 0.021 | 0.984 ± 0.011 | 1.000 ± 0.000 | 0.998 ± 0.002 | [0.988, 1.000] | 0.003 ± 0.002 |
| G1 real + ordinary aug — 100% defects | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.017 ± 0.005 | 0.864 ± 0.034 | 0.927 ± 0.020 | 0.998 ± 0.000 | 0.987 ± 0.003 | [0.953, 1.000] | 0.015 ± 0.004 |
| G2 G1 + audited GAN — 100% defects | 0.984 ± 0.022 | 0.016 ± 0.022 | 0.005 ± 0.004 | 0.956 ± 0.036 | 0.969 ± 0.010 | 0.998 ± 0.001 | 0.990 ± 0.007 | [0.963, 1.000] | 0.012 ± 0.008 |

### Paired differences (same seed)

| Level | Comparison | ΔPR-AUC per seed | ΔPR-AUC mean ± std | ΔRecall mean |
|---|---|---|---|---|
| 25% | G1 − G0 | +0.011, -0.094, -0.032 | -0.038 ± 0.043 | -0.016 |
| 25% | G2 − G1 | -0.033, +0.065, +0.000 | +0.011 ± 0.041 | -0.016 |
| 25% | G2 − G0 | -0.022, -0.029, -0.031 | -0.027 ± 0.004 | -0.032 |
| 50% | G1 − G0 | -0.015, -0.003, +0.017 | -0.000 ± 0.013 | +0.048 |
| 50% | G2 − G1 | +0.020, +0.011, -0.021 | +0.004 ± 0.017 | -0.016 |
| 50% | G2 − G0 | +0.005, +0.008, -0.004 | +0.003 ± 0.005 | +0.032 |
| 100% | G1 − G0 | -0.008, -0.014, -0.009 | -0.011 ± 0.002 | +0.000 |
| 100% | G2 − G1 | -0.011, +0.007, +0.012 | +0.003 ± 0.010 | -0.016 |
| 100% | G2 − G0 | -0.019, -0.007, +0.002 | -0.008 ± 0.009 | -0.016 |

### Recall per defect type (caught / total, pooled over 3 seeds; ~3 images per type per seed)

| Arm | bent | melt | missing | multi | scratch |
|---|---|---|---|---|---|
| G0 real only — 25% defects | 9/9 | 27/27 | 12/12 | 3/6 | 9/9 |
| G1 real + ordinary aug — 25% defects | 9/9 | 26/27 | 9/12 | 6/6 | 9/9 |
| G2 G1 + audited GAN — 25% defects | 9/9 | 27/27 | 7/12 | 6/6 | 9/9 |
| G0 real only — 50% defects | 9/9 | 27/27 | 12/12 | 3/6 | 9/9 |
| G1 real + ordinary aug — 50% defects | 9/9 | 27/27 | 12/12 | 6/6 | 9/9 |
| G2 G1 + audited GAN — 50% defects | 9/9 | 27/27 | 11/12 | 6/6 | 9/9 |
| G0 real only — 100% defects | 9/9 | 27/27 | 12/12 | 6/6 | 9/9 |
| G1 real + ordinary aug — 100% defects | 9/9 | 27/27 | 12/12 | 6/6 | 9/9 |
| G2 G1 + audited GAN — 100% defects | 9/9 | 27/27 | 11/12 | 6/6 | 9/9 |

### Training cost

| Model | Train s | Train GPU MB |
|---|---|---|
| G0 real only — 25% defects | 62 | 863 |
| G1 real + ordinary aug — 25% defects | 65 | 862 |
| G2 G1 + audited GAN — 25% defects | 65 | 861 |
| G0 real only — 50% defects | 63 | 862 |
| G1 real + ordinary aug — 50% defects | 66 | 861 |
| G2 G1 + audited GAN — 50% defects | 66 | 861 |
| G0 real only — 100% defects | 65 | 863 |
| G1 real + ordinary aug — 100% defects | 68 | 862 |
| G2 G1 + audited GAN — 100% defects | 69 | 861 |

All arms at one level take the same number of optimizer steps (matched compute). The GAN itself adds its training time (see audit) once per level.

## Selection (validation only, never synthetic accuracy)

Best detector by the Phase 1 rule (lowest cost → highest PR-AUC): **G0 real only — 100% defects**. Best per level: 25% → `G0_L25`, 50% → `G2_L50`, 100% → `G0_L100`.

## Conclusion

**H2 is falsified.** At 25% of the training defects (14 images), adding audited GAN defects (G2) does not
beat ordinary augmentation (G1): ΔPR-AUC = +0.011 ± 0.041, and the sign changes between seeds
(−0.033, +0.065, 0.000). Against no augmentation (G0), G2 is *worse* in all three seeds
(−0.027 ± 0.004). At 50% and 100% there is no measurable difference either way (all paired differences
within ±0.02), which matches the predicted ceiling at 100%.

**Ordinary augmentation does not help either** (not predicted). G1 is below G0 at 25% (−0.038 ± 0.043) and
slightly but consistently below at 100% (−0.011 ± 0.002, all seeds negative). Proposed explanation, *not
tested*: VisA pcb1 is captured with a fixed camera, pose and lighting, and validation shares those
conditions, so invariance to brightness, contrast and shifts buys nothing; meanwhile the shift is
implemented with `torch.roll`, which wraps pixels around the border and creates artificial edges. A clean
test would be an ablation of each transform (future work).

**Per defect type (very small counts — hypothesis only).** At 25%, recall on *missing* components drops
from 12/12 (G0) to 9/12 (G1) to 7/12 (G2), while bent / melt / scratch stay at 100%. A missing component is
an *absence*; the GAN generates *additive* defects (blobs, strokes, bent pins), so synthetic data may push
the detector toward "something was added" cues. G0 misses half the multi-defect images at 25% and 50%
(3/6), which G1 and G2 catch (6/6) — the only per-type gain from augmentation.

**Why the GAN probably did not help** (linked to the audit, `gan_quality_audit.md`): patch type and paste
location are sampled independently; many patches carry a streak texture; composites are small and faint;
and the real detector is already strong even with 14 defects (G0 PR-AUC 0.952), so there is little room.

**Decision.** By the selection rule on validation, the best detector is **G0 at 100%** (no augmentation),
equal to baseline_v1 within noise. **GAN augmentation is not adopted for the product**, as the brief
requires when it does not improve real-data performance. G2 at 100% (`results/phase2/G2_L100`) is kept as
the "GAN-augmented CNN (P2)" for Phase 3 and Phase 4, because the research question also asks whether GAN
augmentation changes *adversarial robustness* — that part is still open.

**Cost.** One GAN per level: 4–5 min training + ~1 min audit/compositing on the RTX 5060; detector training
time is matched across arms by design.

**Limitations.** One GAN seed per level; synthetic:real ratio fixed at 2:1 (pre-registered, not tuned);
visual review by the AI assistant pending human confirmation; ~4 validation images per defect type.

