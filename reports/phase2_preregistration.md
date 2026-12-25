# Phase 2 hypothesis and protocol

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
