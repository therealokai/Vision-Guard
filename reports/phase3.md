# Phase 3 — Adversarial attack evaluation (pcb1)

## Hypothesis and protocol

Written 2026-12-25, before any attack was implemented or run.
**Disclosure — already known:** all Phase 1 and Phase 2 results (both target model families are
near-perfect on clean validation data). No adversarial result had been seen.

**Hypothesis H3.** Both undefended detectors — the Phase 1 model (ResNet-18 full FT) and the
GAN-augmented model (Phase 2 G2 at 100%) — are highly vulnerable: under white-box PGD at ε = 4/255, recall
on defective boards falls below 0.5. Falsified if mean recall at ε = 4/255 stays ≥ 0.5.

**H3b (research question, robustness half).** GAN augmentation does not change robustness: the recall-vs-ε
curves of P1 and P2 differ by less than the seed spread at every ε. Falsified if P2 is outside P1's
mean ± 2 std at two or more ε values (either direction).

**H3c.** Transfer attacks are much weaker than white-box: at ε = 8/255, recall under transfer stays above
white-box recall at ε = 2/255.

**Protocol.**
- Targets: P1 = `results/phase1/r18_full/seed{0,1,2}` (seed 2 = baseline_v1); P2 = `results/phase2/G2_L100/seed{0,1,2}`.
  Each with its own frozen validation threshold. 3 trained models per family → mean ± std.
- Attacks (untargeted, toward the opposite class, loss = BCE with the true label, maximised):
  FGSM; PGD-10 (step ε/4, uniform random start); PGD-50 at ε = 4/255 as a convergence check
  (if PGD-50 is much stronger than PGD-10, PGD-10 is under-reported).
- Budgets ε ∈ {1, 2, 4, 8}/255, L∞, full-resolution [0, 1], rounded to uint8, evaluated through the real
  OpenCV preprocessing (see `threat_model.md`).
- Transfer: PGD-10 crafted on surrogates (ResNet-18 full FT Phase 1 seed 0; scratch CNN Phase 1 seed 0),
  evaluated on every target except the surrogate itself.
- Metrics: recall and false-accept rate on attacked defective images; false-reject rate on attacked normal
  images; clean values for reference. Plot robustness vs ε. Gallery: original / adversarial / amplified
  difference. Failure analysis: which defect types flip first, Grad-CAM before/after.


Threat model: [`threat_model.md`](threat_model.md). Code: `src/attacks/` (`python -m src.attacks.run`, then `python -m src.phase3_report`). Raw per-image scores: `results/phase3/scores.csv`.

## Implementation checks

- The differentiable resize used for gradients reproduces `cv2.resize(INTER_AREA)` to 2.4e-7 (float) and ≤1 grey level after uint8 rounding.
- Every adversarial image satisfies ‖δ‖∞ ≤ ε (asserted) and is rounded to uint8 before scoring.
- Clean scores through the real service path match the Phase 1 validation scores within 0.002.
- ε = 1/255 is the **smallest possible** digital change to an 8-bit image (anything smaller rounds away).

## Results (pcb1 validation: 21 defective, 196 good; mean ± std over 3 trained models per family)

| Attack | ε | P1 recall | P1 false-accept | P1 false-reject | P1 n models | P2 recall | P2 false-accept | P2 false-reject | P2 n models |
|---|---|---|---|---|---|---|---|---|---|
| clean | - | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 3 | 0.98 ± 0.03 | 0.02 ± 0.03 | 0.01 ± 0.01 | 3 |
| FGSM | 1/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 | 0.13 ± 0.10 | 0.87 ± 0.10 | 1.00 ± 0.00 | 3 |
| FGSM | 2/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 | 0.03 ± 0.05 | 0.97 ± 0.05 | 1.00 ± 0.00 | 3 |
| FGSM | 4/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 | 0.08 ± 0.10 | 0.92 ± 0.10 | 1.00 ± 0.00 | 3 |
| FGSM | 8/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 | 0.65 ± 0.56 | 0.35 ± 0.56 | 1.00 ± 0.00 | 3 |
| PGD-10 | 1/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 |
| PGD-10 | 2/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 |
| PGD-10 | 4/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 |
| PGD-10 | 8/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 |
| PGD-50 | 4/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3 |
| Transfer, surrogate = ResNet-18 other seed | 1/255 | 0.07 ± 0.03 | 0.93 ± 0.03 | 1.00 ± 0.00 | 2 | 0.46 ± 0.20 | 0.54 ± 0.20 | 0.99 ± 0.01 | 3 |
| Transfer, surrogate = ResNet-18 other seed | 2/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 2 | 0.33 ± 0.21 | 0.67 ± 0.21 | 1.00 ± 0.00 | 3 |
| Transfer, surrogate = ResNet-18 other seed | 4/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 2 | 0.24 ± 0.17 | 0.76 ± 0.17 | 1.00 ± 0.00 | 3 |
| Transfer, surrogate = ResNet-18 other seed | 8/255 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 2 | 0.40 ± 0.34 | 0.60 ± 0.34 | 1.00 ± 0.00 | 3 |
| Transfer, surrogate = scratch CNN | 1/255 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 3 | 0.98 ± 0.03 | 0.02 ± 0.03 | 0.01 ± 0.01 | 3 |
| Transfer, surrogate = scratch CNN | 2/255 | 0.98 ± 0.03 | 0.02 ± 0.03 | 0.01 ± 0.01 | 3 | 0.98 ± 0.03 | 0.02 ± 0.03 | 0.01 ± 0.01 | 3 |
| Transfer, surrogate = scratch CNN | 4/255 | 0.98 ± 0.03 | 0.02 ± 0.03 | 0.02 ± 0.01 | 3 | 0.98 ± 0.03 | 0.02 ± 0.03 | 0.03 ± 0.01 | 3 |
| Transfer, surrogate = scratch CNN | 8/255 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.03 | 3 | 0.98 ± 0.03 | 0.02 ± 0.03 | 0.13 ± 0.12 | 3 |

![robustness](figures/phase3_robustness.png)

## Gallery (baseline_v1)

![gallery](figures/phase3_gallery.png)

## Failure analysis

### Why one grey level is enough (first-order estimate, baseline_v1, clean validation images)

For each image: distance of the logit from the threshold logit (margin) vs ‖∇ₓ logit‖₁ at full resolution. A linear model would cross the threshold at ε ≈ margin / ‖∇‖₁.

- median margin: 5.8 logits; median ‖∇‖₁: 6202 logits per unit pixel
- linear estimate of ε needed to cross the threshold: median 0.239/255, max 0.400/255; share of images needing < 1/255: 100%

The model has ~4.2 million input values (1404×1070×3). A change of 1/255 per pixel, aligned with the gradient sign, moves the logit by ε·‖∇‖₁, which is at least 2.5× the margin for **every** validation image (linear estimate 0.01–0.40/255 needed; the first-order estimate ignores curvature, but PGD confirms it). This is the linearity explanation of Goodfellow et al. (2015): high-dimensional inputs let tiny, aligned changes add up.

### By defect type (baseline_v1, PGD-10: smallest ε that flips a caught defect)

| type | n | caught_clean | flipped_at_1 | never_flipped |
|---|---|---|---|---|
| bent | 3 | 3 | 3 | 0 |
| melt | 9 | 9 | 9 | 0 |
| melt,missing | 1 | 1 | 1 | 0 |
| melt,scratch | 1 | 1 | 1 | 0 |
| missing | 4 | 4 | 4 | 0 |
| scratch | 3 | 3 | 3 | 0 |

## Attack configuration

```yaml
targets:
  P1_s0: results/phase1/r18_full/seed0
  P1_s1: results/phase1/r18_full/seed1
  P1_s2: results/phase1/r18_full/seed2
  P2_s0: results/phase2/G2_L100/seed0
  P2_s1: results/phase2/G2_L100/seed1
  P2_s2: results/phase2/G2_L100/seed2
surrogates:
  same_arch: results/phase1/r18_full/seed0
  diff_arch: results/phase1/scratch/seed0
eps255:
- 1
- 2
- 4
- 8
pgd_steps: 10
pgd_step_size: eps/4
pgd_random_start: true
pgd50_eps255: 4
norm: Linf, full-resolution [0,1], rounded to uint8
eval_path: uint8 -> cv2.INTER_AREA 384 -> model -> frozen val threshold
split: pcb1 val
```

## Conclusion

**H3 supported — both undefended detectors are completely broken by white-box attacks.** PGD-10 drives
recall to **0.00 at every budget, including ε = 1/255**, for all 6 models (P1 and P2, 3 seeds each), and
pushes the false-reject rate on good boards to **1.00**. ε = 1/255 is the smallest change an 8-bit image
allows (one grey level), and the attacked images are visually identical to the originals (gallery).
PGD-50 gives the same result as PGD-10, so the attack has converged — the numbers are not under-reported.

**Why** (failure analysis): the decision depends on ~4.2 million input values. For every validation
image, a first-order estimate says a change of 0.01–0.40 grey levels per pixel, aligned with the gradient
sign, is enough to cross the threshold. The perturbation concentrates on the transducers and solder
area — the same regions the model uses to decide. No defect type is safer: all 21 caught defects
(bent, melt, missing, scratch, combinations) flip already at ε = 1/255.

**H3b (does GAN augmentation change robustness?) — by the letter, falsified; in substance, no.**
Under the strongest attack (PGD) P1 and P2 are identical (recall 0 everywhere). Under weaker attacks P2
looks better: FGSM recall 0.13 at 1/255 and an erratic 0.65 ± 0.56 at 8/255 (P1: 0 everywhere), and
same-architecture transfer 0.24–0.46 (P1: 0–0.07). Recall *rising* with ε under FGSM is a classic sign that
the loss surface is less linear (single-step attacks overshoot), not of real robustness — PGD breaks P2 at
1/255. The transfer gap is better explained by P2 being a *different model* from the surrogate (which was
trained like P1, without synthetic data) than by robustness. **Answer for the research question so far:
GAN augmentation gives no meaningful adversarial robustness.**

**H3c (transfer much weaker than white-box) — falsified for the realistic case.** A surrogate ResNet-18
trained by the attacker on the same public data (another seed) breaks the P1 models *without access to
their weights*: recall 0.07 at 1/255, 0.00 from 2/255. A different architecture (scratch CNN) transfers
almost nothing (recall ≥ 0.98), only raising false rejects slightly at 8/255 (0.07–0.13).
**Commercial implication:** VisA and ResNet-18 are public, so the black-box threat is nearly as serious as
the white-box one; keeping the weights secret is not a defense.

**What Phase 4 must address** (the attack does not produce an improved model — it sets the defense
targets): (1) white-box PGD at small ε, primary goal (defective → normal); (2) same-architecture transfer;
(3) the false-reject attack, which would stop a line. Success must be shown against PGD (not just FGSM,
which already over-states P2's robustness) and with an adaptive attack, per the brief.

**Limitations.** Digital L∞ attacks only (no physical attacks); validation set (21 defective images) —
test set untouched; one attack random-start seed (the result is saturated at 0, so more seeds would not
change it); the Grad-CAM column of the gallery is too faint to interpret and is not used as evidence.

