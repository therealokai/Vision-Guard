# GAN sensitivity analysis (strict synthetic data)

## Protocol

Written 2026-12-26, before any classifier was trained on the strict sets.

**Disclosure: already known.** All Phase 1–4 and Step 9 results. Two visual reviews (ours, and an independent AI tool)
of the original GAN samples. The strict GANs' own samples and composites were inspected once, to confirm that the rotation
artifact is gone, before this protocol was written.

## Why this analysis exists
Both visual reviews rejected more than 5 of 48 kept samples at 100% (6 and 7). The rule written in `gan_visual_review.md`
before the reviews says to rebuild the synthetic sets with a stricter filter and rerun, as a sensitivity analysis. The
reviews also found three systematic problems:
- generated pins rotated 90°;
- masks with no visible defect;
- defects pasted in implausible places.

## What changes (everything else identical: data, splits, seeds, epochs, matched compute, synthetic ratio, attacks)
1. The GANs are retrained **without 90° rotations** in DiffAugment. Horizontal flips are kept. Rotations applied with p = 1
   leak into the generator.
2. **Visibility filter:** the colour contrast between mask pixels and a 4-px ring around the mask must be at least the 5th
   percentile of the same statistic on real training patches.
3. **Matched placement:** each sample is pasted where its nearest real patch (as-is or horizontally flipped) sits, so the
   defect type, background and location agree.

## Runs (3 seeds each)
- **G2s** at 25 / 50 / 100%: Phase 2 arm G2 with the strict sets (9 runs).
- **P4_GANs**: Phase 4 P4+GAN with the strict 100% set (3 runs).
- **Evaluation:** validation only, clean metrics plus PGD-10 at ε ∈ {1, 2, 4, 8}/255, through the same service path. The test
  set was used once in Step 9 and is **not** used again.

## Questions and how they will be read
- **S1, clean accuracy:** does G2s beat G1 at 25% by more than one seed std? (This is H2, repeated with better synthetic
  data.) Is G2s different from the original G2?
- **S2, robustness:** does P4_GANs keep the robustness of P4+GAN (validation PGD-10 recall at ε = 2/255: 0.84 ± 0.19)?
  - "Kept" means within one seed std of 0.84.
  - "Lost" means at or below P4_aug (0.02), which would make the original effect depend on the artifacts.
  - Anything between is reported as partial.
- Every result is reported, whichever way it goes.
- **The deployed model does not change.** robust_v1 is frozen, and its evaluation (including Step 9) stands. This analysis
  only tests how much the GAN conclusions depend on the quality of the synthetic data.


## Strict GAN audit

| Level | kept | removed_by_visibility | kept_strict | pass_memorization_check |
|---|---|---|---|---|
| 25% | 683 | 36 | 647 | 2000 |
| 50% | 1655 | 130 | 1525 | 2000 |
| 100% | 1868 | 65 | 1803 | 2000 |

Visual check of the strict samples and composites: `results/phase2/gan_L*_strict/review_gen_*.png`, `composites.png`.

## S1 — clean accuracy (validation PR-AUC, 3 seeds)

| Level | G0 | G1 | G2 (original GAN) | G2s (strict GAN) |
|---|---|---|---|---|
| 25% | 0.952 ± 0.009 | 0.913 ± 0.049 | 0.924 ± 0.004 | 0.939 ± 0.021 |
| 50% | 0.969 ± 0.007 | 0.969 ± 0.010 | 0.972 ± 0.012 | 0.951 ± 0.013 |
| 100% | 0.998 ± 0.002 | 0.987 ± 0.004 | 0.990 ± 0.009 | 0.978 ± 0.022 |

G2s − G1 at 25% per seed: -0.036, +0.082, +0.032 (mean +0.026 ± 0.059).

## S2 — robustness (validation, PGD-10, full resolution, uint8, frozen thresholds)

Recall on defective boards (mean ± std over 3 seeds):

| Family | clean recall | PGD ε=1 | PGD ε=2 | PGD ε=4 | PGD ε=8 | false rejects, PGD ε=2 |
|---|---|---|---|---|---|---|
| P4+GAN (original) | 0.921 ± 0.099 | 0.857 ± 0.165 | 0.841 ± 0.192 | 0.794 ± 0.275 | 0.556 ± 0.364 | 0.423 ± 0.483 |
| P4+GAN strict | 0.968 ± 0.027 | 0.921 ± 0.055 | 0.683 ± 0.467 | 0.635 ± 0.550 | 0.635 ± 0.550 | 0.726 ± 0.474 |
| P4_aug (control) | 0.635 ± 0.240 | 0.000 ± 0.000 | 0.016 ± 0.027 | 0.032 ± 0.055 | 0.079 ± 0.137 | 1.000 ± 0.000 |

Clean PR-AUC:

| Family | Clean PR-AUC |
|---|---|
| P4+GAN (original) | 0.778 ± 0.109 |
| P4+GAN strict | 0.442 ± 0.165 |
| P4_aug (control) | 0.578 ± 0.188 |

Per seed (recall / false-reject rate / PR-AUC). A model that rejects every board under attack has high recall but FRR ≈ 1 and PR-AUC near the 0.10 base rate, so recall alone can overstate robustness:

| Family | Seed | Clean recall / FRR / PR-AUC | PGD ε=2 recall / FRR / PR-AUC | PGD ε=4 recall / FRR / PR-AUC |
|---|---|---|---|---|
| P4+GAN (original) | 0 | 1.00 / 0.18 / 0.73 | 0.95 / 0.22 / 0.40 | 0.95 / 0.61 / 0.20 |
| P4+GAN (original) | 1 | 0.81 / 0.00 / 0.91 | 0.62 / 0.08 / 0.59 | 0.48 / 0.52 / 0.37 |
| P4+GAN (original) | 2 | 0.95 / 0.19 / 0.79 | 0.95 / 0.97 / 0.40 | 0.95 / 1.00 / 0.27 |
| P4+GAN strict | 0 | 0.95 / 0.18 / 0.43 | 0.95 / 1.00 / 0.21 | 0.95 / 1.00 / 0.08 |
| P4+GAN strict | 1 | 1.00 / 0.18 / 0.25 | 0.14 / 1.00 / 0.05 | 0.00 / 1.00 / 0.05 |
| P4+GAN strict | 2 | 0.95 / 0.18 / 0.59 | 0.95 / 0.18 / 0.21 | 0.95 / 0.19 / 0.20 |

## Conclusion

### Against the protocol
| Question | Result | Reading (as written before training) |
|---|---|---|
| **S1** Does strict GAN data (G2s) beat ordinary augmentation (G1) at 25% by more than one std? | G2s − G1 = +0.026 ± 0.059 (per seed −0.036, +0.082, +0.032) | **No: H2 stays falsified.** G2s is below real-only G0 at every level and below the original G2 at 50% and 100% |
| **S2** Does P4+GAN keep its robustness with strict GAN data? | PGD-10 recall at ε = 2/255: **0.683 ± 0.467** (original 0.841 ± 0.192; control P4_aug 0.016) | **Kept by the pre-set criterion** (within one std of 0.84), but see the per-seed view below |

### What the per-seed view adds
Recall under attack can be high for the wrong reason: a model that labels *every* board defective under attack keeps
recall 1.0. The false-reject rate (FRR) and PR-AUC under attack separate real robustness from that failure:

| Model | Robust and still discriminating | Robust only by rejecting everything | Not robust |
|---|---|---|---|
| P4+GAN, original GAN data | seed 0 (ε=2: recall 0.95, FRR 0.22); seed 1 partly (0.62, FRR 0.08) | seed 2 = **robust_v1** (ε=2: recall 0.95, **FRR 0.97**) | — |
| P4+GAN, strict GAN data | seed 2 (ε=2: recall 0.95, FRR 0.18) | seed 0 (recall 0.95, FRR 1.00) | seed 1 (recall 0.14) |
| P4_aug (no GAN data) | — | — | all 3 seeds (recall ≤ 0.10, FRR ≈ 1) |

### What this means
1. **The main finding survives, in its honest form.**
   - With either GAN data set, adversarial training produced real robustness in some seeds.
   - Without GAN data (P4, P4_aug) it did so in none.
   - The strict set has no rotated pins and no invisible masks, so the effect does not depend on those artifacts.
2. **But it is fragile.**
   - Cleaner synthetic data did not make robust training more reliable: genuinely discriminating robustness appears in 1–2 of
     3 seeds either way.
   - The strict data also cost more clean accuracy (PR-AUC 0.44 vs 0.78).
   - The research-question answer should be read as "GAN data *can enable* robust training on ~58 real defects", not "it
     reliably does".
3. **The deployed model's robustness is narrower than "robust".**
   - robust_v1 (original seed 2) does not let attacks *hide* defects: the adaptive PGD-100×5 and Square attacks got 1 of 21
     to PASS.
   - But a PGD attack at ε = 2/255 makes it reject 97% of good boards (FRR at ε = 4/255: 1.00).
   - So it fails safe (nothing defective passes), yet an attacker can still stop the line.
   - Phase 4 reported this as "one-sided robustness" using family averages; this is the per-model figure.
4. **Method lesson.** Robust recall must always be reported together with the false-reject rate (or PR-AUC) under attack.
   The Phase 4 tables report both, but the headline "0.84 robust recall" alone overstates what one seed delivers.

### Limits
- Validation only (21 defective boards); the test set was used once in Step 9 and not reused.
- 3 seeds, with large spread.
- The strict composites still put about 1 in 8 defects off the board on slightly tilted boards (alignment corrects shifts
  only).
- Strict P4+GAN was not attacked with the adaptive or Square attacks.
- **The deployed model is unchanged.**

