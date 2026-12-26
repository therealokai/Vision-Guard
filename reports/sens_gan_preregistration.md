# GAN sensitivity analysis (strict synthetic data): protocol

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
