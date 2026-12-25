## Conclusion

**H1 supported, with a caveat.** Partial fine-tuning (C, PR-AUC 0.989 ± 0.005) beats training from scratch
(A, 0.953 ± 0.007) and frozen features (B, 0.437 / 0.527) by more than one seed standard deviation. But the
bootstrap intervals of A and C overlap ([0.871, 0.998] vs [0.959, 1.000]): with 21 validation defects,
"C > A" is a consistent trend, not a statistically settled result. "C > B" is clear.

**H1b supported, with the same caveat.** C beats the HOG + SVM baseline (0.934) on PR-AUC, mostly through
fewer false rejects (3–5 vs 9 per 217 images) at the same 100% recall. Intervals overlap.

**Frozen ImageNet features fail here.** A linear head on global-average-pooled ImageNet features misses
small local defects (melt, scratch, bent pin) on a board that otherwise looks identical: 36–39 false rejects
per seed for ResNet-18. A deeper frozen backbone (ResNet-50) helps only a little. Adapting the backbone is
what matters: partial FT already reaches near-perfect ranking, full FT is slightly better (bonus).

**Even the scratch CNN and the classical SVM are strong.** pcb1 is one board design in a fixed pose,
which makes the task much easier than a real line with pose, lighting and product variation.

**Consequences for later phases (important):**
1. *Ceiling effect.* baseline_v1 is near-perfect on validation with 100% of the training defects. Phase 2
   (GAN) and Phase 4 (defense) cannot show clean-data gains at this level. Differences can only show at
   lower data levels (the 25% / 50% scarcity subsets), under corruptions, under attack, and on the other
   PCB subsets. This is why the scarcity protocol was added.
2. *Optimism.* Validation chose both the best epoch and the threshold, so these numbers are optimistic.
   The untouched test set (Step 9) is the real check.
3. *Licence.* baseline_v1 uses ImageNet-pretrained weights (open licence question for commercial use,
   see `reports/licenses.md`). The licence-clean option is the scratch CNN (recall 0.937, PR-AUC 0.953).
4. *Localisation.* Grad-CAM is coarse: it often marks the right area (bent pins), sometimes the whole
   board. It must be labelled approximate in the product; the U-Net bonus is the real localiser.
