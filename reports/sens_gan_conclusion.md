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
