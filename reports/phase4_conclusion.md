## Conclusion

### Hypotheses (as pre-registered; validation, 3 seeds)
| Hypothesis | Outcome | Evidence |
|---|---|---|
| **H4** P4 raises PGD-10 recall at ε = 2/255 to ≥ 0.70 | **Falsified** | P4 recall 0.00 ± 0.00 at every ε. The pre-registered P4 never learned robustness (robust PR-AUC ≈ 0.05 every epoch, loss ≈ chance; Amendment 2). |
| **H4-cost** clean PR-AUC drops by > 1 P1 std | **Confirmed, and large** | P1 0.998 ± 0.002 → P4 0.691 ± 0.242, P4+GAN 0.778 ± 0.109. Clean false-reject rate rises from 0.01 (P1) to 0.12–0.13. |
| **H4-transfer** same-arch transfer recall ≥ 0.90 at ε = 4/255 | **Falsified for P4** (0.32 ± 0.33); met by P4+GAN (0.90 ± 0.08), which was not the hypothesised model | four-way table |
| **H4-GAN** GAN data does not improve robustness over P4 | **Falsified** — GAN data was the factor that made adversarial training work | PGD-10 recall at ε = 2/255: P4 0.00, P4_aug (ordinary aug, same recipe) 0.02, P4+GAN 0.84 ± 0.19. The P4_aug control rules out "any augmentation helps". |
| **H4-corr** C-aug improves recall on corrupted images over P1, no adversarial robustness | **Recall part untestable** (P1 recall is already 1.00 under every corruption); the real effect is on false rejects. No adversarial robustness: **confirmed** (PGD recall 0.00). | Blur σ = 3 makes P1 reject 100% of good boards and +40 brightness 99%; C-aug: 8% and 8%. |

### What the results mean
1. **Adversarial training on ~58 defective images is fragile.** Under the pre-registered recipe, robust training failed in
   most runs: P4 never learned it, P4_aug learned it in no seed, and the warm-started P4W_GAN in 2 of 3 seeds. Seed-to-seed spread
   is larger than most effects (P4+GAN clean recall 1.00 / 0.81 / 0.95). Any claim about these models carries that
   uncertainty.
2. **GAN-synthesised defects made robustness learnable.** This is the only factor that consistently separated working
   from non-working robust training, and it answers the robustness half of the research question (Phase 2 showed
   GAN data does *not* help clean accuracy). The P4+GAN effect comes from 3 seeds on 21 defective validation boards,
   with one weak seed, so it is evidence, not proof. Step 9 re-measures it once on test.
3. **The robustness is real, not gradient masking, but it is one-sided.**
   - *Hiding a defect (the dangerous attack) mostly fails:* on robust_v1 (P4+GAN seed 2) the adaptive PGD-100 × 5
     margin attack aimed at PASS gets **1 of 21** defective boards to PASS at every ε up to 8/255. The gradient-free
     Square Attack also gets 1 of 21, while the same Square budget breaks the undefended baseline on 11–12 of 21. A
     black-box attack that does no better than white-box is the expected sign of *no* gradient masking (the FGSM ≈ PGD
     pattern was the warning; these two checks clear it).
   - *Forcing a false reject still works:* under PGD the false-reject rate on good boards is 0.71 at ε = 4/255
     and 1.00 at 8/255 (P4+GAN family). The model has learned to lean towards "defect" when the input is pushed. With
     the brief's costs (a missed defect is 5× a false reject) this is the right side to fail on, but an attacker can
     still stop a line by making it reject good boards.
   - *Attacked defective boards drift into REFER* (clean: 10 REFER / 11 FAIL; adaptive ε = 4: 16 REFER / 4 FAIL / 1 PASS).
     The REFER band turns an attack into human workload instead of a silent miss.
4. **Calibration and REFER.** Temperature scaling reduced ECE from 0.287 to 0.077 on clean validation. The cost-optimal REFER band
   on validation gives 0 missed defects and 0 false rejects, but refers **50 of 217 boards (23%)** to a human: robust_v1's
   scores for good and defective boards overlap far more than the baseline's. That review load is the operational
   price of robustness here.
5. **Corruption robustness is a separate problem.** The robust model is not corruption-robust: blur σ = 3 makes P4+GAN
   reject 96% of good boards. C-aug fixes corruptions but has zero adversarial robustness. No model here has both.
   Combining corruption augmentation with GAN-based adversarial training is the obvious next experiment; it was not run
   (compute and time).

### Selection and deployment (Amendment 3)
- **The pre-registered rule selects P1 (undefended),** because no defended family reaches mean clean recall ≥ 0.95.
  That is the protocol's honest output and is reported as such.
- **Deployed as robust_v1: P4+GAN seed 2 (post-hoc deviation, disclosed before the adaptive attack was run).** It is the
  only family with real robustness. Seed 2 alone has clean recall 0.95, and the REFER band brings validation misses
  to 0. Shipping P1 under the name "robust" would have been misleading. `baseline_v1` remains one config line away
  (rollback).
- **Team decision (2026-12-26): ship robust_v1.** It resists defect-hiding attacks; its 23% referral load is accepted
  because the product always keeps a human review step. baseline_v1 (best clean accuracy and corruption behaviour, zero
  adversarial robustness) remains the one-line rollback for sites where image quality, not an attacker, is the main risk.

### Limits
Validation only (test in Step 9). 21 defective validation boards; one deployed seed; digital L∞ attacks only, no
physical attacks. Amendments 1–3 are disclosed in the protocol above. Amendment 3 is a post-hoc choice, not a confirmed
hypothesis.
