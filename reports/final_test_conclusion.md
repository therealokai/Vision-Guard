## Conclusion

Run once on 2026-12-26 (lock file above). Everything was frozen on validation beforehand, and nothing was changed after the
run. The test set has 21 defective boards, so a single board moves recall by 0.048: read every number with that in mind.

### Did the validation findings hold?
| Finding (validation) | Test | Holds? |
|---|---|---|
| **H1** partial fine-tuning (C) beats scratch CNN and HOG+SVM | PR-AUC C 0.991 vs scratch 0.961 vs HOG+SVM 0.847 | **Yes** (HOG+SVM drops 0.934 → 0.847, the largest val→test drop) |
| Full fine-tuning (P1) is the most accurate clean model | PR-AUC 0.994 ± 0.004, false-reject 0.003 | **Yes** |
| **H2 falsified:** GAN data does not improve clean accuracy | 25%: G2 0.968 = G0 0.968 (G1 0.947); 100%: G2 0.964 < G0 0.986 < G1 1.000 | **Yes.** GAN data is never better than no augmentation |
| **H3** undefended models break at ε = 1/255 | PGD recall P1 0.03, P2 0.00 | **Yes** |
| **H4 falsified:** pre-registered P4 is not robust | P4 PGD recall 0.14 at ε = 2/255 | **Yes** |
| **H4-GAN falsified:** GAN data is what makes adversarial training work | PGD recall at ε = 2/255: P4+GAN **0.90 ± 0.14** vs P4 0.14, P4_aug 0.16 | **Yes, and replicated on unseen boards.** This is the project's main robustness result |
| H4-cost: robustness costs clean accuracy | PR-AUC P4+GAN 0.831 vs P1 0.994 | **Yes** |
| Calibration (val ECE 0.077) | test ECE 0.065 | **Yes** |

### The deployed model (robust_v1) on test
- **Defective boards: 0 of 21 passed** (16 FAIL, 5 REFER). Validation also had 0 misses.
- **Good boards:** 157 PASS, 41 REFER, 1 FAIL. Overall, **21% of boards go to a human** (validation: 23%).
- **Weakest defect type: scratches.** All 3 went to REFER and none was auto-failed. Bent pins, melt and multi-defect boards are mostly auto-failed.
- **Robust recall falls as ε grows:** 0.90 at ε = 2/255, 0.84 at 4/255 and 0.73 at 8/255 (family mean, 3 seeds).

### Shift audit
- **Blur (σ = 3): both P1 and robust_v1 reject 100% of good boards.** This confirms the validation weakness and is the clearest operational risk.
- **Brightness +40:** P1 rejects 99.5% of good boards, robust_v1 25% (close to its clean 21%). Here the robust model is the more stable one.
- **JPEG q20 and sensor noise σ = 10 change little** for either model.
- These corruption rows use the raw cost threshold without a REFER band. robust_v1's 21% "false rejects" on clean boards are the 41 REFER and 1 FAIL above.
- **Other products:** pcb1 models are useless on pcb2–pcb4 (AUROC 0.48–0.81; every board flagged). Each board's own baseline reaches PR-AUC ≥ 0.955. A new product needs its own model and validation, which is why the API rejects every product except pcb1.

### Bonus stages on test
- **U-Net:** Dice 0.51 ± 0.06, pixel AUROC 0.96, both better than validation (0.45 / 0.84). It is still not used in the product.
- **RL:** DQN recall 0.35, against 1.00 (FAIL or REFER) for full-image robust_v1. The negative result and the decision to drop RL stand.

### What this means
The two main claims survived an untouched test set:
1. GAN augmentation does not improve clean accuracy under data scarcity.
2. GAN-synthesised defects are what made adversarial training produce real robustness.

The deployed model missed no defective test board, at the price of referring about a fifth of all boards to a human and of
failing under blur.

**Limits:**
- 21 defective test boards and one board type.
- Digital L∞ attacks only.
- Robustness rests on 3 seeds of one recipe, with one weak seed.
- None of these results justifies deployment without customer pilot images.
