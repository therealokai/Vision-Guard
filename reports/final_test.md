# Step 9 — Final evaluation on the untouched test set (run once)

Lock file: `results/test/RUN_ONCE.lock` — test evaluation started 2026-12-26T12:14:49.790346
finished 2026-12-26T12:49:56.247394. All thresholds, temperatures, REFER bands and checkpoints were frozen on validation before this run. pcb1 test: 220 images, 21 defective.

## Image-level detection (pcb1 test, 3 seeds, validation-chosen thresholds)

| Model | Recall | False-reject | PR-AUC | AUROC | Val PR-AUC (for comparison) |
|---|---|---|---|---|---|
| HOG + SVM | 0.905 ± 0.000 | 0.050 ± 0.000 | 0.847 ± 0.000 | 0.977 ± 0.000 | 0.934 ± 0.000 |
| A scratch CNN | 0.921 ± 0.045 | 0.018 ± 0.005 | 0.961 ± 0.021 | 0.994 ± 0.003 | 0.953 ± 0.007 |
| B ResNet-18 frozen | 0.984 ± 0.022 | 0.183 ± 0.013 | 0.646 ± 0.042 | 0.949 ± 0.008 | 0.437 ± 0.023 |
| B ResNet-50 frozen | 0.968 ± 0.022 | 0.152 ± 0.002 | 0.692 ± 0.004 | 0.959 ± 0.000 | 0.527 ± 0.004 |
| C ResNet-18 partial FT | 1.000 ± 0.000 | 0.017 ± 0.006 | 0.991 ± 0.004 | 0.999 ± 0.000 | 0.989 ± 0.005 |
| ResNet-18 full FT (P1, baseline family) | 0.968 ± 0.022 | 0.003 ± 0.005 | 0.994 ± 0.004 | 0.999 ± 0.001 | 0.998 ± 0.002 |
| P2 GAN-augmented (100%) | 0.952 ± 0.000 | 0.018 ± 0.009 | 0.964 ± 0.011 | 0.995 ± 0.003 | 0.990 ± 0.007 |
| P4 PGD-AT | 0.937 ± 0.059 | 0.127 ± 0.070 | 0.807 ± 0.134 | 0.957 ± 0.031 | 0.691 ± 0.198 |
| P4+GAN | 0.921 ± 0.112 | 0.132 ± 0.094 | 0.831 ± 0.040 | 0.964 ± 0.006 | 0.778 ± 0.089 |
| P4_aug (amendment 2) | 0.746 ± 0.081 | 0.072 ± 0.071 | 0.759 ± 0.113 | 0.907 ± 0.079 | 0.578 ± 0.154 |
| P4W_GAN (amendment 2) | 0.730 ± 0.184 | 0.002 ± 0.002 | 0.807 ± 0.201 | 0.852 ± 0.194 | 0.725 ± 0.302 |
| C-aug | 0.952 ± 0.000 | 0.017 ± 0.009 | 0.974 ± 0.012 | 0.995 ± 0.003 | 0.997 ± 0.002 |

## Phase 2 arms on test (PR-AUC)

| Level | G0 | G1 | G2 |
|---|---|---|---|
| 25% | 0.968 ± 0.006 | 0.947 ± 0.016 | 0.968 ± 0.007 |
| 50% | 0.992 ± 0.003 | 0.988 ± 0.007 | 0.969 ± 0.017 |
| 100% | 0.986 ± 0.008 | 1.000 ± 0.000 | 0.964 ± 0.011 |

## robust_v1 decision layer (PASS / REFER / FAIL) on test

| Truth | FAIL | PASS | REFER |
|---|---|---|---|
| defective board | 16 | 0 | 5 |
| good board | 1 | 157 | 41 |

Calibration on test: ECE = 0.0653 (calibrated probabilities).

### By defect type (robust_v1, defective test boards)

| t | FAIL | REFER |
|---|---|---|
| bent | 3 | 0 |
| melt | 9 | 1 |
| missing | 2 | 1 |
| multi | 2 | 0 |
| scratch | 0 | 3 |

## Attacks on test (recall on defective boards, PGD-10, full resolution, uint8)

| Family | clean | PGD ε=1/255 | PGD ε=2/255 | PGD ε=4/255 | PGD ε=8/255 |
|---|---|---|---|---|---|
| P1 | 0.968 ± 0.022 | 0.032 ± 0.022 | 0.016 ± 0.022 | 0.016 ± 0.022 | 0.016 ± 0.022 |
| P2 | 0.952 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| P4 | 0.921 ± 0.045 | 0.159 ± 0.022 | 0.143 ± 0.000 | 0.143 ± 0.000 | 0.111 ± 0.045 |
| P4G | 0.921 ± 0.112 | 0.905 ± 0.135 | 0.905 ± 0.135 | 0.841 ± 0.224 | 0.730 ± 0.214 |
| P4aug | 0.746 ± 0.081 | 0.143 ± 0.000 | 0.159 ± 0.022 | 0.175 ± 0.045 | 0.159 ± 0.059 |
| P4WG | 0.730 ± 0.184 | 0.540 ± 0.314 | 0.508 ± 0.326 | 0.413 ± 0.224 | 0.333 ± 0.206 |

## Shift audit

### Image corruptions on test (recall / false-reject)

| model | corruption | recall | frr |
|---|---|---|---|
| P1 | clean | 0.952 | 0.0 |
| P1 | bright+40 | 1.0 | 0.995 |
| P1 | bright-40 | 0.952 | 0.085 |
| P1 | blur_s3 | 1.0 | 1.0 |
| P1 | jpeg_q20 | 0.952 | 0.01 |
| P1 | noise_s10 | 0.952 | 0.005 |
| robust_v1 | clean | 1.0 | 0.206 |
| robust_v1 | bright+40 | 1.0 | 0.246 |
| robust_v1 | bright-40 | 1.0 | 0.206 |
| robust_v1 | blur_s3 | 1.0 | 1.0 |
| robust_v1 | jpeg_q20 | 1.0 | 0.206 |
| robust_v1 | noise_s10 | 1.0 | 0.206 |

### Product shift: pcb1 models on other boards (and each board's own baseline)

| model (trained on pcb1) | test board | recall | false_reject_rate | auroc | pr_auc |
|---|---|---|---|---|---|
| baseline_v1 | pcb2 | 1.0 | 1.0 | 0.518 | 0.1 |
| robust_v1 | pcb2 | 1.0 | 1.0 | 0.596 | 0.167 |
| own pcb2 baseline seed0 | pcb2 | 0.857 | 0.01 | 0.994 | 0.955 |
| own pcb2 baseline seed1 | pcb2 | 0.952 | 0.005 | 0.999 | 0.991 |
| own pcb2 baseline seed2 | pcb2 | 0.952 | 0.005 | 0.999 | 0.994 |
| baseline_v1 | pcb3 | 1.0 | 1.0 | 0.795 | 0.219 |
| robust_v1 | pcb3 | 1.0 | 1.0 | 0.482 | 0.112 |
| own pcb3 baseline seed0 | pcb3 | 1.0 | 0.015 | 0.998 | 0.98 |
| own pcb3 baseline seed1 | pcb3 | 1.0 | 0.035 | 0.998 | 0.984 |
| own pcb3 baseline seed2 | pcb3 | 1.0 | 0.03 | 0.998 | 0.988 |
| baseline_v1 | pcb4 | 1.0 | 1.0 | 0.805 | 0.49 |
| robust_v1 | pcb4 | 1.0 | 1.0 | 0.5 | 0.102 |
| own pcb4 baseline seed0 | pcb4 | 1.0 | 0.02 | 0.999 | 0.995 |
| own pcb4 baseline seed1 | pcb4 | 1.0 | 0.039 | 1.0 | 1.0 |
| own pcb4 baseline seed2 | pcb4 | 1.0 | 0.01 | 1.0 | 1.0 |

## U-Net (bonus) on test

| Metric | Mean ± std |
|---|---|
| dice_mean_defective | 0.514 ± 0.063 |
| iou_mean_defective | 0.416 ± 0.065 |
| pixel_auroc | 0.964 ± 0.020 |
| pixel_precision | 0.718 ± 0.171 |
| pixel_recall | 0.884 ± 0.023 |

## RL inspection policy (bonus) on test

| Policy | recall_fail_or_refer | false_accepts | false_rejects | refer_rate | mean_tiles | mean_return | est_ms_per_image |
|---|---|---|---|---|---|---|---|
| DQN (3 seeds) | 0.35 | 13.67 | 2.33 | 0.00 | 0.28 | 2.57 | 0.44 |
| full-image robust_v1 | 1.00 | 0.00 | 41.00 | 0.00 | - | nan | 2.80 |
| fixed raster k=4 | 0.00 | 21.00 | 0.00 | 0.00 | 4.00 | -4.50 | 6.34 |
| fixed raster k=8 | 0.19 | 17.00 | 1.00 | 0.00 | 8.00 | -6.64 | 12.69 |
| fixed raster k=16 | 0.71 | 6.00 | 1.00 | 0.00 | 16.00 | -9.14 | 25.38 |
| random k=4 | 0.38 | 13.00 | 0.00 | 0.00 | 4.00 | -0.50 | 6.34 |
| random k=8 | 0.57 | 9.00 | 0.00 | 0.00 | 8.00 | -2.50 | 12.69 |
| random k=16 | 0.71 | 6.00 | 1.00 | 0.00 | 16.00 | -9.14 | 25.38 |
| saliency-first k=4 | 0.48 | 11.00 | 1.00 | 0.00 | 4.00 | 0.36 | 6.34 |
| saliency-first k=8 | 0.48 | 11.00 | 1.00 | 0.00 | 8.00 | -3.64 | 12.69 |
| saliency-first k=16 | 0.71 | 6.00 | 1.00 | 0.00 | 16.00 | -9.14 | 25.38 |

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

