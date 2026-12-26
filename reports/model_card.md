# Model card — VisionGuard robust_v1

| Field | Value |
|---|---|
| Version | `robust_v1` (`models/registry/robust_v1/`, SHA-256 `29a754f535957109babe12a51ca3e006f58eb212fdad873a0a3a1dc909957d12`) |
| Model | ResNet-18 (ImageNet-pretrained), fully fine-tuned with PGD adversarial training (ε = 4/255, PGD-7), Defended + GAN (P4+GAN), seed 2 |
| Task | Binary image-level PCB inspection: defective vs normal, + Grad-CAM heatmap (approximate, not a defect mask) |
| Supported product | **VisA pcb1 only** (HC-SR04 ultrasonic sensor board, fixed camera, fixed lighting, 0°/180° pose) |
| Not supported | Other boards, other cameras/lighting/resolutions, other defect types, physical attacks |
| Input | RGB image, any size → 384×384 (cv2.INTER_AREA), pixels in [0, 1], ImageNet normalization inside the model |
| Decision | calibrated p = sigmoid(logit / 0.218); PASS if p < 0.055, FAIL if p ≥ 0.079, else REFER to a human |
| Raw threshold (no REFER) | 0.3500 on the uncalibrated score (cost rule 5·FN + 1·FP) |

## Training data provenance
VisA pcb1 (Amazon, CC BY 4.0, archive SHA-256 in `reports/provenance.md`), our split seed 0, train split only (667 images, 58 defective). ImageNet-pretrained initialisation (licence caveat: `reports/licenses.md`). No synthetic (GAN) data in this model unless stated in the family name above.

## Metrics (pcb1 validation; mean ± std over 3 training seeds of the family; test set reported in Step 9)

| Condition | robust_v1 family | Undefended baseline (P1) |
|---|---|---|
| Clean recall | 0.92 ± 0.08 | 1.00 ± 0.00 |
| Clean false-reject rate | 0.12 ± 0.09 | 0.01 ± 0.00 |
| Clean PR-AUC | 0.78 ± 0.09 | 1.00 ± 0.00 |
| Corrupted recall (5 corruptions) | 0.94 ± 0.06 | 1.00 ± 0.00 |
| PGD-10 recall ε=1/255 | 0.86 ± 0.13 | 0.00 ± 0.00 |
| PGD-10 recall ε=2/255 | 0.84 ± 0.16 | 0.00 ± 0.00 |
| PGD-10 recall ε=4/255 | 0.79 ± 0.22 | 0.00 ± 0.00 |
| PGD-10 recall ε=8/255 | 0.56 ± 0.30 | 0.00 ± 0.00 |
| Transfer recall ε=4/255 (same-arch surrogate) | 0.90 ± 0.07 | 0.00 ± 0.00 |

Adaptive attack on robust_v1 itself (decision counts out of 21 defective boards): see `reports/phase4.md`.

## Test set (Step 9, run once; pcb1 test: 220 images, 21 defective)
- Defective boards: 0 PASS, 5 REFER, 16 FAIL.
- Good boards: 157 PASS, 41 REFER, 1 FAIL (21% of all boards referred).
- Full test results (PGD, corruptions, product shift): `reports/final_test.md`.

## Attack budgets and threat model
Digital L∞ perturbations of the uploaded full-resolution image, ε ∈ {1, 2, 4, 8}/255 on the [0, 1] scale, rounded to uint8; white-box, transfer and adaptive attacks (`reports/threat_model.md`). **No claim of physical-world robustness.**

## Calibration
Temperature scaling on clean validation: ECE 0.2867 → 0.0772. Calibration is about honest confidence on clean data, not about attacks.

## Known failure modes
- Larger perturbations break it (see ε = 8/255 column); robustness is bounded, not absolute.
- One-sided robustness: attacks rarely hide a defect, but they *can* force false rejects of good boards (family PGD false-reject rate ≈ 0.7 at ε = 4/255, 1.0 at 8/255; **robust_v1 itself: 0.97 already at ε = 2/255**) and push defective boards into REFER. It fails safe (nothing defective passes) but an attacker can stop the line (`reports/sens_gan.md`).
- Not corruption-robust: Gaussian blur (σ = 3 px) makes it reject almost every good board.
- About 23% of validation boards fall in the REFER band, so a human review step is required.
- Deployed by a disclosed post-hoc deviation from the pre-registered selection rule (Amendment 3, reports/phase4.md).
- Clean-performance cost relative to the undefended baseline (see table).
- Trained on one board type in a fixed setup: any change of product, camera, lighting or pose is out of distribution and needs new pilot data and re-validation (risk register).
- ~21 defective validation images: every recall number has wide uncertainty (bootstrap CIs in phase reports).
- Grad-CAM shows where the score came from, approximately; it is not a defect segmentation.

## Intended use
Decision support for a quality engineer, with REFER to a human for uncertain cases, an audit log and operator override (Step 6). Not for autonomous rejection without human review.
