# Phase 3 hypothesis and protocol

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
