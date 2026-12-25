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
