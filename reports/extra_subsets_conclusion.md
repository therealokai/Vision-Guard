## Conclusion

| Part of H8 | Outcome | Evidence (validation) |
|---|---|---|
| (a) baseline PR-AUC ≥ 0.95 on every subset | **Confirmed** | pcb2 0.997, pcb3 0.989, pcb4 0.991. This holds on pcb4 too, which has different defect types. |
| (b) at 25% defects, G2 does not beat G1 by > 1 seed std | **Confirmed on all three** | G2 − G1 (paired) = +0.010 ± 0.016, +0.005 ± 0.064, +0.002 ± 0.027: never outside one std. GAN data is roughly on par with ordinary augmentation, as on pcb1. Both beat no augmentation on pcb2–pcb4, unlike pcb1. |
| (c) PGD-10 ε = 1/255 drives baseline recall ≤ 0.10 | **Confirmed on all three** | recall 0.00 / 0.02 / 0.00 |
| (d) PGD adversarial training raises recall at ε = 2/255 well above baseline | **Falsified on all three** | P4 recall 0.00 everywhere. Clean recall also collapsed on pcb3 (0.05) and pcb2 (0.73). |

**What this adds.**
- The pcb1 conclusions about the baseline, GAN augmentation and vulnerability are not artefacts of one board: they
  replicate on three more boards.
- The failure of the pre-registered adversarial-training recipe also replicates.
- We ran the *pre-registered* P4 recipe here, as written before any pcb2–pcb4 result was seen. The recipe that worked
  on pcb1 (P4+GAN at 100% data, Phase 4 Amendment 2/3) was **not** tested on pcb2–pcb4. It needs a 100%-level GAN per
  board and three seeds, which did not fit in the compute budget. Whether GAN-assisted adversarial training generalises
  across boards is therefore open.

**Limits.**
- One P4 seed per subset.
- 18–22 defective validation images per subset.
- One GAN per subset at the 25% level only.
- Validation only. The pcb2–pcb4 baselines are evaluated once on their test splits in Step 9.
- Clean recall on the attack path (e.g. pcb2 0.97) can differ slightly from the training-code number (1.00), because the
  attack path re-reads the full-resolution JPEG and resizes it with OpenCV, as the service does.
