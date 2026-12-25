# Step 8 (BONUS) — key experiments on all four VisA PCB subsets

## Hypothesis (written 2026-12-25, before any pcb2–pcb4 model was trained)
**Disclosure:** all pcb1 results (Phases 1–4) were known. No pcb2–pcb4 result had been seen.

**H8.** The pcb1 conclusions replicate on pcb2, pcb3 and pcb4: (a) the ResNet-18 full fine-tune baseline
reaches validation PR-AUC ≥ 0.95; (b) at 25% of training defects, GAN augmentation (G2) does not beat
ordinary augmentation (G1) by more than one seed std; (c) white-box PGD-10 at ε = 1/255 drives baseline recall
to ≤ 0.10; (d) PGD adversarial training raises PGD-10 recall at ε = 2/255 well above the baseline.
Each part is judged per subset; pcb4 has different defect types (extra, dirt, damage, wrong place, burnt),
so (a)–(b) are the strongest test there.

**Protocol.** Identical code, hyper-parameters, split rule (seed 0, 60/20/20, near-duplicate linking) and
attack settings as pcb1. Phase 4 uses one seed per subset (compute limit, stated). Validation only.

## Phase 1 baseline (ResNet-18 full FT, validation, 3 seeds)

| Subset | Defect types | Val defects | Recall | False-reject | AUROC | PR-AUC |
|---|---|---|---|---|---|---|
| pcb1 | bent, melt, missing, scratch | 21 | 1.000 ± 0.000 | 0.005 ± 0.004 | 1.000 ± 0.000 | 0.998 ± 0.002 |
| pcb2 | bent, melt, missing, scratch | 22 | 1.000 ± 0.000 | 0.007 ± 0.002 | 1.000 ± 0.000 | 0.997 ± 0.001 |
| pcb3 | bent, melt, missing, scratch | 20 | 1.000 ± 0.000 | 0.008 ± 0.005 | 0.999 ± 0.001 | 0.989 ± 0.006 |
| pcb4 | burnt, damage, dirt, extra, missing, scratch, wrong place | 18 | 1.000 ± 0.000 | 0.016 ± 0.008 | 0.999 ± 0.001 | 0.991 ± 0.005 |

## Phase 2 at 25% of training defects (validation PR-AUC, 3 seeds; one GAN per subset)

| Subset | G0 PR-AUC | G1 PR-AUC | G2 PR-AUC | G2 − G1 (paired) | G2 − G0 (paired) |
|---|---|---|---|---|---|
| pcb1 | 0.952 ± 0.007 | 0.913 ± 0.040 | 0.924 ± 0.003 | 0.011 ± 0.041 | -0.027 ± 0.004 |
| pcb2 | 0.930 ± 0.032 | 0.958 ± 0.007 | 0.968 ± 0.016 | 0.010 ± 0.016 | 0.038 ± 0.047 |
| pcb3 | 0.750 ± 0.078 | 0.822 ± 0.025 | 0.827 ± 0.048 | 0.005 ± 0.064 | 0.077 ± 0.112 |
| pcb4 | 0.955 ± 0.008 | 0.987 ± 0.019 | 0.989 ± 0.008 | 0.002 ± 0.027 | 0.034 ± 0.016 |

## Attacks: recall on defective boards under PGD-10 (full resolution, uint8, real service path)

P1 = undefended baseline (mean ± std over 3 seeds); P4 = PGD adversarial training (1 seed).

| Subset | P1 clean | P1 ε=1 | P1 ε=2 | P1 ε=4 | P4 clean | P4 ε=1 | P4 ε=2 | P4 ε=4 |
|---|---|---|---|---|---|---|---|---|
| pcb1 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.905 | 0.000 | 0.000 | 0.000 |
| pcb2 | 0.970 ± 0.021 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.727 | 0.000 | 0.000 | 0.000 |
| pcb3 | 1.000 ± 0.000 | 0.017 ± 0.024 | 0.017 ± 0.024 | 0.017 ± 0.024 | 0.050 | 0.000 | 0.000 | 0.000 |
| pcb4 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |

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

