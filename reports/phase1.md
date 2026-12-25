# Phase 1 — CNN + transfer learning (pcb1)

## Hypothesis and protocol

Written 2026-12-25, while the 3-seed sweep was running and before any of its results were read.

**Disclosure — results already seen when this was written:**
- a 2-epoch smoke test of ResNet-18 partial fine-tuning (seed 0, validation AUROC 0.977, PR-AUC 0.83),
  run only to check that the code works;
- one development run of the classical SVM (seed 0, C grid {0.1, 1, 10}; validation AUROC 0.993,
  PR-AUC 0.934). Because it chose the edge of the grid, C = 100 was added before the sweep.

So the classical baseline is known to be strong; H1b below is written knowing that and is a real risk of
falsification, not a safe bet.

**Hypothesis H1.** On VisA pcb1 with ~58 training defects, an ImageNet-pretrained ResNet-18 with partial
fine-tuning (Model C) reaches higher validation PR-AUC than (a) a small CNN trained from scratch (Model A)
and (b) the same backbone frozen with a new linear head (Model B). Falsified if C's mean PR-AUC over 3
seeds is not above both A and B, or if the gap is within one seed standard deviation.

**H1b (secondary).** Model C beats the classical HOG + colour-histogram SVM on validation PR-AUC.

**Ablation.** A (scratch) vs B (frozen ResNet-18, also ResNet-50) vs C (ResNet-18 layer4 + head);
bonus: full fine-tuning. Classical SVM as the non-deep reference.

**Fixed protocol.**
- Data: `splits/pcb1_{train,val}.txt` (seed 0). Test set not touched.
- Input: `configs/preprocess.yaml` v1: 384x384 INTER_AREA, [0,1] pixels, ImageNet mean/std inside the model.
- Augmentation: random horizontal + vertical flips for every CNN (SVM: none).
- Loss: BCE with `pos_weight = n_normal / n_defect` (same for all). AdamW, one-cycle LR, bf16 autocast, batch 16.
- Model selection: epoch with best validation PR-AUC. Seeds 0, 1, 2. Report mean ± std + bootstrap 95% CI.
- Decision threshold: minimize `5·FN + 1·FP` on validation (missed defect = 5x false reject, the same ratio
  as the brief's RL reward −100 vs −20). Ties go to the lower (safer) threshold.
- Known bias: threshold-dependent numbers are measured on the same validation set used to pick the
  threshold, so they are optimistic; AUROC / PR-AUC are threshold-free. The unbiased number is the
  one-time test evaluation in Step 9.
- Baseline selection rule: lowest validation cost per image at the chosen threshold (mean over seeds),
  then highest PR-AUC, then lower inference time.


## Results (validation, 3 seeds, mean ± std)

### Detection

| Model | Recall | False-accept | False-reject | Precision | F1 | Bal. acc | AUROC | PR-AUC | PR-AUC 95% CI | Cost/img |
|---|---|---|---|---|---|---|---|---|---|---|
| Classical: HOG + colour hist + RBF SVM | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.046 ± 0.000 | 0.700 ± 0.000 | 0.824 ± 0.000 | 0.977 ± 0.000 | 0.993 ± 0.000 | 0.934 ± 0.000 | [0.838, 0.996] | 0.041 ± 0.000 |
| A: small CNN from scratch | 0.937 ± 0.022 | 0.063 ± 0.022 | 0.015 ± 0.000 | 0.868 ± 0.003 | 0.901 ± 0.012 | 0.961 ± 0.011 | 0.991 ± 0.001 | 0.953 ± 0.007 | [0.871, 0.998] | 0.045 ± 0.011 |
| B: ResNet-18 frozen + linear head | 0.921 ± 0.045 | 0.079 ± 0.045 | 0.190 ± 0.006 | 0.341 ± 0.012 | 0.498 ± 0.019 | 0.865 ± 0.022 | 0.879 ± 0.012 | 0.437 ± 0.023 | [0.256, 0.639] | 0.210 ± 0.021 |
| B: ResNet-50 frozen + linear head | 0.873 ± 0.022 | 0.127 ± 0.022 | 0.145 ± 0.009 | 0.393 ± 0.014 | 0.542 ± 0.014 | 0.864 ± 0.011 | 0.905 ± 0.004 | 0.527 ± 0.004 | [0.315, 0.702] | 0.192 ± 0.011 |
| C: ResNet-18 partial FT (layer4 + head) | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.019 ± 0.005 | 0.853 ± 0.032 | 0.920 ± 0.019 | 0.991 ± 0.002 | 0.999 ± 0.001 | 0.989 ± 0.005 | [0.959, 1.000] | 0.017 ± 0.004 |
| Bonus: ResNet-18 full FT | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.005 ± 0.004 | 0.956 ± 0.036 | 0.977 ± 0.019 | 0.997 ± 0.002 | 1.000 ± 0.000 | 0.998 ± 0.002 | [0.989, 1.000] | 0.005 ± 0.004 |

False-accept = defective board predicted normal (= 1 − recall). Cost/img = (5·FN + 1·FP) / images. 95% CI = bootstrap over validation images (1000 resamples), averaged over seeds.

### Operations

| Model | Train s | Params | Trainable | ms/img | Train GPU MB |
|---|---|---|---|---|---|
| Classical: HOG + colour hist + RBF SVM | 6 | 3.13M | - | 3.7 (CPU) | 0 |
| A: small CNN from scratch | 95 | 0.59M | 0.590M | 0.8 | 821 |
| B: ResNet-18 frozen + linear head | 28 | 11.18M | 0.001M | 1.3 | 555 |
| B: ResNet-50 frozen + linear head | 76 | 23.51M | 0.002M | 2.7 | 831 |
| C: ResNet-18 partial FT (layer4 + head) | 35 | 11.18M | 8.394M | 1.3 | 652 |
| Bonus: ResNet-18 full FT | 66 | 11.18M | 11.177M | 1.3 | 862 |

Inference: batch 1, after 10 warm-up runs, CUDA-synchronized, bf16 autocast, RTX 5060 Laptop GPU (other processes were holding ~4.6 GB of its memory). SVM timed on CPU including feature extraction.

### Confusion matrices (TP/FN/FP/TN per seed 0 | 1 | 2)

| Model | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Classical: HOG + colour hist + RBF SVM | 21/0/9/187 | 21/0/9/187 | 21/0/9/187 |
| A: small CNN from scratch | 19/2/3/193 | 20/1/3/193 | 20/1/3/193 |
| B: ResNet-18 frozen + linear head | 20/1/39/157 | 18/3/37/159 | 20/1/36/160 |
| B: ResNet-50 frozen + linear head | 18/3/30/166 | 18/3/26/170 | 19/2/29/167 |
| C: ResNet-18 partial FT (layer4 + head) | 21/0/3/193 | 21/0/3/193 | 21/0/5/191 |
| Bonus: ResNet-18 full FT | 21/0/0/196 | 21/0/2/194 | 21/0/1/195 |

## Threshold choice

Missing a defective board (false accept) ships a faulty product; rejecting a good board costs a re-check. We set the cost ratio to 5:1, the same ratio the brief uses for its RL reward (−100 false accept vs −20 false reject). The threshold minimizing validation cost is chosen per run; ties go to the lower threshold (fewer misses). With only ~21 validation defects, each missed defect moves recall by ~5 points, so the threshold is noisy; the test set in Step 9 gives the unbiased check.

## Gallery

![gallery](figures/phase1_gallery.png)

Model `r18_full`, seed 2 (median-PR-AUC seed, not the best one). Counts on validation: {'True defect (TP)': 21, 'Missed defect (FN)': 0, 'False reject (FP)': 1, 'Correct pass (TN)': 195}.

## Selected baseline

By the pre-registered rule (lowest cost → highest PR-AUC → fastest): **Bonus: ResNet-18 full FT**. Added after seeing the results (not pre-registered): only CNNs are eligible, because the product needs a differentiable model for Grad-CAM, gradient attacks and adversarial retraining. This does not change the choice: the SVM's cost per image is higher than the selected model's.

Frozen to `models/registry/baseline_v1/` (read-only): seed 2, threshold 0.4090, model SHA-256 `94d6babd25324ade…`.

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

