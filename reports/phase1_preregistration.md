# Phase 1 hypothesis and protocol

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
