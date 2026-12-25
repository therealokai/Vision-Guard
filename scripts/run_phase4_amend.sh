#!/usr/bin/env bash
# Phase 4 Amendment 2 families (see reports/phase4_preregistration.md)
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate okai
for seed in 0 1 2; do for m in P4_aug P4W_GAN; do python -m src.train configs/phase4/$m.yaml --seed $seed; done; done 2>&1 \
  | grep --line-buffered -v Warning | tee results/phase4/train_amend.log
