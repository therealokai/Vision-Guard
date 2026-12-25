#!/usr/bin/env bash
# Phase 4 training: corruption-aug (Caug), adversarial training (P4), adversarial training + GAN (P4_GAN); seeds 0-2.
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate okai
mkdir -p results/phase4
for seed in 0 1 2; do
  for m in Caug P4 P4_GAN; do
    python -m src.train configs/phase4/$m.yaml --seed $seed
  done
done 2>&1 | grep --line-buffered -v Warning | tee results/phase4/train.log
