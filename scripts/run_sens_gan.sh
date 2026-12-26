#!/usr/bin/env bash
# GAN sensitivity analysis (validation only): strict synthetic sets -> 9 G2 runs + 3 P4+GAN runs -> PGD-10 on validation.
# Needs: python -m src.gan.build --levels 25 50 100 --strict
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate okai
mkdir -p results/sens_gan
{
for seed in 0 1 2; do for L in 25 50 100; do python -m src.train configs/sens_gan/G2s_L$L.yaml --seed $seed; done; done
for seed in 0 1 2; do python -m src.train configs/sens_gan/P4_GANs.yaml --seed $seed; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m src.attacks.run --sens
} 2>&1 | grep --line-buffered -v Warning | tee results/sens_gan/run.log
