#!/usr/bin/env bash
# Phase 2: G0/G1/G2 x data level 25/50/100 x seeds 0,1,2 (27 runs). Needs data/synth/ from:
#   python -m src.gan.build --subset pcb1 --levels 25 50 100
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate okai
mkdir -p results/phase2
for seed in 0 1 2; do
  for L in 25 50 100; do
    for G in G0 G1 G2; do
      python -m src.train configs/phase2/${G}_L$L.yaml --seed $seed
    done
  done
done 2>&1 | grep --line-buffered -v Warning | tee results/phase2/run.log
