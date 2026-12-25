#!/usr/bin/env bash
# Phase 1 sweep: every model x seeds 0,1,2 on pcb1. Log: results/phase1/run.log
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate okai
mkdir -p results/phase1
for seed in 0 1 2; do
  python -m src.models.classical configs/phase1/svm.yaml --seed $seed
  for m in scratch r18_frozen r50_frozen r18_partial r18_full; do
    python -m src.train configs/phase1/$m.yaml --seed $seed
  done
done 2>&1 | grep -v Warning | tee results/phase1/run.log
