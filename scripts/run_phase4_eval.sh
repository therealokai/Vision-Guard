#!/usr/bin/env bash
# Phase 4 chain: amendment training -> attacks on all Phase 4 models -> corruptions -> U-Net bonus (3 seeds)
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate okai
[ "${SKIP_TRAIN:-0}" = 1 ] || bash scripts/run_phase4_amend.sh
python -m src.attacks.run --phase4 2>&1 | grep --line-buffered -v Warning | tee results/phase4/attacks.log
python -m src.defense.evaluate corruptions 2>&1 | grep --line-buffered -v Warning | tee results/phase4/corruptions.log
for s in 0 1 2; do python -m src.train_unet --seed $s; done 2>&1 | grep --line-buffered -v Warning | tee results/unet.log
