# Phase 5 (BONUS) — RL budgeted inspection (pcb1)

## Hypothesis and protocol

Written 2026-12-25, before any RL code was run. **Disclosure — already known:** Phase 1–3 results and the
first Phase 4 training run (P4 seed 0: clean validation recall 0.95). No patch-level or RL result had been seen.

## Formulation (software only — no camera control is claimed)
- **Hidden state:** full-resolution image (1404×1070), its label and mask, a 4×4 tile grid (16 tiles).
- **Cheap, always visible:** a thumbnail-based per-tile saliency prior (difference of each tile of a 48×48
  grey thumbnail from the mean TRAIN normal board, minimum over the 0° and 180° orientations).
- **Expensive action:** inspecting a tile runs the **patch detector** on that full-resolution tile (resized
  to 192×192 — ~2× more detail per tile than the 384×384 full-image model sees).
- **Patch detector:** ResNet-18 initialised from the robust CNN weights (`robust_v1` if available, else
  baseline_v1), fine-tuned to score tiles (label = tile contains ≥ 2 mask pixels at 384 px). TRAIN images
  only. To avoid over-confident scores in RL training, RL *training* episodes use **out-of-fold** patch scores
  (2-fold cross-fitting on TRAIN images); validation/test episodes use the detector trained on all TRAIN images.
  Patch scores are cached for deterministic simulation; only revealed tiles enter the agent state.
- **Evidence aggregator:** p = max patch score over revealed tiles (0 before any reveal).
- **Observation (50 values):** 16 saliency priors, 16-bit revealed mask, 16 revealed patch scores (0 if hidden),
  p, remaining budget / 16. **The label never enters the observation.**
- **Actions (19):** inspect one unvisited tile (16), PASS, FAIL, REFER. Visited tiles are masked.
- **Budget:** 16 tiles. **Mandatory fallback** when the budget is exhausted: FAIL if p ≥ τ else PASS
  (τ = patch-score threshold minimising 5·FN + 1·FP on out-of-fold TRAIN image scores).
- **Reward (brief, illustrative):** −1 per tile, +10 correct PASS/FAIL, −100 false accept, −20 false reject,
  −5 REFER.

## Agent
DQN with action masking, experience replay (50k), target network (sync every 500 steps), Double-DQN targets,
ε-greedy 1.0 → 0.05, MLP 50→128→128→19, 3 seeds, episodes = one TRAIN image each, sampled uniformly.

## Baselines (same patch scores, same aggregator, same fallback rule)
Full-image robust CNN (one pass, its own threshold); random tile order; fixed raster order; saliency-first order.
Tile baselines inspect k tiles then decide by τ; k = 1…16 gives a cost curve.

## Hypothesis
**H5.** On held-out validation images, the DQN policy reaches the full-image CNN's defect recall while
inspecting fewer than 8 of 16 tiles on average, and at equal tile count it has higher recall than
saliency-first. Falsified if DQN recall is lower than the best non-RL baseline at the same mean tile count.

## Validity rules
Episodes split by image (TRAIN / VAL; TEST only in Step 9). Real compute is timed (ms per patch-detector call
and per full-image call, batch 1, GPU, synchronized) — tile count alone is not claimed as latency.
**Sensitivity analysis:** false-accept penalty ∈ {−50, −100, −200} and tile cost ∈ {−0.5, −1, −2}
(one factor at a time, 1 seed each).
**Decision gate:** keep RL only if it lowers measured inspection cost without more missed defects than the
strongest non-RL baseline; otherwise report the negative result.


## Patch detector

Initialised from `robust_v1`. Tile-level validation AUROC 0.965, PR-AUC 0.671. Image-level (max over 16 tiles) validation AUROC 0.993; out-of-fold TRAIN AUROC 0.931. Fallback threshold τ = 0.997.

**Measured compute (batch 1, GPU, synchronized):** one patch call 1.59 ms; one full-image call 2.80 ms. So inspecting more than 1.8 tiles costs more GPU time than one full-image pass.

## Results (validation, 217 images, 21 defective)

recall = defective boards not passed (FAIL or REFER); est. ms = tiles × patch-call time (thumbnail cost ignored).

| Policy | recall_fail_or_refer | false_accepts | false_rejects | refer_rate | mean_tiles | mean_return | est_ms_per_image |
|---|---|---|---|---|---|---|---|
| DQN (main reward, 3 seeds) | 0.25 ± 0.32 | 15.67 ± 6.81 | 1.67 ± 2.89 | 0.00 ± 0.00 | 0.22 ± 0.38 | 1.60 ± 2.70 | 0.36 ± 0.60 |
| Full-image CNN (robust_v1) | 0.95 | 1.00 | 38.00 | 0.00 | - | nan | 2.80 |
| fixed raster, k=2 | 0.00 | 21.00 | 0.00 | 0.00 | 2.00 | -2.65 | 3.17 |
| fixed raster, k=4 | 0.05 | 20.00 | 0.00 | 0.00 | 4.00 | -4.14 | 6.34 |
| fixed raster, k=8 | 0.05 | 20.00 | 0.00 | 0.00 | 8.00 | -8.14 | 12.69 |
| fixed raster, k=16 | 0.62 | 8.00 | 0.00 | 0.00 | 16.00 | -10.06 | 25.38 |
| random, k=2 | 0.10 | 19.00 | 0.00 | 0.00 | 2.00 | -1.63 | 3.17 |
| random, k=4 | 0.14 | 18.00 | 0.00 | 0.00 | 4.00 | -3.12 | 6.34 |
| random, k=8 | 0.43 | 12.00 | 0.00 | 0.00 | 8.00 | -4.08 | 12.69 |
| random, k=16 | 0.62 | 8.00 | 0.00 | 0.00 | 16.00 | -10.06 | 25.38 |
| saliency-first, k=2 | 0.19 | 17.00 | 0.00 | 0.00 | 2.00 | -0.62 | 3.17 |
| saliency-first, k=4 | 0.48 | 11.00 | 0.00 | 0.00 | 4.00 | 0.42 | 6.34 |
| saliency-first, k=8 | 0.52 | 10.00 | 0.00 | 0.00 | 8.00 | -3.07 | 12.69 |
| saliency-first, k=16 | 0.62 | 8.00 | 0.00 | 0.00 | 16.00 | -10.06 | 25.38 |

![rl](figures/phase5_rl.png)

### Equal-recall comparison (vs DQN mean missed defects)

| policy | tiles needed for ≤ DQN misses | false rejects there |
|---|---|---|
| fixed raster | 10 | 0 |
| random | 5 | 0 |
| saliency-first | 3 | 0 |

### Reward sensitivity (DQN, seed 0, one factor changed at a time)

| Variant | recall_fail_or_refer | false_accepts | false_rejects | refer_rate | mean_tiles | mean_return | est_ms_per_image |
|---|---|---|---|---|---|---|---|
| fa50 | 0.00 | 21.00 | 0.00 | 0.00 | 0.00 | 4.19 | 0.00 |
| fa200 | 0.00 | 21.00 | 0.00 | 0.00 | 0.00 | -10.32 | 0.00 |
| tile0.5 | 0.48 | 11.00 | 0.00 | 0.00 | 0.75 | 4.05 | 1.19 |
| tile2 | 0.00 | 21.00 | 0.00 | 0.00 | 0.00 | -0.65 | 0.00 |

## Conclusion

### Hypothesis (validation, 3 seeds)
| Hypothesis | Outcome | Evidence |
|---|---|---|
| **H5** DQN reaches the full-image CNN's recall with < 8 tiles, and beats saliency-first at equal tile count | **Falsified** | DQN recall 0.25 ± 0.32 (full-image CNN 0.95). Saliency-first needs only 3 tiles to miss no more defects than the DQN. |

Per seed (validation, 21 defective boards):

| Seed | Recall | Missed defects | False rejects | Mean tiles |
|---|---|---|---|---|
| 0 | 0.00 | 21 | 0 | 0.00 |
| 1 | 0.62 | 8 | 5 | 0.66 |
| 2 | 0.14 | 18 | 0 | 0.01 |

### What happened
1. **The agent learned to decide without looking.**
   - Seed 0 and all four reward-sensitivity runs except `tile0.5` converged to "PASS every board, inspect nothing".
   - Seed 2 is almost the same.
   - Seed 1 and `tile0.5` (recall 0.48) learned to FAIL from the cheap saliency prior alone, still inspecting under one tile per image.
   - Seed 0 does the same on its own TRAIN images (0 of 58 defects caught), so this is a training failure, not overfitting.
2. **Why "always PASS" is attractive under this reward.**
   - With 9.7% defective boards, always-PASS earns about −0.6 per image: +10 on 90% of boards, −100 on 10%.
   - Inspecting costs −1 per tile. Even all 16 tiles only reach recall 0.62, because the fallback threshold τ = 0.997 is very strict.
   - So for most of training, exploring tiles looked worse than guessing. DQN with ε-greedy exploration did not escape that local optimum in 40 000 episodes.
3. **Changing the reward did not fix it.**
   - A larger miss penalty (`fa200`) or tile cost (`tile2`) still gave always-PASS.
   - Only a cheaper tile (`tile0.5`) produced a partly useful policy.
   - These are one seed each, so they are weak evidence.
4. **Compute cannot rescue it either.**
   - One patch call takes 1.59 ms and one full-image call 2.80 ms. Any policy inspecting more than about 2 tiles costs more GPU time than the full-image model.
   - Every tile policy that reaches useful recall needs 8–16 tiles.

### Decision gate
**RL is not kept.** It does not lower the measured inspection cost without more missed defects than the strongest non-RL baseline. The full-image CNN misses 1 of 21 in 2.8 ms; the best DQN seed misses 8.
The product uses the full-image robust_v1 model only. This is reported as a negative result.

### Limits and what might change the outcome
- The tile-level patch detector is the bottleneck: image-level AUROC is 0.993, but at τ = 0.997 even all 16 tiles catch only 62%.
- A calibrated fallback threshold, a class-balanced replay buffer, or reward shaping for inspecting tiles could make RL competitive. None of these was pre-registered or run.
- The full-image row uses the raw cost threshold with no REFER band (38 false rejects). The deployed service sends those boards to REFER instead (Phase 4).
- 3 main seeds; sensitivity runs use one seed each. Validation only; RL is not part of the Step 9 test.
- Software simulation only: no camera control is claimed.

