# Phase 5 (BONUS) — RL budgeted inspection: hypothesis and protocol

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
