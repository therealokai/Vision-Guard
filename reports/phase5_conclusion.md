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
