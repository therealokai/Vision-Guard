# Human tasks (things the AI assistant cannot or should not do for the team)

Tick a box when done and write your name + date. **Blocking** = must be done before the item it blocks.
The step-by-step explanation of everything built so far is in [`BUILD_LOG.md`](BUILD_LOG.md).

## Do soon (cheap now, expensive later)

- [x] **Declare AI assistance according to your course rules.** Large parts of the code, analysis and
      reports were produced with an AI coding assistant. Check the module's academic-integrity policy and
      add the required statement to the final report. *Blocks: submission.*
- [ ] **Back up the repository.** The git repo exists only on this laptop. Create a private remote
      (GitHub/GitLab) and push. Data is git-ignored (re-downloadable, see `reports/provenance.md`).
- [ ] **Agree the error-cost ratio (5:1).** The decision threshold assumes a missed defect costs 5× a
      false reject (same ratio as the brief's RL reward). This is a business assumption: confirm it as a
      team or pick another ratio and tell the assistant (re-thresholding takes seconds; baseline_v1 is
      frozen, so a change would be reported as a sensitivity analysis, not a silent edit).

## Review before the final report (not blocking the next steps)

- [ ] **GAN visual review** — open `reports/gan_quality_audit.md`, look at the sample grids and composites,
      then confirm or correct the per-sample table in `reports/gan_visual_review.md` and sign it.
      The brief requires a *human* quality check; the current table is the assistant's first pass.
      If you reject many samples, ask the assistant to rebuild the synthetic sets and re-run the 9 G2 runs
      (~15 min); otherwise nothing changes.
- [ ] **Near-duplicate rule** — look at 5–10 linked pairs (list in `data/index_pcb1.csv`, column `group`)
      and confirm they are re-shots of the same board. Rule explained in `reports/data_inventory.md`.
- [ ] **Licence question for the supervisor** — ImageNet-pretrained weights (used by baseline_v1) have
      non-commercial terms. Ask whether a statement in the model card is enough for the capstone.
      Context: `reports/licenses.md`.
- [ ] **Read every report end to end** (`reports/phase*.md`, `data_inventory.md`, `gan_quality_audit.md`) and
      challenge any claim you cannot defend in the viva. Every number should be traceable to
      `results/**/metrics.json`.
- [ ] **Split choice** — we use our own 60/20/20 split, not VisA's official split (reason: the brief demands an
      untouched test set). Optionally confirm with the supervisor.

- [ ] **Deployment choice (Phase 4, Amendment 3).** The pre-registered rule picked the undefended baseline; the AI
  deployed P4+GAN as `robust_v1` instead (disclosed). robust_v1 resists defect-hiding attacks but refers ~23% of
  boards to a human and false-rejects most good boards under blur; baseline_v1 has the best clean/corruption
  behaviour and zero attack robustness. Decide which the product ships (rollback is one config line) and whether
  you accept the deviation — read `reports/phase4.md` "Selection" and the conclusion.

## Later steps that need people

- [ ] **Step 6 — try the product as a user**: upload images in the dashboard, use the reviewer override,
      download a report; note anything confusing. Choose the reviewer token(s) for the demo.
- [ ] **Step 9 — run the one-time test evaluation (the team chose to do this at the end).** Nothing has touched the
  test split yet. With the `okai` env active, on the GPU machine (~40 min):
  `python -m src.step9 run && python -m src.step9 report`. It refuses to run twice (`results/test/RUN_ONCE.lock`);
  if it crashes midway, `python -m src.step9 run --resume` fills in only the missing parts. Then write
  `reports/final_test_conclusion.md`, re-run `python -m src.step9 report`, fill the "pending Step 9" lines in
  `reports/FINAL_REPORT.md` and `reports/commercial.md`, and commit. One team member should witness it.
- [ ] **Step 10 — commercial section**: customer value, business model and reality check need your judgement
      (the assistant can draft, the team must own it).
- [ ] **Step 10 — slides, demo script rehearsal, and record the backup demo video** (screen recording of
      `docker compose up` → upload → verdict → override → report download).
- [ ] **Reproducibility check on a second machine** (optional but strong): clone, follow the README,
      reproduce one Phase 1 number.

## Done

_(move ticked items here)_
