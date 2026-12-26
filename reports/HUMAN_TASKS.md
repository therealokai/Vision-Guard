# Human tasks (things the AI assistant cannot or should not do for the team)

Tick a box when done and write your name + date. **Blocking** = must be done before the item it blocks.
The step-by-step explanation of everything built so far is in [`BUILD_LOG.md`](BUILD_LOG.md).

## Do soon (cheap now, expensive later)

- [x] **Declare AI assistance according to your course rules.** Large parts of the code, analysis and
      reports were produced with an AI coding assistant. Check the module's academic-integrity policy and
      add the required statement to the final report. *Blocks: submission.*
- [x] **Back up the repository.** The git repo exists only on this laptop. Create a private remote
      (GitHub/GitLab) and push. Data is git-ignored (re-downloadable, see `reports/provenance.md`).
- [x] **Error-cost ratio 5:1** — confirmed by the whole team, 2026-12-26.

## Review before the final report (not blocking the next steps)

- [ ] **GAN visual review** — open `reports/gan_quality_audit.md`, look at the sample grids and composites,
      then confirm or correct the per-sample table in `reports/gan_visual_review.md` and sign it.
      The brief requires a *human* quality check; the current table is a first pass by the AI assistant.
      Step-by-step instructions and a fill-in table are at the end of `reports/gan_visual_review.md`.
- [x] **Near-duplicate rule** — look at 5–10 linked pairs (list in `data/index_pcb1.csv`, column `group`)
      and confirm they are re-shots of the same board. Rule explained in `reports/data_inventory.md`.
- [x] **Licence question for the supervisor** — ImageNet-pretrained weights (used by baseline_v1) have
      non-commercial terms. Ask whether a statement in the model card is enough for the capstone.
      Context: `reports/licenses.md`.
- [ ] **Read every report end to end** (`reports/phase*.md`, `data_inventory.md`, `gan_quality_audit.md`) and
      challenge any claim you cannot defend in the viva. Every number should be traceable to
      `results/**/metrics.json`.
- [x] **Split choice** — we use our own 60/20/20 split, not VisA's official split (reason: the brief demands an
      untouched test set). Optionally confirm with the supervisor.

- [x] **Deployment choice** — decided 2026-12-26: ship **robust_v1** (0 of 21 defective test boards passed; only
  attack-robust model; 21% referrals accepted because the product keeps a human review step). baseline_v1 stays as
  the one-line rollback. Recorded in `FINAL_REPORT.md` and `phase4_conclusion.md`.

## Later steps that need people

- [ ] **Step 6 — try the product as a user** (do it while rehearsing the demo): upload images in the dashboard, use
      the reviewer override, download a report; note anything confusing. The full flow is already covered by the
      automated browser test (`scripts/e2e_dashboard.py`). Reviewer token chosen: `demo-token` for the demo only;
      change `VG_REVIEWER_TOKENS` in `docker-compose.yml` for any real use.
- [x] **Step 9 — one-time test evaluation: done 2026-12-26** (`results/test/RUN_ONCE.lock`; results in
  `reports/final_test.md`, filled into `FINAL_REPORT.md` §9). Do **not** run it again. Read the conclusion and check
  you agree with how it is described.
- [ ] **Hugging Face weights**: upload once (`python -m src.hf_models upload --repo TheRealOKAI/visionguard-models`,
      after `hf auth login`), so anyone can run the demo or regenerate reports without retraining (README §2b).
- [x] **Step 10 — commercial section** — decided 2026-12-26: on-premise licence per production line plus a
      per-product validation package (option 1); enterprise subscription as the follow-on. Every team member
      should still be able to explain it in the viva.
- [ ] **Step 10 — slides, demo script rehearsal, and record the backup demo video** (screen recording of
      `docker compose up` → upload → verdict → override → report download).
- [ ] **Reproducibility check on a second machine** (optional but strong): clone, follow the README,
      reproduce one Phase 1 number.

## Done

_(move ticked items here)_
