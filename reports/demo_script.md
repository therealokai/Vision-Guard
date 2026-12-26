# Demo script (≈ 6 minutes) + backup video checklist

**Before the demo:** `docker compose up --build` has finished; open http://localhost:8080 (web UI; the Streamlit dashboard on :8501 works the same way if started with `--profile streamlit`) and
http://localhost:8000/docs (API). Have three images ready from the pcb1 **test** split (already used once in Step 9, so
showing them is fine): one clearly defective, one good, and one whose score falls in the REFER band if available
(`results/test/robust_v1_decisions.csv` lists verdicts). Reviewer token: `demo-token`.

| Time | Show | Say |
|---|---|---|
| 0:00 | Sidebar: model `robust_v1`, product pcb1 | "One product, a frozen, versioned model. Everything you see is logged against this version." |
| 0:30 | Upload the **defective** board → FAIL, score, heatmap | "Calibrated defect probability, decision from a documented threshold. The heatmap is approximate — it shows where the score came from, not a defect mask." |
| 1:30 | Upload the **good** board → PASS | "Same pipeline; the uncertainty note tells the operator how close it was to the boundary." |
| 2:00 | Upload the **REFER** board (or explain the band) | "Uncertain boards go to a human. The band was set on validation with the brief's costs: missing a defect 5×, a false reject 1×, a referral 0.25×." |
| 2:45 | Reviewer override with token → "Recorded by demo-reviewer" | "Only authorized reviewers can override; their decision is stored with the inspection." |
| 3:15 | Download report (HTML), open it | "Per-inspection report: hash, version, thresholds, time, heatmap, limitations, attribution." |
| 3:45 | History page | "Audit log: no file names, no pixels — a SHA-256 of the image." |
| 4:15 | Monitoring page | "False accepts/rejects where reviewers gave feedback, latency, and score drift (PSI) against validation." |
| 4:45 | Slide: Phase 3 gallery (attacked image looks identical, verdict flips) | "One grey level per pixel fooled the undefended model; that is why the deployed model is adversarially trained — and why we tested it with adaptive and black-box attacks." |
| 5:30 | Rollback: `VG_MODEL_VERSION=baseline_v1 docker compose up -d api`, then `/health` and History (both versions logged) | "Controlled rollback is one line; every inspection records which version decided." |

## Backup video (record once, keep with the submission)
- [ ] Screen-record the whole table above (OBS or the OS recorder), 1080p, voice-over optional.
- [ ] Include the terminal showing `docker compose up` and `curl localhost:8000/health`.
- [ ] Save as `reports/demo_backup.mp4` (or link it in the final report if it is too large for git).
