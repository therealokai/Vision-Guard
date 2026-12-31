# VisionGuard AI — Build log (what we did and why)

This file is for the team. For each step it explains **what was built, why it was built that way, what
went wrong and how we fixed it, and what it means for later steps**. The detailed numbers live in the
per-phase reports linked from each section; this log is the story that connects them.

- Brief (source of truth): `VisionGuard_AI_MSc_Capstone_Project.pdf` (course material, not included in this repository)
- Task list we follow (with our additions): `vision-guard.md`
- Every step is a separate git commit, so `git log` shows the same order as this file.
- **What the team must do by hand:** [`HUMAN_TASKS.md`](HUMAN_TASKS.md).

**How to run anything:** `source ~/miniconda3/etc/profile.d/conda.sh && conda activate okai`, then run
the commands from the project root.

---

## Before starting: review of the task list

We checked `vision-guard.md` against the brief line by line. It covered ~90% well. We added:

| Added | Why |
|---|---|
| **Data-scarcity protocol** (train on 25% / 50% / 100% of the training defects) | The brief's research question is about GAN augmentation *"under controlled data scarcity"*. Without varying the amount of data we cannot answer it. |
| **Hypothesis written before each phase** | Brief §11: every phase needs a falsifiable hypothesis, an ablation and a fixed protocol. Writing it first stops us from fitting the story to the results. |
| **Bootstrap 95% confidence intervals** | Each validation set has only ~20 defects, so one missed defect moves recall by ~5 points. Mean ± std over 3 seeds alone hides this. |
| Phase 3: attack *both* baseline and GAN model; run the secondary attack (good board → reject) | Needed for the Phase 4 four-way table and for the research question (does GAN help robustness?). |
| Phase 4: corrupted data in the four-way table; calibration plot + ECE | Brief evaluates on "real manufacturing-style corruptions"; calibration needs a measurable before/after. |
| Product: product-profile check, per-product threshold, rollback, hashed image IDs, reviewer authorization | These are in the brief's workflow table (§07) and risk register (§12) but were missing. |
| GAN audit: written accept/reject per sample, memorization threshold, mask validity | Brief §04 asks for human + automated checks and valid labels/masks. |
| Environment section | Our GPU (RTX 5060, 8 GB, Blackwell) and 15 GB RAM set real limits on resolution and batch size. |

---

## Step 0 — Setup

**What.** Git repo, folder structure, pinned `requirements.txt`, seed/config/results helpers
(`src/utils.py`), and one shared model interface (`src/models/base.py`):
`Detector.predict(image) -> {score, label, heatmap}`.

**Why.**
- *One interface for every model* (SVM, CNNs, defended model, the API) means the evaluation code, the
  attacks and the service never need model-specific code. Swapping models is a one-line change.
- *Pixels are always in [0, 1]*, and any mean/std normalization happens **inside** the model. Reason: the
  adversarial budget (epsilon = 1/255 … 8/255) is defined on [0, 1] pixels. If normalization happened
  outside the model, an attack could silently be scaled wrong. The interface rejects 0–255 input.
- We use the existing conda env `okai` (PyTorch 2.11 + CUDA 13, works on the RTX 5060). Versions are
  pinned to exactly what is installed, so results can be reproduced.
- OpenCV was added (`opencv-python-headless`): the brief lists it, it gives one-line image corruptions
  (blur/JPEG/noise) for Phase 4, and the headless build works in Docker.

**Check.** 2 tests: a dummy model runs through the interface; 0–255 input is rejected.

---

## Step 1 — Data (VisA PCB subsets)

**What.** Downloaded VisA (1.93 GB, SHA-256 recorded), extracted the four PCB subsets, checked every
file, made train/val/test splits, made the data-scarcity subsets, and wrote provenance + licence reports.
Script: `python -m src.data.prepare --subsets pcb1 pcb2 pcb3 pcb4`.

**What the data looks like.** Each subset ≈ 1,000 normal + 100 defective images (~9% defects).
pcb1–3 share defect types (melt, missing, scratch, bent); pcb4 has different ones (extra, dirt, damage,
wrong place…). Some images have several defect types. Images are ~1400×1070. **Every image in a subset
is the same board design in a fixed pose.** 0 corrupt files.

**Decisions and why.**
- *Only VisA.* It is CC BY 4.0 (commercial use with attribution). DeepPCB (research-only) and MVTec AD
  (non-commercial) were **not downloaded at all**, so they cannot leak into the product.
- *Our own 60/20/20 split, stratified by defect type*, instead of VisA's official split, because the brief
  requires train / validation / untouched test. Split seed 0.
- *Nested scarcity subsets* (25% ⊂ 50% ⊂ 100% of training defects; normals unchanged), so a comparison
  across levels changes only the amount of defect data.

**Problem found: near-duplicate leakage.** Our first duplicate check (perceptual hash) missed boards that
were photographed twice: pcb1 files 0042/0043 ended up in train *and* validation. Because every board is
the same design in a fixed pose, unrelated boards often look as similar as true re-shots, so no global
similarity threshold works (we tested hash distances and pixel differences — no clean gap).
**Fix:** two images are linked when they are *adjacent in capture order* (consecutive file numbers) **and**
in the closest 1% of image pairs by similarity. Linked images always go to the same split. All re-shots we
found by eye are now kept together. Details: `reports/data_inventory.md`.

**Licence finding.** The pretrained ResNet weights are trained on ImageNet, whose terms are for
non-commercial research. Fine for the capstone; an open question for a commercial product. The
from-scratch CNN is the licence-clean fallback. Details: `reports/licenses.md`.

**Outputs.** `splits/*.txt`, `data/index_*.csv`, `reports/data_inventory.md`, `reports/provenance.md`,
`reports/licenses.md`.

---

## Step 2 — Phase 1: baselines + transfer learning

**What.** Six models on pcb1, 3 seeds each, identical data/resolution/augmentation:
classical HOG + colour histogram + SVM; A = small CNN from scratch; B = frozen ResNet-18 and ResNet-50
with a new head; C = ResNet-18 partial fine-tuning (last block + head); bonus = full fine-tuning.
Report: `reports/phase1.md`. Re-run: `bash scripts/run_phase1.sh && python -m src.phase1_report`.

**Fixed protocol and why.**
- *384×384 input* (`configs/preprocess.yaml`): small defects are still visible, and it fits the 8 GB GPU.
  Images are resized once and cached (`python -m src.data.cache`), so all models see identical pixels.
- *Class-weighted loss* (defects are ~9%): the same rule for every model, so no model wins by handling
  imbalance differently.
- *Best epoch picked on validation PR-AUC*; test set untouched.
- *Decision threshold from an error-cost rule:* a missed defect (false accept) costs **5×** a false reject.
  5:1 is the same ratio the brief uses in its RL reward (−100 vs −20). We pick the threshold that minimizes
  `5·FN + 1·FP` on validation.

**Results (validation, mean ± std over 3 seeds).**

| Model | Recall | False rejects | PR-AUC |
|---|---|---|---|
| HOG + SVM | 1.000 | 4.6% | 0.934 |
| A: small CNN from scratch | 0.937 ± 0.022 | 1.5% | 0.953 ± 0.007 |
| B: ResNet-18 frozen | 0.921 ± 0.045 | 19% | 0.437 ± 0.023 |
| B: ResNet-50 frozen | 0.873 ± 0.022 | 14.5% | 0.527 ± 0.004 |
| C: ResNet-18 partial fine-tune | 1.000 | 1.9% | 0.989 ± 0.005 |
| ResNet-18 full fine-tune (bonus) | 1.000 | 0.5% | 0.998 ± 0.002 |

**What we learned.**
- *Hypothesis supported:* C beats A and B. C ≫ B is clear; C > A is a consistent trend but the 95%
  intervals overlap (only 21 validation defects), and we say so.
- *Frozen ImageNet features fail here:* a linear head on globally pooled ImageNet features cannot see small
  local defects on a board that otherwise looks identical. The backbone must be adapted.
- *Even the scratch CNN and the SVM are strong,* because pcb1 is one design in a fixed pose — much easier
  than a real production line.

**baseline_v1.** The selection rule (lowest cost → highest PR-AUC → fastest) picked **ResNet-18 full
fine-tuning**. Saved read-only to `models/registry/baseline_v1/` (checkpoint + preprocessing config +
threshold + metrics + SHA-256). It is never modified; later phases compare against it.

**Problems found and fixed.**
1. *Threshold with zero margin.* The cost rule set the threshold **exactly equal** to the lowest defect
   score. A tiny rounding difference then flipped that defect to "missed" in the gallery. Fix: thresholds
   are placed **midway between** two scores, never on one.
2. *Honesty in our own write-up.* (a) The hypothesis file now lists the two results we had already seen
   (a smoke test and one SVM run) instead of claiming it was written blind. (b) The "CNNs only" condition
   for picking the baseline was added after seeing results; the report says so (it does not change the
   choice — the SVM's cost is higher anyway).
3. *OpenCV 5 removed HOG* from the standard build. We wrote HOG in numpy (~20 lines, with a test) instead
   of adding a dependency.
4. *Grad-CAM noise on good boards* (each heatmap was stretched to its own maximum). Fix: the overlay is
   scaled by the defect score.

**What this means for later phases — the ceiling effect.** The baseline is near-perfect on clean
validation data with 100% of the training defects. So GAN augmentation (Phase 2) and the defense
(Phase 4) **cannot show clean-data gains at the 100% level**. Differences can only appear at the 25% / 50%
scarcity levels, under corruptions, under attack, and on the other PCB subsets. This is why the scarcity
protocol was added. Also: validation picked both the epoch and the threshold, so validation numbers are
optimistic; the one-time test run (Step 9) is the real check.

---
## Step 3 — Phase 2: GAN augmentation

**What.** Trained a GAN to make synthetic defects, blended them onto normal boards, audited them, and
compared three detectors at three data levels with 3 seeds each (27 runs):
G0 = real images only, G1 = real + ordinary augmentation, G2 = G1 + GAN defects.
Reports: `reports/phase2.md` (results), `reports/gan_quality_audit.md` (GAN audit),
`reports/gan_visual_review.md` (visual check). Re-run:
`python -m src.gan.build --subset pcb1 --levels 25 50 100 && bash scripts/run_phase2.sh && python -m src.phase2_report`.

**Hypothesis written first** (`reports/phase2_preregistration.md`): with only 25% of the defects, GAN data
beats ordinary augmentation; at 100% it makes no difference.

**Design decisions and why.**
- *Patches, not whole boards.* 58 defect images are far too few to generate whole 384×384 boards. At 384 px
  the median defect is 14 px and 93% fit in 64×64, so the GAN makes **64×64 patches with 4 channels
  (colour + defect mask)** — the mask tells us where the defect is, so the composite gets a valid label/mask.
- *DCGAN + DiffAugment + spectral norm.* DCGAN is what the brief suggests; DiffAugment (random flips,
  rotations, shifts, colour on both real and fake) is the standard fix for GANs trained on very few images.
- *One GAN per data level,* trained only on that level's training defects — otherwise the 25% detector
  would get information from defects it is not allowed to see.
- *Matched compute:* all arms take the same number of training steps, so G2 does not win just by training
  longer. A regression check confirmed the trainer change reproduces Phase 1 bit-for-bit.

**Problems found and fixed (all before any detector saw synthetic data).**
1. *Defects pasted on the cloth.* Version 1 pasted defects at the coordinates where they occurred on the
   source board, but boards are photographed at 0° and 180°, so most landed next to the board. That would
   teach "white blob on cloth = defect". **Fix:** align each normal board to the source board (phase
   correlation, trying both rotations) and transplant the defect to the matching spot.
2. *Checkerboard artifacts and repeated samples.* Fixed with an upsample + convolution generator and a
   duplicate filter (removed 7–34% of samples as near-copies — partial mode collapse, handled openly).
3. *Hidden OpenCV behaviour:* `cv2.phaseCorrelate` (OpenCV 5) **overwrites its input arrays**. It would have
   silently corrupted the stored source images a bit more on every call. Caught by a unit test; fixed by
   passing copies; the test stays in `tests/test_gan_align.py`.

**Audit results.** No memorization at any level (generated patches are further from real patches than real
patches are from each other). Diversity 78–89% of real. The visual check found real defect families
reproduced (bent pins, scratches, transducer and solder defects) but also: streak textures, small/faint
composites, and a **patch–location mismatch** (a large transducer defect can land on a small solder spot,
because patch and location are picked independently). The visual review was done by the AI assistant —
**a team member needs to confirm it**.

**Results (validation PR-AUC, mean ± std over 3 seeds).**

| Data level | G0 real only | G1 + ordinary aug | G2 + GAN |
|---|---|---|---|
| 25% (14 defects) | 0.952 ± 0.007 | 0.913 ± 0.040 | 0.924 ± 0.003 |
| 50% (29 defects) | 0.969 ± 0.006 | 0.969 ± 0.008 | 0.972 ± 0.010 |
| 100% (58 defects) | 0.998 ± 0.002 | 0.987 ± 0.003 | 0.990 ± 0.007 |

**What we learned.**
- *Hypothesis falsified.* At 25%, GAN vs ordinary augmentation is +0.011 ± 0.041 — noise, with the sign
  flipping between seeds. GAN vs no augmentation is worse in all three seeds.
- *Ordinary augmentation does not help either* — probably because the camera, pose and lighting are fixed,
  so invariance buys nothing (and our shift wraps pixels around the border). Proposed, not tested.
- *"Missing component" defects suffer most* (12/12 → 7/12 caught at 25%): the GAN only makes *added*
  defects, never *absent* ones. Tiny counts — a hypothesis for the report, not a proven effect.
- This is exactly the case the brief warns about ("more synthetic data can reduce performance"); the brief
  says to document it rather than force the method into the product. **GAN data is not used in the
  product.** G2 at 100% is kept as the "GAN-augmented CNN" for Phases 3–4, because the research question
  also asks whether GAN data changes *adversarial robustness* — still open.

**Saved.** Generators + discriminators (separately) with audit and loss logs: `models/gan/pcb1_L{25,50,100}/`.

---
## Step 4 — Phase 3: adversarial attacks

**What.** Wrote the threat model, then attacked 6 models — the baseline family P1 (ResNet-18 full
fine-tune, 3 seeds; seed 2 = baseline_v1) and the GAN-augmented family P2 (3 seeds) — with FGSM, PGD-10,
PGD-50 and transfer attacks at ε = 1, 2, 4, 8 /255, on all 217 validation images.
Reports: `reports/threat_model.md`, `reports/phase3.md`. Re-run:
`python -m src.attacks.run && python -m src.phase3_report` (~25 min).

**Threat model in one paragraph.** The attacker edits the pixels of the image file sent to the service
(digital only — no stickers or lighting tricks). Main goal: make a *defective* board pass (false accept).
Secondary goal: make a *good* board fail (false reject, stops the line). Budget: every pixel may change by
at most ε (L∞) on the [0, 1] scale. Two attacker types: white-box (has the model) and transfer (trains their
own model on the same public data and sends the result).

**Design decisions and why.**
- *Attack the whole pipeline, at full resolution.* The real service receives a ~1404×1070 photo and shrinks
  it to 384×384. Perturbing the small image would overstate the attack. We built the OpenCV `INTER_AREA`
  shrink **exactly** as a differentiable operation (matches OpenCV to 2e-7), attack the full-resolution image
  through it, then **round to 8-bit** and score through the *real* OpenCV path. Any mismatch works against
  the attacker.
- *3 trained models per family*, so differences between P1 and P2 can be compared with seed spread.
- *PGD-50 as a check:* if 50 steps were much stronger than 10, our PGD-10 numbers would be too optimistic.
  They were identical.

**Results (recall on attacked defective boards, mean over 3 models).**

| Attack | ε = 1/255 | 2/255 | 4/255 | 8/255 |
|---|---|---|---|---|
| PGD-10, P1 baseline | 0.00 | 0.00 | 0.00 | 0.00 |
| PGD-10, P2 GAN | 0.00 | 0.00 | 0.00 | 0.00 |
| FGSM, P2 GAN | 0.13 | 0.03 | 0.08 | 0.65 (erratic) |
| Transfer from attacker's own ResNet-18, P1 | 0.07 | 0.00 | 0.00 | 0.00 |
| Transfer from a scratch CNN, P1 | 1.00 | 0.98 | 0.98 | 1.00 |

Clean recall is 1.00 (P1) / 0.98 (P2). Under PGD the false-reject rate on good boards also goes to 1.00.

**What we learned.**
- *Completely broken by one grey level.* ε = 1/255 is the smallest possible change to an 8-bit image, and it
  flips every defective board to PASS and every good board to FAIL. The attacked images look identical.
- *Why:* the model reads ~4.2 million pixel values; a tiny change aligned with the gradient adds up across
  all of them. Our measurement: for every image, less than half a grey level would suffice in a linear
  approximation (Goodfellow et al.'s "linearity" explanation).
- *Black-box is nearly as bad as white-box:* an attacker who trains their own ResNet-18 on public VisA data
  breaks our models without our weights. Keeping weights secret is not a defense.
- *GAN augmentation does not give real robustness.* P2 resists FGSM and transfer somewhat, but PGD breaks it at
  1/255. FGSM getting *weaker* as ε grows is a warning sign of a curvy loss surface, not of robustness — this
  is why the brief says never to trust one weak attack.

**Problem found.** None in the attack code (all checks passed: budget asserted on every image, clean scores
match Phase 1 within 0.002). One honest note: the Grad-CAM column in the gallery came out too faint to read,
so it is not used as evidence.

**What this means for Phase 4.** The defense must be judged against PGD and same-architecture transfer (and
an adaptive attack), not against FGSM. Expect a clean-accuracy cost — adversarial training usually pays one.

---

---
## Step 5 — Phase 4: defense and robust retraining

**What we built.** Three pre-registered model families, 3 seeds each:
- **P4:** PGD adversarial training at 384 px.
- **P4+GAN:** the same, plus the Phase 2 synthetic defects.
- **C-aug:** realistic corruptions (brightness, blur, JPEG, noise) during training, with no adversarial training.

Two extra families were added after P4 failed (see Problems). Each differs from a pre-registered family in exactly one factor:
- **P4_aug:** ordinary augmentation instead of GAN data.
- **P4W_GAN:** P4+GAN started from the trained baseline instead of from ImageNet.

All 15 models were attacked exactly as in Phase 3. The chosen model was also attacked with two stronger checks:
- an **adaptive attack** aimed at the final PASS decision;
- a **gradient-free Square Attack**, which detects "fake" robustness caused by hidden gradients.

We also measured five image corruptions, calibrated the scores, and fitted the REFER band.

**Why.** The brief asks for a defense that is tested against attacks it was *not* trained on, and an honest account
of its clean-performance cost.

**Results (validation).**
| Model | Clean recall | Clean PR-AUC | PGD recall ε=2/255 | False rejects under blur |
|---|---|---|---|---|
| P1 baseline | 1.00 | 0.998 | 0.00 | 1.00 |
| P4 (pre-registered) | 0.86 | 0.69 | 0.00 | 1.00 |
| **P4+GAN** | 0.92 | 0.78 | **0.84** | 0.96 |
| P4_aug (control) | 0.63 | 0.58 | 0.02 | 1.00 |
| C-aug | 1.00 | 0.997 | 0.00 | **0.08** |

- **The deployed model is robust_v1 = P4+GAN seed 2.**
  - The adaptive attack gets only 1 of 21 defective boards to PASS, even at ε = 8/255.
  - The Square Attack also gets 1 of 21. The same attack breaks the undefended model on 11–12 of 21, so the robustness is real and not gradient masking.
- **GAN data was the factor that made robust training work.** Ordinary augmentation (P4_aug) did not. This answers the
  robustness half of the research question.
- **The robustness is one-sided.** Attacks can rarely hide a defect, but they can still make the model reject good boards
  (about 70% at ε = 4/255).
- **Robustness has a review cost.** After calibration, 23% of validation boards fall in the REFER band and go to a human.
- **No model is robust to both attacks and corruptions.** C-aug fixes blur and brightness but has no attack robustness.

**Problems and how we handled them.**
1. **The pre-registered P4 never learned robustness.** Loss stayed at chance. We kept the result, ran a disclosed
   diagnostic, and added the two control families (Amendment 2).
2. **The pre-registered selection rule picked the undefended baseline.** No defended family reaches the 0.95
   clean-recall floor on average. We report the rule's choice. We deployed P4+GAN instead as a **disclosed post-hoc
   deviation (Amendment 3)**, written down *before* running the adaptive attack, because shipping an undefended model
   as "robust_v1" would mislead.
3. **The attack script ran out of GPU memory** on the second model: 217 images were scored in one batch. Scoring is
   now done 16 images at a time; we re-ran the attacks.
4. **Seeds vary a lot.** For example, P4+GAN clean recall is 1.00 / 0.81 / 0.95. Every claim in `reports/phase4.md`
   carries that spread.

**Read more.** `reports/phase4.md`, `reports/model_card.md`, and the U-Net bonus in `reports/unet.md`.
- U-Net Dice on validation is 0.45 ± 0.10. It finds solder blobs, misses bent pins and varies across seeds, so it is not used in the product.

---
## Step 6 — Product (MVP)

**What we built.**
- **API:** a FastAPI service with `/predict`, `/feedback`, `/history`, `/report/{id}`, `/monitoring` and `/health`.
- **Dashboard:** a Streamlit dashboard with Inspect, History, Monitoring and About pages.
- **Audit log:** SQLite. It stores a SHA-256 of each image, never the file name.
- **Packaging:** a CPU Docker image, with docker-compose starting both the API and the dashboard.

The model, preprocessing, threshold, temperature and REFER band are all read from `models/registry/<version>/`.

**Why.** The brief's product requirements:
- PASS/FAIL/REFER with evidence;
- an audit trail;
- override by authorized reviewers only;
- monitoring;
- one-line rollback.

**Checked end to end in Docker (2026-12-25), with robust_v1.**
- `/predict` gives FAIL on a defective board and PASS on a good one. A heatmap is returned with its "approximate" note and an uncertainty note.
- Bad inputs are rejected: wrong product (422), wrong file type (415), too small (422), not an image (422).
- `/feedback` without a reviewer token is refused; with the demo token it is recorded under the reviewer's name.
- The HTML report downloads. History and monitoring show the inspections, including the PSI drift check against validation.
- The dashboard answers on port 8501.
- **Rollback:** `VG_MODEL_VERSION=baseline_v1 docker compose up -d api` serves baseline_v1, and the audit log keeps
  both versions' records. Rolling forward restores robust_v1.
- **Latency** (100 real uploads of full-resolution JPEGs):
  - Docker CPU: median 127 ms, p95 209 ms, ~7 images/s.
  - Local GPU: median 54 ms, p95 61 ms, ~18 images/s.

**Problems.**
1. **The first Docker test took 3.7 s per image.** PyTorch was using all 24 logical CPU threads, which fight each other.
   Setting `OMP_NUM_THREADS=8` cut this about 25×. The setting is in the Dockerfile; adjust it for other machines.
2. **The rollback environment variable was ignored** because docker-compose did not pass it through. Fixed:
   `VG_MODEL_VERSION=${VG_MODEL_VERSION:-robust_v1}`.
3. **The Docker build copied every Phase 4 result folder.** It now copies only the validation scores the monitoring
   page needs.

---
## Step 8 (bonus) — the key experiments on pcb2, pcb3, pcb4

**What we did.** We ran the same code and settings on three more VisA boards:
- Phase 1 baseline (3 seeds);
- Phase 2 at 25% of defects (G0 / G1 / G2, 3 seeds, one GAN per board);
- the pre-registered adversarial training (1 seed);
- PGD attacks.

The hypothesis was written before any pcb2–4 result was seen.

**Results.** The pcb1 story replicates:
- the baseline reaches PR-AUC 0.99+ on every board;
- GAN data ≈ ordinary augmentation;
- one grey level of perturbation breaks every baseline;
- the pre-registered adversarial-training recipe fails on every board.

The recipe that worked on pcb1 (P4+GAN) was not tried on the other boards, because of compute. This is stated as an open question.

**Read more.** `reports/extra_subsets.md`.

## Step 7 (bonus) — RL budgeted tile inspection

**What we built.** We split each board into 16 tiles (4×4) and built a patch detector that scores one tile at a time. It starts from the robust_v1 weights and uses 2-fold cross-fitting, so RL training never sees over-confident scores.

The environment shows the agent:
- a cheap saliency prior for every tile;
- which tiles it has already inspected, and their scores;
- the remaining budget.

It never shows the label. The agent is a DQN with action masking, a replay buffer, a target network and Double-DQN targets. It trained for 3 seeds × 40 000 episodes, plus 4 runs that each change one reward weight. We compared it with four baselines: random tile order, fixed (raster) order, saliency-first order and the full-image CNN.

**What we found.** H5 is falsified. The agent mostly learned to "PASS without looking":
- Recall is 0.25 ± 0.32 (seeds: 0.00 / 0.62 / 0.14). The full-image CNN reaches 0.95.
- The saliency-first heuristic matches the DQN's miss count with only 3 tiles.
- One tile call takes 1.59 ms and a full-image call 2.80 ms. So any tile policy needing more than about 2 tiles is also slower.

**Why.** With about 10% defective boards, always-PASS earns roughly −0.6 per image under the brief's reward. Inspecting tiles costs reward, and even all 16 tiles catch only 62% at the strict fallback threshold. DQN with ε-greedy exploration did not escape that local optimum.

**Decision gate.** RL is not kept, and we report it as a negative result. The product uses only the full-image model.

**What went wrong.** The first run of the 3 sensitivity runs in parallel oversubscribed the CPU: 3 h 40 min without finishing. The laptop was restarted and the runs were redone with 8 threads each, which took about 30 min.

**Read more.** `reports/phase5_rl.md` (conclusion: `reports/phase5_conclusion.md`).

## Step 9 — Final test evaluation (run once, 2026-12-26)

**What we did.** We ran every frozen model once on the untouched pcb1 test split: 220 images, 21 defective. It took 35 minutes, and the lock file `results/test/RUN_ONCE.lock` records the start and finish. Nothing was tuned afterwards. The run covered:
- the Phase 1, 2 and 4 families (3 seeds each);
- robust_v1's PASS / REFER / FAIL decisions and its ECE;
- PGD at 4 values of ε;
- 5 image corruptions;
- product shift (pcb1 models on pcb2–pcb4);
- the U-Net and RL bonus stages.

**What we found.** Every validation conclusion held:
- GAN data did not improve clean accuracy.
- P4+GAN is robust (PGD recall 0.90 at ε = 2/255), while P4 (0.14) and P4_aug (0.16) are not.
- robust_v1 passed none of the 21 defective boards and referred 21% of all boards to a human.
- Blur still makes both models reject every good board.
- pcb1 models do not transfer to the other boards.

**Read more.** `reports/final_test.md`, `reports/final_test_conclusion.md`, and `FINAL_REPORT.md` §9.

## Hugging Face weights (2026-12-26)

**What we built.** `src/hf_models.py` uploads or downloads the weights to and from a Hugging Face model repo, using the same paths as this project. `download` fetches only the deployed models (about 90 MB); `download --what all` fetches every checkpoint (about 4.6 GB).

When a deployed model is missing, the service fetches it on its own. It refuses the file unless the SHA-256 matches the model card committed in git, so a tampered upload cannot be loaded. `tests/test_hf_models.py` covers that check.

## Step 10 — Report and delivery

`reports/FINAL_REPORT.md` contains:
- every phase's hypothesis, protocol, results and conclusion;
- the answer to the research question;
- the product and its latency protocol;
- both bonus stages;
- the commercial section;
- the risk register covering all 7 rows of the brief;
- reproducibility notes and the slide outline.

`README.md` and `reports/demo_script.md` cover install, training, the demo and rollback.

**Still for humans:**
- Step 9 (the one-time test run);
- recording the backup demo video;
- choosing robust_v1 or baseline_v1 for deployment;
- reviewing the commercial section.

## Fix (2026-12-26) — dashboard crashed when inspecting a board in Docker

**What the team saw.** In the Docker dashboard, inspecting a board printed `RuntimeError: Expected ASGI message 'http.response.start', but got 'http.response.body'` in the terminal.

**Why our checks missed it.** Step 6 tested the dashboard only by checking that the page loaded (HTTP 200). The API was tested end to end with `curl`, but nobody uploaded a board through the dashboard in a browser. That was a gap in our testing.

**Causes (two).**
1. `requirements.txt` did not pin `starlette`, so the Docker build installed the newest version (1.11.2). Streamlit 1.58's web server builds on Starlette's gzip middleware and breaks with that version. The conda env we tested in had 1.3.1, so it never showed the error. Fix: pin `starlette==1.3.1`.
2. Streamlit's "magic" feature could not parse a multi-line `(st.success(...) if ... else st.error(...))` expression in the reviewer-feedback code, and logged a `SyntaxError`. Fix: we rewrote it as a plain `if/else`. We also replaced the deprecated `use_container_width`.

**How it is verified now.** `scripts/e2e_dashboard.py` drives a real Chrome through the whole demo:
- a FAIL board (0.140), a PASS board (0.051) and a REFER board (0.055);
- a wrong token is refused with 403;
- feedback is recorded;
- the report downloads;
- the History, Monitoring and About pages open.

It also fails if the dashboard container logs any server error. After the image was rebuilt, it passed 3 runs in a row. Before the fix, the same test logged the error 7 times. `pytest`: 16 passed.

## GAN review, second pass (2026-12-26)

The original GAN grids were too small to judge, so `src/gan/review_sheets.py` re-renders the same 48 samples per level at full patch resolution. The sheets are in `results/phase2/gan_L*/review_*.png`.

The second review (AI, after all results were known) found:
- artifact-dominated samples that the automated checks kept: 6/48 at 25%, 4/48 at 50% and 6/48 at 100%;
- a systematic rotation artifact: generated pins lie horizontally, because the discriminator's augmentation included rotations;
- masks on undamaged pins at 100%;
- some composites land on the cloth beside the board.

50% is the best level. This is consistent with H2 being falsified. The human sign-off is still open, and the form in `gan_visual_review.md` now points to the sharper sheets.

## GAN sensitivity analysis (2026-12-26)

**Why.** Two independent AI reviews rejected more than 5 of 48 kept samples at 100%, which triggers the rebuild rule written before the reviews. Both reviews also found rotated pins, masks with no visible defect, and implausible placements.

**What we did.** We found the cause of the rotations: the GAN's augmentation applied 90° rotations every time, and rotations used that way leak into the generator. So we:
1. retrained the three GANs without rotations;
2. added a visibility filter;
3. pasted each defect where its nearest real defect sits.

We wrote the protocol (`reports/sens_gan_preregistration.md`) before training. Then we retrained 9 G2 runs and 3 P4+GAN runs and attacked them on validation only.

**Result** (`reports/sens_gan.md`):
- **Clean accuracy:** still no benefit from GAN data.
- **Robustness:** kept by the pre-set criterion, but fragile. With either GAN data set, genuinely robust *and* still discriminating models appear in only 1–2 of 3 seeds; with no GAN data, in none.
- **About the deployed model:** robust_v1 rejects 97% of good boards under PGD at ε = 2/255. It fails safe, but an attacker can stop the line. The model card and final report now state this per-model number.

**Also found while testing the Hugging Face path.** The `.gitignore` rule `data/` also excluded `src/data/`, so a fresh clone from GitHub could not run. It is fixed (`/data/`), and a fresh clone now downloads the model from Hugging Face and predicts correctly.

## Model picker and comparison page (2026-12-31)

**Why.** The team asked to try the other trained models in the product and to compare them side by side.

**What we did.**
- Registered the five other Phase 1 types (`src/model_zoo.py`). Each uses the baseline_v1 seed rule: the median validation PR-AUC of 3 seeds, decided on validation only. The cards point at the existing checkpoints, which are on Hugging Face, so no weights were added to git.
- The API now accepts `model_version` on `/predict`. `GET /models` lists the models with their comparison numbers (`models/registry/compare.json`). The audit log records which model gave each verdict.
- The web UI has a model picker on Inspect and a new **Models** page. The page shows test accuracy, PGD robustness where it was measured, size, FLOPs per image, CPU and GPU latency, training time, memory and compute.
- Test numbers are read from the one-time Step 9 results. The test set was not run again.

**Bug found and fixed.** Grad-CAM crashed on the frozen-backbone models, because their features carry no gradient. It now takes the gradient with respect to the features directly. The maps are mathematically identical for the other models.

**Checks.**
- 20 pytest tests pass. One of them checks that the API equals the research path for every model.
- The browser E2E test passes. It inspects with all 7 models, checks the Models page, and runs the previous flows.
