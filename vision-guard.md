# VisionGuard AI — Build To-Do (for an AI coding agent)

## Context
Build the VisionGuard AI MSc capstone: a robust PCB defect-inspection system.
Read the attached brief (VisionGuard_AI_MSc_Capstone_Project.pdf, course material, not included in this repository) — it is the source of truth.
Goal: best grade. Do every REQUIRED item, then BONUS items in the order listed.
Work step by step. After each step, run it, check the "Done when" condition, and commit.

## Global rules (apply to every step)
- Stack: Python, PyTorch/torchvision, OpenCV, scikit-learn, FastAPI, Streamlit, Docker.
- Dataset: VisA only for the product (CC BY 4.0). Do NOT use DeepPCB or MVTec AD in the product.
- One fixed train/val/test split, saved to splits/. Never touch the test set until Step 9.
- GAN fitting, augmentation, model training and adversarial training use TRAIN images only.
- Tune and choose thresholds on VALIDATION only.
- Every experiment: fixed seed, saved config (YAML), saved metrics (JSON) in results/<experiment>/.
- Run every comparison with 3 seeds; report mean ± std.
- Main metrics: defect recall, false-accept rate (defective predicted normal), precision, F1,
  balanced accuracy, AUROC, PR-AUC, confusion matrix. Never report accuracy alone.
- Also log: training time, parameter count, inference time per image, memory.
- If a method does not help, report it honestly. Never fake or cherry-pick results.
- Pixel scale is [0,1] everywhere; state normalization explicitly.
- Before each phase, write a falsifiable hypothesis + the ablation + the fixed protocol at the top of
  its report (reports/phaseN.md), BEFORE running it. Results go below. (Brief §11.)
- Small validation/test sets (~20 defects per subset): report bootstrap 95% CIs next to mean ± std.
- Never substitute adversarial or synthetic images for untouched real test data.
- Defect class is rare (~10%): use class-weighted loss or balanced sampling, same rule for all models.

## Environment (this machine)
- GPU: RTX 5060 Laptop, 8 GB VRAM, Blackwell (sm_120) → PyTorch >= 2.7 with cu128 wheels.
- RAM 15 GB → DataLoader num_workers <= 4, cache resized images to disk, not RAM.
- Default input 256x256, mixed precision (AMP) for training; batch size fits 8 GB.
- Folder is not a git repo → `git init` in Step 0.

## Repo structure

data/ splits/ configs/ src/{data,models,gan,attacks,defense,rl,service}/
app/ results/ reports/ models/registry/ notebooks/ tests/ Dockerfile README.md


---

## Step 0 — Setup  [REQUIRED]
- [x] Create repo structure above, requirements.txt with pinned versions, seed utility, config loader.
- [x] Define one model interface: predict(image) -> {score, label, heatmap} used by every model.
- Done when: pip install -r requirements.txt works and a dummy model runs through the interface.

## Step 1 — Data  [REQUIRED]
- [x] Download VisA; start with one PCB subset (pcb1).
- [x] Inventory images, labels, masks; remove corrupt files.
- [x] Report counts by category, defect type and split → reports/data_inventory.md.
- [x] Stratified train/val/test split, no near-duplicate leakage (perceptual-hash check across
      splits); save image IDs to splits/*.txt.
- [x] Data-scarcity protocol (needed for the research question): nested subsets of TRAIN defect
      images at 25% / 50% / 100%, saved to splits/train_defect_{25,50,100}.txt. Normals unchanged.
- [x] Provenance log: source URL, license, resolution, preprocessing, seeds → reports/provenance.md.
- [x] License audit of dataset, pretrained weights and libraries → reports/licenses.md.
- Done when: split files exist, counts are reported, no ID appears in two splits.
- Finding: global image similarity cannot detect re-shot boards (same design, fixed pose). Rule used:
  adjacent capture order + top-1% thumbnail similarity → same split. Documented in data_inventory.md.
- Finding: ImageNet-pretrained weights are an open licence question for commercial use → keep the
  from-scratch CNN in the comparison as the licence-clean option; mention in model card + risk register.

## Step 2 — Phase 1: Baselines + transfer learning  [REQUIRED]
- [x] Preprocessing: fixed resolution + color normalization, saved as configs/preprocess.yaml.
- [x] Classical ML baseline: hand-crafted features (e.g. HOG/color histograms) + SVM or random forest.
- [x] Model A: small CNN trained from scratch.
- [x] Model B: pretrained ResNet-18 (and ResNet-50 if time) as frozen feature extractor + new head.
- [x] Model C: pretrained ResNet with partial fine-tuning (last block + head).
- [x] Same split, resolution and augmentation for all models.
- [x] Choose decision threshold on validation using an error-cost rule (false accept costs more than
      false reject). Write the reasoning.
- [x] Gallery of correct predictions and errors.
- [x] Comparison table (3 seeds) → reports/phase1.md.
- [x] Freeze the chosen baseline: checkpoint + preprocess config + threshold + metrics in
      models/registry/baseline_v1/. Never modify it afterwards.
- [x] BONUS: full fine-tuning experiment.
- [x] BONUS: U-Net segmentation head trained on VisA masks; report Dice, IoU, pixel AUROC,
      pixel precision/recall. Keep image-level and pixel-level metrics in separate tables.
- Done when: reports/phase1.md has the full table and baseline_v1 is saved.
- Result: baseline_v1 = ResNet-18 full FT (val recall 1.00, false-reject 0.5%). Ceiling effect at 100% data →
  Phases 2/4 must show differences via scarcity (25/50%), corruptions, attacks and other subsets.
- Finding: threshold must sit BETWEEN scores (midpoint rule), never on a validation score (zero margin).

## Step 3 — Phase 2: GAN augmentation  [REQUIRED]
- [x] Build GAN training set from TRAIN defect images only (use patches if full images are too hard).
- [x] Train DCGAN (or conditional GAN). Save generator and discriminator separately.
- [x] Save loss curves; check for mode collapse and memorization.
- [x] Generate synthetic defects; composite patches onto normal boards if needed.
- [x] Quality audit: sample grid for visual check (write down human accept/reject per sample),
      diversity measure, nearest-neighbor similarity to training images (memorization threshold),
      check composited masks/labels are valid; discard artifacts → reports/gan_quality_audit.md.
- [x] Train three detectors with the same architecture and compute budget:
      G0 real only / G1 real + ordinary augmentation / G2 real + verified GAN images.
- [x] Run G0/G1/G2 at each data-scarcity level (25/50/100% train defects) → shows WHEN the GAN helps.
- [x] Evaluate all on the same real validation data; class-by-class table with 3 seeds.
- [x] Pick best detector on validation (not on synthetic accuracy).
- [x] Save generator checkpoint + provenance log + ablation table → reports/phase2.md.
- Done when: G0/G1/G2 table exists and the conclusion (helped / didn't help) is written.
- Result: GAN did NOT help (H2 falsified); ordinary aug didn't help either. GAN not used in product.
  G2_L100 kept as "GAN-augmented CNN (P2)" for Phases 3-4 (robustness half of the research question).
- Visual review in reports/gan_visual_review.md was done by the AI assistant → a team member must confirm.

## Step 4 — Phase 3: Adversarial attacks  [REQUIRED]
- [x] Write threat model → reports/threat_model.md: white-box vs transfer, goal (make defective look
      normal; secondary: reject good boards), L∞ norm, epsilon in [0,1] pixels, digital only.
- [x] Targets: baseline_v1 AND the GAN-augmented detector G2_L100 (results/phase2/G2_L100; the best
      Phase 2 detector by validation was G0 = no GAN, so it cannot answer "does GAN help robustness").
- [x] Implement FGSM and PGD attacking the FULL pipeline (preprocessing included).
- [x] Run both goals: defect→normal (primary, false accept) and normal→defect (secondary, false reject).
- [x] Run at epsilons 1/255, 2/255, 4/255, 8/255 on held-out images.
- [x] Transfer attack: craft on a surrogate model, test on the target.
- [x] Measure clean vs attacked recall and false-accept rate; plot robustness vs epsilon.
- [x] Gallery: original / adversarial / amplified difference.
- [x] Vulnerability report with failure explanations → reports/phase3.md.
- Done when: attack code is reproducible and the robustness curve + gallery exist.
- Result: PGD breaks both P1 and P2 at eps=1/255 (recall 0, false-reject 1). Same-arch transfer also
  breaks P1 → black-box threat is real. GAN gives no real robustness (only vs FGSM/transfer).
- Phase 4 must be judged against PGD + same-arch transfer + adaptive attack, not FGSM.

## Step 5 — Phase 4: Defense  [REQUIRED]
- [x] Adversarial training (PGD, or FGSM if PGD too slow); write exact settings.
- [x] Corruption robustness: train/test with brightness, blur, JPEG, sensor noise.
- [x] Calibrate scores (temperature scaling) and define a REFER band for uncertain scores.
- [x] Hardening review: same preprocessing in training, attacks and service; pixel scale checked.
- [x] Test defended model against attacks it was NOT trained on + transfer attack.
- [x] Four-way table on clean, corrupted AND attacked data: baseline (P1), GAN (P2), defended (P4),
      defended + GAN.
- [x] Reliability diagram + ECE before/after temperature scaling.
- [x] Report clean-performance cost and every regression.
- [x] Write the selection rule (recall + low false accept first, then speed, then robustness)
      and pick the final model → models/registry/robust_v1/.
- [x] GRADE BOOST: adaptive attack against the defended model.
- [x] Model card → reports/model_card.md: supported products, failure modes, clean and attacked
      metrics, training data provenance, attack budgets, threshold, checkpoint version.
- Done when: four-way table, final model and model card exist.

## Step 6 — Product (MVP)  [REQUIRED]
- [x] FastAPI POST /predict: image in → JSON {image_id, score, verdict, model_version, threshold,
      latency_ms, heatmap}. Document request/response.
- [x] Input validation: file type, size, image dimensions, product profile (e.g. product=pcb1;
      reject unsupported products instead of guessing).
- [x] Load model + preprocessing + threshold from models/registry/ by version; threshold is
      product-specific. Rollback = switch the active version in one config line (demo it).
- [x] Verdict: PASS / FAIL / REFER using threshold and REFER band.
- [x] Heatmap overlay (Grad-CAM, or U-Net mask if built), clearly labelled "approximate",
      plus an uncertainty note.
- [x] Audit log (SQLite): image ID, model version, threshold, timestamp, processing time, verdict,
      reviewer feedback. No raw personal data in logs (store a SHA-256 of the image, not the file
      name). Only authorized reviewers can override (simple reviewer token is enough).
- [x] Streamlit dashboard: upload → score, verdict, overlay; reviewer override button;
      history table from the log.
- [x] Downloadable result report (PDF or HTML) per inspection.
- [x] Monitoring page: false accept/reject counts where feedback exists, latency, score drift.
- [x] Dockerfile + docker-compose running API and dashboard.
- [x] Test: API output equals notebook output for the same images; measure end-to-end latency
      and throughput.
- Done when: docker compose up gives a working demo end to end. ✅ Verified 2026-12-25 (robust_v1; rollback demoed; Docker CPU p50 127 ms / p95 209 ms; local GPU p50 54 ms).

## Step 7 — Phase 5: Reinforcement learning  [BONUS]
- [x] Patch-level scoring: train or adapt the robust CNN to score tiles; build an evidence
      aggregator. Never feed blacked-out full images to the full-image CNN.
- [x] Environment: one image per episode; agent sees thumbnail + revealed-tile mask + patch scores
      + current defect probability + remaining budget; label hidden from the policy.
- [x] Actions: inspect unvisited tile / PASS / FAIL / REFER; mandatory fallback when budget runs out.
- [x] Reward: −1 per tile, +10 correct, −100 false accept, −20 false reject, −5 refer.
      Run a sensitivity analysis on these weights.
- [x] Baselines: full-image robust CNN, random tiles, fixed order, saliency-first heuristic.
- [x] DQN with action masking, replay buffer, target network.
- [x] Split episodes by image; no full-image outputs leak into the agent state; time real compute.
- [x] Compare at equal recall / compute cost on held-out images → reports/phase5_rl.md.
- [x] Decision gate: keep RL only if it lowers cost without more missed defects; otherwise report
      the negative result.
- Result: H5 falsified — DQN collapses to "PASS without inspecting" (recall 0.25 ± 0.32 vs full-image 0.95). Decision gate: RL not kept (negative result reported).

## Step 8 — Extra data  [BONUS]
- [x] Repeat key experiments on all four VisA PCB subsets.

## Step 9 — Final evaluation  [REQUIRED]
- [x] Run every final model ONCE on the untouched test set. (2026-12-26; reports/final_test.md)
- [x] Audit shifts across PCB subsets / defect types where data allows.

## Step 10 — Report and delivery  [REQUIRED]
- [x] Final report: per phase → hypothesis, ablation, fixed protocol, results, conclusion.
- [x] Answer the research question: how GAN augmentation affects clean performance AND
      adversarial robustness under data scarcity (use the 25/50/100% scarcity runs).
- [x] Clearly separate proposals from measured results; state hardware and latency protocol.
- [x] Commercial section: customer value, business model, reality check.
- [x] Risk register + limitations (copy and address every row of the brief's risk table).
- [x] Reproducibility: code, split manifests, configs, hardware, latency measurement protocol.
- [x] README: install, train, evaluate, run demo.
- [x] Slide outline + demo script. [ ] Record a backup demo video (human task).
