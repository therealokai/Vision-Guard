# VisionGuard AI — Final report

*Robust PCB defect inspection: CNN + transfer learning → GAN augmentation → adversarial attacks → adversarial defense,
product MVP, and two bonus stages (U-Net segmentation, RL tile inspection).*

> **Status of the evidence.** Numbers in §1–§8 are **validation** results (pcb1 unless stated), mean ± std over
> 3 training seeds. Validation chose epochs, thresholds and REFER bands, so they are optimistic. The untouched **test set
> was used once** (Step 9, 2026-12-26), after everything was frozen; §9 gives those results and where they differ.
>
> **Measured vs proposed.** Tables and "Results" paragraphs are measured. Anything labelled *proposal*, *explanation
> (not tested)* or *future work* is not.

Detailed evidence per phase: `reports/phase1.md` … `phase4.md`, `unet.md`, `phase5_rl.md`, `extra_subsets.md`.
What was built and why, step by step: `reports/BUILD_LOG.md`. Work left for people: `reports/HUMAN_TASKS.md`.

---

## 1. Problem, data and protocol

- **Task.** Image-level binary inspection of printed circuit boards: *defective* vs *normal*. The output is a
  PASS / FAIL / REFER decision with a calibrated score, an approximate heatmap and an audit record.
- **Data.** VisA (Amazon, **CC BY 4.0**), subsets pcb1–pcb4; archive SHA-256 in `reports/provenance.md`.
  - pcb1 has 1004 normal and 100 defective images (bent pin, melt, missing component, scratch, combinations).
  - DeepPCB and MVTec AD were **not used** (non-commercial / research-only terms).
- **Split.** Our own stratified 60 / 20 / 20 split, seed 0. A near-duplicate rule links consecutive captures whose
  thumbnails are in the closest 1%, and linked images always stay in the same split. Manifests are in `splits/`.
  - pcb1 validation: 217 images, 21 defective.
  - pcb1 test: 220 images, 21 defective, untouched.
- **Data scarcity.** Nested subsets of the training defects: 25% / 50% / 100% (14 / 29 / 58 images).
- **Preprocessing.** One function for training, attacks and the service: resize to 384×384 with `cv2.INTER_AREA`,
  pixels in [0, 1]. ImageNet normalization is the model's first layer, so attacks act on real pixels.
- **Decision rule.**
  - The threshold minimises **5·FN + 1·FP** on validation (a missed defect costs 5× a false reject; ratio
    confirmed by the team on 2026-12-26).
  - The REFER band minimises 5·FN + 1·FP + 0.25·REFER on calibrated probabilities.
- **Integrity rules.**
  - Each phase's hypothesis was written before its results. Results already known are disclosed in it, and every
    later change is a disclosed amendment.
  - GAN, augmentation and adversarial training used training images only. Tuning used validation only.
  - 3 seeds throughout, plus bootstrap 95% CIs in the phase reports.

## 2. Phase 1 — CNN and transfer learning

- **Hypothesis.** H1: partial fine-tuning beats both scratch training and frozen features. H1b: it beats a classical
  HOG+SVM baseline.
- **Ablation.** HOG+SVM; scratch CNN (A); frozen ResNet-18 and ResNet-50 (B); partial fine-tuning of ResNet-18 (C);
  full fine-tuning (bonus).
- **Protocol.** Identical split and cost rule; PR-AUC, recall, false-reject rate, bootstrap CIs, and model-only latency.

| Model | PR-AUC | Note |
|---|---|---|
| HOG + SVM | 0.934 | classical baseline |
| A scratch CNN | 0.953 ± 0.007 | licence-clean option |
| B ResNet-18 / ResNet-50 frozen | 0.437 / 0.527 | global features miss small local defects |
| C ResNet-18 partial FT | 0.989 ± 0.005 | |
| ResNet-18 full FT → **baseline_v1** | **0.998 ± 0.002** | recall 1.00, false-reject 0.005 |

- **Conclusion.** H1 and H1b are supported as consistent trends, but the bootstrap intervals overlap with 21 validation defects.
  - Adapting the backbone is what matters.
  - pcb1 (one board, fixed pose and lighting) is near the **ceiling**. Later gains could only appear under scarcity,
    corruption, attack, or on other boards. This is why the scarcity protocol exists.

## 3. Phase 2 — GAN augmentation

- **Hypothesis.** H2: at 25% of training defects, audited GAN defects (G2) beat ordinary augmentation (G1) by more
  than one seed std.
- **Ablation.** Real only (G0) vs ordinary augmentation (G1) vs augmentation + GAN (G2), each at 25 / 50 / 100%.
- **GAN.**
  - A DCGAN on 64×64 defect patches (RGB + mask), trained on training defects only.
  - Composites are placed with phase-correlation alignment.
  - Audit: no memorization; diversity at 78–89% of real; the duplicate filter removed 7–34%. AI first-pass visual
    review, human sign-off pending.

| Level | G0 | G1 | G2 |
|---|---|---|---|
| 25% | 0.952 | 0.913 | 0.924 |
| 50% | 0.969 | 0.969 | 0.972 |
| 100% | 0.998 | 0.987 | 0.990 |

- **Conclusion.** **H2 falsified.** At 25%, G2 − G1 = +0.011 ± 0.041 (the sign changes across seeds), and G2 is
  below G0 in every seed.
  - The same holds on pcb2–pcb4 (Step 8): G2 ≈ G1 within one std.
  - Recall on *missing* components drops with synthetic data. The GAN makes additive defects; a missing component is
    an absence (explanation, not tested).
  - **GAN data was not adopted for clean accuracy.**

## 4. Phase 3 — Adversarial attacks

- **Threat model** (`reports/threat_model.md`).
  - Digital L∞ perturbations of the uploaded full-resolution image, ε ∈ {1, 2, 4, 8}/255, rounded to uint8.
  - Scored through the **real** service path.
  - Gradients pass through an exact differentiable INTER_AREA resize.
  - Attacks: white-box FGSM, PGD-10 and PGD-50; transfer from a same-architecture surrogate and from a scratch CNN.
- **Hypotheses.** H3: undefended models are broken. H3b: GAN augmentation changes robustness. H3c: transfer attacks
  are much weaker than white-box attacks.

| Attack (recall on defective boards) | ε=1 | ε=2 | ε=4 | ε=8 |
|---|---|---|---|---|
| PGD-10, P1 baseline | 0.00 | 0.00 | 0.00 | 0.00 |
| PGD-10, P2 GAN-augmented | 0.00 | 0.00 | 0.00 | 0.00 |
| Transfer, same-arch surrogate → P1 | 0.07 | 0.00 | 0.00 | 0.00 |

- **Conclusion.**
  - **H3 supported:** a change of one grey level flips every defective board to PASS and every good board to FAIL.
    PGD-50 gives the same result as PGD-10.
  - **H3b:** GAN augmentation gives no real robustness. FGSM and transfer over-state P2's robustness; PGD breaks it.
  - **H3c falsified:** an attacker with public data and the same architecture breaks P1 without our weights.

## 5. Phase 4 — Defense and robust retraining

- **Hypotheses.** H4: PGD adversarial training (P4) raises PGD-10 recall at ε = 2/255 to ≥ 0.70. H4-cost: it costs
  clean accuracy. H4-transfer: transfer attacks do not break it. H4-GAN: GAN data adds no robustness. H4-corr:
  corruption augmentation helps corruptions, not attacks.
- **Ablation.**
  - P1, P2, P4, P4+GAN and C-aug.
  - Amendment-2 controls: P4_aug (ordinary augmentation instead of GAN data) and P4W_GAN (warm start).
  - All 3 seeds, identical splits, with clean, corrupted (5 corruptions) and attacked conditions.

| Model | Clean recall | Clean PR-AUC | PGD-10 recall ε=2 | Same-arch transfer ε=4 | False-reject under blur |
|---|---|---|---|---|---|
| P1 baseline | 1.00 | 0.998 | 0.00 | 0.00 | 1.00 |
| P2 GAN-aug | 0.98 | 0.990 | 0.00 | 0.24 | 0.64 |
| P4 (pre-registered) | 0.86 | 0.691 | 0.00 | 0.32 | 1.00 |
| **P4+GAN** | 0.92 | 0.778 | **0.84** | **0.90** | 0.96 |
| P4_aug (control) | 0.63 | 0.578 | 0.02 | 0.29 | 1.00 |
| C-aug | 1.00 | 0.997 | 0.00 | 0.00 | **0.08** |

- **Adaptive check on the deployed model (robust_v1 = P4+GAN seed 2, 21 defective boards):**
  - PGD-100 × 5 restarts with a margin loss aimed at PASS gets **1 / 21** to PASS at every ε up to 8/255.
  - A gradient-free Square Attack (1000 queries) also gets **1 / 21**. The same budget makes the undefended baseline
    miss 11–12 / 21, so there is no sign of gradient masking.
- **Conclusion.**
  - **H4 falsified:** the pre-registered P4 never learned robustness.
  - **H4-cost confirmed, and large.**
  - **H4-GAN falsified:** GAN data is the factor that made robust training work; ordinary augmentation did not.
  - **H4-corr:** the recall part is untestable (ceiling). C-aug fixes the false rejects that corruption causes but has
    no adversarial robustness.
  - The robustness is **one-sided**. Attacks rarely hide a defect, but they can still force false rejects (≈ 0.7 at
    ε = 4/255, family mean). For the deployed seed it is worse: robust_v1 rejects **97% of good boards under PGD at
    ε = 2/255**. It fails safe, but an attacker can stop the line (per-seed table in `reports/sens_gan.md`).
  - After calibration (ECE 0.287 → 0.077), the REFER band refers **23%** of validation boards to a human.
- **Selection (Amendment 3, disclosed).** The pre-registered rule selects the undefended P1, because no defended
  family reaches mean clean recall ≥ 0.95. P4+GAN seed 2 was deployed instead as a post-hoc deviation. The decision was
  written down before the adaptive attack. **Team decision (2026-12-26): ship robust_v1.** On test it passed 0 of 21 defective boards, and it is the only
  model that resists attacks; its 21% referral load is accepted because the product always has a human review step.
  baseline_v1 stays one config line away for sites where blur or lighting, not attackers, is the main risk.

## 6. Research question

> *How does GAN-assisted augmentation affect both clean defect-detection performance and adversarial robustness
> under controlled data scarcity?*

**Clean performance: no benefit at any scarcity level.**
- On pcb1 at 25 / 50 / 100% of training defects, GAN-augmented training (G2) never beats ordinary augmentation (G1)
  by more than seed noise, and at 25% it is below no augmentation.
- On pcb2–pcb4 at 25%, G2 ≈ G1 again (differences +0.002 to +0.010, all within one std).
- The GAN passes memorization and duplicate checks, but its defects do not add information the detector lacks.
  - One plausible reason: additive synthetic defects bias the detector against *missing*-component defects
    (explanation, not tested).

**Adversarial robustness: none on its own, but it enabled adversarial training.**
- As plain augmentation, GAN data gives no robustness: PGD drives P2's recall to 0 at ε = 1/255, like P1.
- Combined with PGD adversarial training at 100% data, GAN data was the only factor that made robust training succeed:
  - PGD-10 recall at ε = 2/255: P4+GAN 0.84 ± 0.19, P4 0.00, P4_aug 0.02.
  - The adaptive and gradient-free attacks confirmed the effect on the deployed seed.
- *Explanation (not tested):* with only 58 real defective images, adversarial training must enlarge the defect class
  inside an ε-ball. Extra defect examples, even imperfect synthetic ones, give it more of the defect region to cover;
  ordinary flips and brightness changes do not.

**Under scarcity, for robustness: not measured.** Adversarial training was run at 100% data only (compute).
Whether the GAN effect on robustness grows or shrinks at 25% / 50% is the most direct follow-up experiment.

**Strength of evidence.** The clean-performance result rests on 3 seeds × 3 levels × 4 boards and is solid. The
robustness result rests on 3 seeds on one board, with one weak seed (clean recall 0.81), so it is a promising finding,
not an established one.
- **Test set (Step 9) confirms it:** PGD-10 recall at ε = 2/255 is 0.90 ± 0.14 for P4+GAN vs 0.14 for P4 and 0.16 for
  P4_aug; GAN data is again no better than no augmentation for clean accuracy (§9).
- **Sensitivity analysis with cleaner GAN data** (`reports/sens_gan.md`, validation only, protocol written before training).
  After two visual reviews found rotated and invisible synthetic defects, the GANs were rebuilt: no rotation augmentation,
  a visibility filter, and placement matched to real defects.
  - Clean accuracy: still no benefit (H2 stays falsified).
  - Robustness: kept by the pre-set criterion (PGD-10 recall 0.68 ± 0.47 at ε = 2/255), but the per-seed view shows that
    real, still-discriminating robustness appears in only 1–2 of 3 seeds with either GAN data set, and in none without it.
  - So the honest answer is: GAN data **can enable** robust training on ~58 real defects; it does not do so reliably.

**Optional extension (RL)** — see §8.

## 7. Product (Step 6)

- **API and dashboard.** FastAPI (`/predict`, `/feedback`, `/history`, `/report/{id}`, `/monitoring`, `/health`) and a
  Streamlit dashboard, run with docker-compose.
- **Registry.** Model, preprocessing, threshold, temperature and REFER band are loaded by version from
  `models/registry/` (read-only, SHA-256 recorded).
- **Audit log.** SQLite: image SHA-256 (no file names, no pixels), model version, thresholds, score, verdict, latency,
  and reviewer feedback. Reviewer overrides need a token.
- **Repeatability.** API outputs equal research-code outputs for the same images (`tests/test_service.py`). The full
  test suite has **16 tests**, all passing.
- **Verified end to end in Docker.** Input validation (product, type, size, decode), reviewer authentication, HTML
  report, monitoring with PSI drift against validation scores, and rollback to baseline_v1 in one command with both
  versions in the audit log.
- **Hardware.** Intel Core Ultra 9 275HX (24 cores), NVIDIA RTX 5060 Laptop 8 GB, PyTorch 2.11 (CUDA 13).
- **Latency protocol.**
  - *Model-only:* batch 1, 10 warm-up runs, CUDA-synchronized.
  - *End-to-end:* 100 real HTTP uploads of 1404×1070 JPEGs, 5 warm-up requests excluded, p50 / p95 client latency.

| Setting | p50 | p95 | Throughput |
|---|---|---|---|
| Docker, CPU (`OMP_NUM_THREADS=8`) | 127 ms | 209 ms | ~7 img/s |
| Local, RTX 5060 | 54 ms | 61 ms | ~18 img/s |

Both were measured while another training job shared the machine, so they are conservative. Without the thread limit,
CPU latency was 3.7 s (oversubscription; fixed).

## 8. Bonus stages

- **U-Net segmentation** (`reports/unet.md`). Dice 0.45 ± 0.10, pixel AUROC 0.84 ± 0.07 on validation, with large
  seed spread.
  - It finds solder blobs, misses bent pins, and seed 0 has a systematic false positive.
  - **Not used in the product:** Grad-CAM stays, labelled "approximate".
- **RL tile inspection** (`reports/phase5_rl.md`). **H5 falsified; RL is not kept.** The DQN mostly learned to PASS without inspecting any tile: recall 0.25 ± 0.32
  (seeds 0.00 / 0.62 / 0.14) against 0.95 for the full-image CNN. Reward sensitivity runs (miss penalty 50/200, tile cost 0.5/2)
  did not fix it. One patch call costs 1.59 ms against 2.80 ms for a full-image call, so any policy needing more than about 2 tiles is
  slower anyway. Reported as a negative result (`reports/phase5_conclusion.md`).
- **pcb2–pcb4** (`reports/extra_subsets.md`). The baseline reaches PR-AUC ≥ 0.989 on every board; GAN ≈ ordinary
  augmentation; PGD at ε = 1/255 breaks every baseline; the pre-registered adversarial-training recipe fails on every
  board. The working P4+GAN recipe was not tested on these boards.

## 9. Final test set (Step 9)

Run once on 2026-12-26 after everything was frozen (`results/test/RUN_ONCE.lock`). Full tables:
`reports/final_test.md`. pcb1 test: 220 images, 21 defective.

- **Every validation conclusion held.**
  - C beats scratch and HOG+SVM: PR-AUC 0.991 / 0.961 / 0.847.
  - P1 is the most accurate clean model (PR-AUC 0.994).
  - GAN data never beats no augmentation.
  - Undefended models break at ε = 1/255.
  - P4 is not robust (0.14), while P4+GAN is: 0.90 ± 0.14 at ε = 2/255, 0.73 at 8/255.
- **robust_v1 decisions:**
  - Defective boards: 0 of 21 passed (16 FAIL, 5 REFER).
  - Good boards: 157 PASS, 41 REFER, 1 FAIL, so 21% of all boards go to a human (validation: 23%).
  - Test ECE is 0.065 (validation 0.077).
  - Scratches were never auto-failed; all 3 were referred.
- **Where test differs from validation:**
  - HOG+SVM drops the most (0.934 → 0.847).
  - The adversarially trained families score *higher* clean PR-AUC on test (P4+GAN 0.831 vs 0.778). With 21 defective boards, both are within noise.
  - U-Net is better on test (Dice 0.51 vs 0.45).
- **Shift audit:**
  - Blur σ = 3 makes both P1 and robust_v1 reject every good board.
  - Brightness +40: P1 rejects 99.5% of good boards, robust_v1 25%.
  - pcb1 models fail on pcb2–pcb4 (AUROC 0.48–0.81), while each board's own baseline reaches PR-AUC ≥ 0.955. Per-product models are required.
- **RL on test:** DQN recall 0.35 vs 1.00 for the full-image model; RL stays dropped.

Conclusion: `reports/final_test_conclusion.md`.

## 10. Commercial section

`reports/commercial.md` (customer value, business model options, reality check). **Chosen model:** an on-premise
licence per production line, sold with a per-product validation package (option 1).
In short:
- **Customer and value.** The target is the re-check step after AOI at electronics manufacturers. Decisions are
  repeatable and logged, with a threshold derived from an explicit cost ratio and a human REFER path.
- **Business model options.** An on-premise licence per production line, a per-inspection API, or an enterprise
  subscription with a model-update and validation service.
- **Reality check.**
  - One board in one fixed setup; ~21 defective images per evaluation split.
  - ImageNet weights have unclear commercial terms.
  - Robustness is one-sided and digital-only, and it costs clean accuracy and 23% referrals.
  - Not yet a product without customer pilot data and rights clearance.

## 11. Risk register (every row of the brief's §12) and limitations

| Risk (brief) | Required mitigation (brief) | What we did | Residual risk |
|---|---|---|---|
| **Non-commercial dataset reuse** | Keep DeepPCB / MVTec AD academic-only; trace VisA attribution and all third-party dependencies | DeepPCB and MVTec AD not used at all. VisA CC BY 4.0, attribution in README, reports, service report and About page; archive hash in `provenance.md`. Library licences read from package metadata (`licenses.md`). | ImageNet-pretrained weights have non-commercial terms. A licence-clean backbone (e.g. the scratch CNN, PR-AUC 0.953) or legal review is needed before sale (HUMAN_TASKS). |
| **Synthetic defects not realistic** | Human QA, nearest-neighbour / memorization screening, untouched real-image evaluation | Memorization screen (none found), duplicate filter, diversity metric, mask checks (`gan_quality_audit.md`); all evaluation on **real** images only; AI first-pass visual review. | Two independent AI visual reviews replaced the human sign-off (disclosed). They found artifact-dominated samples, rotated pins and implausible placements, which triggered the pre-set rebuild. The strict rebuild fixed the rotations and placement; conclusions held (clean: no benefit; robustness: kept but fragile) (`gan_visual_review.md`, `sens_gan.md`). Some strict composites still land off tilted boards. |
| **Overclaiming attack defense** | Disclose norm/ε, threat model, digital vs physical | Threat model document; L∞, ε ∈ {1,2,4,8}/255 at full resolution, uint8, real service path; white-box, transfer, adaptive and gradient-free attacks; failed hypotheses and post-hoc deviation disclosed. Model card: "No claim of physical-world robustness". | Robustness is one-sided: robust_v1 rejects 97% of good boards under PGD at ε = 2/255, so an attacker can stop the line though not hide a defect. Bounded, seed-dependent (1–2 of 3 seeds), one board. Physical attacks were not tested. Test set confirms the family effect (P4+GAN 0.90 at ε = 2/255). |
| **Score overconfidence** | Calibrate if practical, add review path, record uncertainty | Temperature scaling (ECE 0.287 → 0.077); REFER band from an explicit cost; uncertainty note on every prediction; calibration explicitly not claimed as a defense. | 23% referral load. Calibration fitted on clean validation (217 images) may not hold under shift or attack. Test ECE 0.065, 21% referrals on test. |
| **Dataset shift** | Obtain customer pilot images; evaluate new cameras, lighting, product variants before sales | Product profile check (pcb1 only; other products rejected); 5 corruptions measured; pcb2–pcb4 replication; PSI drift monitoring on scores. Test audit: pcb1 models fail on pcb2–pcb4 (AUROC 0.48–0.81). | Blur makes robust_v1 reject 96% (val) / 100% (test) of good boards; any new board, camera or lighting needs pilot data and re-validation. |
| **RL adds artificial complexity** | Enforce the observation budget; compare end-to-end latency with full-frame and heuristic baselines | Budgeted environment with action masking; fixed, random, heuristic and full-image baselines; decision gate applied (§8). | Realised: RL did not beat the baselines and was dropped by the gate; the product uses only the full-image model. No added complexity ships. |
| **Unsafe autonomous rejection** | Audit logs, operator override, human referral, controlled rollbacks | SQLite audit log, token-protected reviewer override, REFER to a human, versioned registry with one-line rollback (demonstrated); model card: "Not for autonomous rejection". | Reviewer tokens are a demo mechanism (no user management, no TLS); production needs real authentication and an SOP for REFER handling. |

**Other limitations.**
- **Small evaluation set.** 21 defective validation images; every recall carries wide intervals.
- **Seed variance.** Phase 4 seed variance is larger than some effects.
- **Ceiling on pcb1.** pcb1 is near the ceiling, which limits what clean-data comparisons can show.
- **Disclosed changes.** Amendments 1–3 in Phase 4.
- **Compute budget.** Several experiments were cut:
  - robust training under scarcity;
  - P4+GAN on pcb2–pcb4;
  - combining corruption augmentation with GAN adversarial training;
  - a per-transform augmentation ablation.

## 12. Reproducibility

- **Code and configs.** Code in `src/`, one YAML per run in `configs/`, run scripts in `scripts/`. The README lists
  every command and its time.
- **Splits.** Frozen split manifests in `splits/`. `src/data/prepare.py` re-creates them identically from the
  archive (hash given).
- **Run outputs.** Every run writes `config.yaml`, `metrics.json` and `val_scores.csv`. Reports are generated only
  from those files (`src/phase*_report.py`).
- **Models.** Frozen models are in `models/registry/<version>/` with SHA-256, train config and preprocessing config.
  GAN weights and audits are in `models/gan/`.
- **Environment and seeds.**
  - Pinned packages in `requirements.txt`; Docker image `visionguard:1.0`.
  - Seeds: split 0; training 0, 1, 2.
- **Hardware and latency protocol.** See §7.
- **Not reproduced on a second machine yet** (HUMAN_TASKS).

## 13. Slide outline (≈ 12 slides, 10 minutes + demo)

1. **Problem and customer.** The AOI re-check step: why a missed defect costs 5× a false reject.
2. **Data and protocol.** VisA CC BY 4.0, our split, near-duplicate rule, written hypotheses, 3 seeds.
3. **Phase 1.** Transfer learning table; frozen features fail; ceiling effect.
4. **Phase 2.** The GAN and its audit (sample grid); the scarcity table; H2 falsified.
5. **Phase 3.** One grey level breaks the model (gallery); the transfer threat.
6. **Phase 4.** The four-way table; GAN data made robust training work; one-sided robustness.
7. **Adaptive and Square attacks.** Why we trust the defense; the 23% referral cost.
8. **Research-question answer.** The two halves, and the evidence strength.
9. **Product architecture.** API, registry, audit log, dashboard, Docker; latency table.
10. **Live demo** (`reports/demo_script.md`), with the backup video ready.
11. **Commercial and risks.** Value, model options, risk register highlights.
12. **Limits and next steps.** Pilot data, licence-clean backbone, robust training under scarcity.
    Test-set headline: 0 of 21 defective boards passed; P4+GAN robustness replicated (0.90 at ε = 2/255).
