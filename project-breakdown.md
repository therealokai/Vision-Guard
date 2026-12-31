# VisionGuard AI — project breakdown

This document explains the whole project in one place:
- what the brief asked for;
- what was built and which models were trained;
- every important choice and why we made it;
- what the results were;
- how the repository is organised.

It is written for team members preparing for the viva. Every number here comes from a file in `results/` or `reports/`.
The per-phase detail is in `reports/phase*.md` and the formal write-up in `reports/FINAL_REPORT.md`.

---

## 1. The project in one minute

**Goal.** A system that takes a photo of a printed circuit board (PCB) and returns **PASS** (no defect), **FAIL**
(defect) or **REFER** (uncertain, a human must look). The answer comes with a calibrated defect probability, a heatmap
and an audit record. It must also be **robust**: an attacker who slightly changes the image should not be able to hide a
defect.

**How.** Four required research phases, each building on the last, then a product and two bonus stages:

1. **Phase 1, CNN and transfer learning.** Find the best defect classifier.
2. **Phase 2, GAN augmentation.** Do synthetic defects help when real defects are scarce?
3. **Phase 3, adversarial attacks.** How easily can the classifier be fooled?
4. **Phase 4, defense.** Make it robust, and measure what that costs.
5. **Product.** API, dashboard, audit log, Docker and rollback.
6. **Bonus stages.** U-Net segmentation, RL tile inspection, and replication on 3 more board types.
7. **Final test.** Every frozen model, run once on an untouched test set.

**Headline results.**
- **Clean accuracy is near perfect.** The best plain classifier (ResNet-18, fully fine-tuned) reaches PR-AUC 0.998 on
  validation and 0.994 on test.
- **That model is trivially fooled.** Changing every pixel by **one grey level** (invisible to a human) makes it pass
  every defective board.
- **GAN augmentation did not improve clean accuracy** at any data level (H2 falsified).
- **But GAN data was the ingredient that made robust training work.** Adversarial training with GAN data keeps 90% recall
  under attack on the test set; without it, 14%.
- **The deployed model (`robust_v1`)** passed **0 of 21** defective test boards. The price is that about 21% of boards go
  to a human, clean accuracy drops, and blur makes it reject good boards.

![Accuracy vs robustness](reports/figures/overview_tradeoff.png)

*Left: every accurate model (P1, P2, C-aug) is broken by attacks; only P4+GAN is robust, at a clean-accuracy cost.
Right: on the test set, P4+GAN keeps most of its recall as the attack strength grows, while the others collapse at the
smallest attack.*

---

## 2. What the brief required, and where it is done

| Brief requirement | What we did | Where |
|---|---|---|
| Use a public PCB dataset with clear licence terms | VisA (Amazon), CC BY 4.0. DeepPCB and MVTec AD were rejected (non-commercial / research-only terms) | `reports/provenance.md`, `licenses.md` |
| Fixed train / validation / test split, test untouched until the end | Own stratified 60/20/20 split with a near-duplicate rule; test used **once** (Step 9) | `splits/`, `results/test/RUN_ONCE.lock` |
| Phase 1: CNN baseline and transfer learning, with an ablation | HOG+SVM, scratch CNN, frozen ResNet-18/50, partial and full fine-tuning; 3 seeds | `reports/phase1.md` |
| Phase 2: GAN augmentation under data scarcity, with human and automated quality checks | DCGAN on defect patches, 25/50/100% data levels, G0/G1/G2 arms, memorization/duplicate/mask audit, two visual reviews | `reports/phase2.md`, `gan_quality_audit.md`, `gan_visual_review.md` |
| Phase 3: adversarial attacks and a vulnerability report | FGSM, PGD-10/50, transfer attacks, full resolution, through the real service path | `reports/phase3.md`, `threat_model.md` |
| Phase 4: defense, a four-way table, calibration, a model card | PGD adversarial training (+GAN), corruption training, temperature scaling, REFER band, adaptive and gradient-free attacks | `reports/phase4.md`, `model_card.md` |
| Research question: effect of GAN augmentation on clean performance **and** robustness under scarcity | Answered with both halves and the strength of the evidence | `FINAL_REPORT.md` §6 |
| Product MVP: API, validation, versioned models, PASS/FAIL/REFER, heatmap, audit log, dashboard, report, monitoring, Docker | All built and tested end to end (unit tests plus a real-browser test) | `src/service/`, `app/`, `Dockerfile` |
| Bonus: U-Net, RL, extra data | All three done; RL reported as a negative result | `reports/unet.md`, `phase5_rl.md`, `extra_subsets.md` |
| Commercial section, risk register (every row of the brief's table), reproducibility | Done; business model chosen; 7/7 risk rows addressed | `reports/commercial.md`, `FINAL_REPORT.md` §10–12 |

---

## 3. The whole pipeline

```mermaid
flowchart TD
    A["VisA dataset<br/>pcb1–pcb4, CC BY 4.0"] --> B["Inventory + near-duplicate rule<br/>src/data/prepare.py"]
    B --> C["Fixed split 60/20/20<br/>train 667 · val 217 · test 220"]
    C --> D["Preprocess once<br/>384×384 INTER_AREA, pixels in [0,1]"]
    D --> P1["Phase 1<br/>6 classifier types × 3 seeds"]
    D --> P2["Phase 2<br/>GAN on train defects → synthetic composites<br/>G0 / G1 / G2 × 25/50/100% × 3 seeds"]
    P1 --> BL["baseline_v1<br/>ResNet-18 full fine-tune"]
    BL --> P3["Phase 3<br/>FGSM, PGD, transfer attacks"]
    P2 --> P3
    P3 --> P4["Phase 4<br/>adversarial training ± GAN data,<br/>corruption training, calibration"]
    P2 -- "synthetic defects" --> P4
    P4 --> RV["robust_v1<br/>P4+GAN seed 2<br/>+ temperature + REFER band"]
    RV --> REG["Model registry<br/>models/registry/ (SHA-256)"]
    BL --> REG
    REG --> API["FastAPI service + SQLite audit log"]
    API --> UI["Web UI (React, default)<br/>+ Streamlit dashboard (optional)"]
    API --> DK["Docker compose"]
    RV --> T9["Step 9: one-time test evaluation"]
    D --> BONUS["Bonus: U-Net, RL tiles, pcb2–pcb4"]
```

---

## 4. Data

### 4.1 Dataset choice
- **VisA, subsets pcb1–pcb4.** Each subset is one board type photographed in a fixed setup, about 1000 normal and 100
  defective images, with pixel masks for the defects.
- **pcb1 is the main board** (1404×1070 images). pcb2–pcb4 are used only for the replication bonus and the shift audit.
- **Why VisA:** it is the only common PCB defect dataset with a licence that allows commercial use (CC BY 4.0, with
  attribution). DeepPCB and MVTec AD have non-commercial or research-only terms, which would contradict the commercial
  section. We did not use them at all.
- **Defect types in pcb1:** bent pin, melt, missing component, scratch, and "multi" (several on one board).

### 4.2 The split

```mermaid
flowchart LR
    ALL["pcb1: 1104 images<br/>1004 normal · 100 defective"] --> TR["Train 667<br/>58 defective"]
    ALL --> VA["Validation 217<br/>21 defective"]
    ALL --> TE["Test 220<br/>21 defective<br/>(touched once, Step 9)"]
    TR --> S100["100% subset: 58 defects"]
    S100 --> S50["50%: 29"]
    S50 --> S25["25%: 14"]
```

- **Own stratified 60/20/20 split (seed 0), stratified by defect type.**
  - *Why not VisA's official split?* The brief requires a validation set for tuning **and** an untouched test set.
    VisA's split has only train/test.
- **Near-duplicate rule.** Two images are linked when they are consecutive captures *and* their 64×48 grey thumbnails
  are among the closest 1% of pairs. Linked images always go to the same split.
  - *Why:* consecutive shots of the same physical board are almost identical. Putting one in train and one in test would
    leak the answer and inflate the scores.
- **Scarcity subsets (25/50/100%) are nested:** the 25% defects are inside the 50%, which are inside the 100%.
  - *Why nested:* the differences between levels are then caused only by the amount of data, not by which images were
    picked.
- **Manifests are committed** in `splits/`, and `src/data/prepare.py` re-creates them identically from the archive.

### 4.3 Preprocessing (one function for everything)

| Choice | Value | Why |
|---|---|---|
| Input size | 384×384 | Native images are ~1400×1070; 384 keeps small defects (bent pin tips, scratches) visible while still fitting batch 16 on an 8 GB GPU. The usual 224 would shrink them ~6× |
| Resize | `cv2.INTER_AREA` | Anti-aliased downscaling; plain bilinear aliases thin pins and scratches |
| Aspect ratio | not preserved (1.31 → 1.0) | Every board fills the frame the same way; padding would waste pixels |
| Pixel scale | [0, 1] | Attacks, ε and corruptions are all defined on this scale |
| Normalisation | ImageNet mean/std, as the model's **first layer** | The attack surface is then the real [0,1] image; an attack cannot hide in the normalisation step |
| Same code path | training, attacks, service | The API is tested to give the same score as the research code for the same image |

---

## 5. How we evaluated (the rules that make the numbers trustworthy)

- **Validation is for every choice; test is for the final answer only.**
  - Validation chose epochs, thresholds, temperatures and REFER bands.
  - The test set was run once, at the end, behind a lock file that refuses a second run.
- **Hypotheses were written before results.** Each phase has a `phase*_preregistration.md`. It lists the results we
  already knew at the time it was written. Any later change is a dated, disclosed **amendment**, never a silent edit.
- **3 training seeds** for every neural model; results are reported as mean ± std. Bootstrap 95% confidence intervals
  are in the phase reports.
- **Main metric: PR-AUC**, plus recall, false-reject rate and AUROC.
  - *Why PR-AUC:* with 10% defective boards, accuracy and even AUROC look good for weak models. PR-AUC focuses on the
    rare defective class.
- **Recall and false-accept rate come first** in every selection rule, because a missed defect is the expensive error.
- **Training-only rule:** the GAN, augmentation and adversarial training used training images only.
- **Reports are generated from result files** (`src/phase*_report.py`). No number is typed by hand.

---

## 6. The decision layer (thresholds and why)

```mermaid
flowchart LR
    IMG["Uploaded image"] --> PRE["Preprocess<br/>384×384, [0,1]"]
    PRE --> NET["ResNet-18<br/>raw score s"]
    NET --> CAL["Temperature scaling<br/>p = sigmoid(logit(s) / T)"]
    CAL --> D1{"p < t_low ?"}
    D1 -- yes --> PASS["PASS"]
    D1 -- no --> D2{"p ≥ t_high ?"}
    D2 -- yes --> FAIL["FAIL"]
    D2 -- no --> REF["REFER to a human"]
```

### 6.1 The cost ratio: a missed defect costs 5× a false reject
- The threshold is the value that **minimises 5·FN + 1·FP** on validation. FN is a missed defect (false accept); FP is a
  good board rejected (false reject).
- **Why 5:1:** a defective board that ships costs far more (returns, field failures, reputation) than re-checking a good
  board. The brief's own RL reward uses the same ratio (−100 vs −20).
- The whole team confirmed this ratio on 2026-12-26.
- **Why not simply 0.5:** 0.5 assumes both errors cost the same and that the score is a calibrated probability. Neither is
  true here.
- **Tie-break:** when two thresholds give the same cost, the lower (safer) one wins, and the threshold is placed halfway
  between scores. That way no defect sits exactly on the boundary, where rounding could flip it.

### 6.2 Calibration: temperature scaling
- **Problem:** the raw scores were badly overconfident. Expected calibration error (ECE) was 0.287 on validation.
- **Fix:** one parameter, the temperature T, fitted on validation. T = 0.218 for robust_v1. That gives ECE **0.077 on
  validation** and **0.065 on the untouched test set**.
- **Why temperature scaling:** it is the simplest standard method (one parameter, so it cannot overfit 217 images). It
  also never changes the ranking of boards, only how confident the scores are.
- Calibration is about honest confidence on clean images. It is **not** claimed as a defense against attacks.

### 6.3 The REFER band
- Two thresholds on the calibrated probability: **t_low = 0.0547** and **t_high = 0.0787** for robust_v1. They are chosen
  to **minimise 5·FN + 1·FP + 0.25·REFER** on validation.
- **Why 0.25 for a referral:** a human look is cheap compared with either error. The brief's RL reward again gives the
  ratio (−5 vs −20 vs −100, rescaled).
- **Result:**
  - Validation: 0 missed defects and 0 false rejects, but 50 of 217 boards (23%) referred.
  - Test: 0 missed defects, 1 false reject, 21% referred.
- **Why a REFER band at all:** robust_v1's scores for good and defective boards overlap. Forcing a PASS/FAIL there means
  silent errors; REFER turns them into human work, and the product is designed as decision support anyway.

### 6.4 The registry values

| Model version | What it is | Raw threshold | Temperature | REFER band |
|---|---|---|---|---|
| `baseline_v1` | ResNet-18 full fine-tune, Phase 1, seed 2 | 0.409 | 1.0 (none) | none (PASS/FAIL only) |
| `robust_v1` (deployed) | P4+GAN adversarially trained ResNet-18, seed 2 | 0.350 | 0.218 | 0.0547 – 0.0787 |

Both are frozen in `models/registry/<version>/` with the weights' SHA-256, the training config and the preprocessing
config. The service refuses weights whose hash does not match.

---

## 7. Phase 1 — which classifier? (CNN and transfer learning)

**Hypotheses.**
- **H1:** partial fine-tuning beats training from scratch and frozen features.
- **H1b:** it beats a classical HOG+SVM baseline.

**Models trained** (all on the same split, cost rule and flips augmentation; 3 seeds each except the deterministic SVM):

| Model | Setup | Why it is in the ablation |
|---|---|---|
| HOG + SVM | HOG (grey, 128 px) + HSV colour histogram, C chosen on validation from {0.1, 1, 10, 100} | Classical baseline the brief asks for |
| A: scratch CNN | 5 conv blocks (16→128 channels), 40 epochs, lr 1e-3 | Is pretraining needed at all? Also the only licence-clean option |
| B: ResNet-18 frozen / ResNet-50 frozen | ImageNet features, only the head trained, lr 1e-3 | Are generic ImageNet features enough? Does a bigger backbone help? |
| C: ResNet-18 partial fine-tune | last block (`layer4`) + head trained, lr 3e-4 | The brief's main transfer-learning setting |
| ResNet-18 full fine-tune (bonus) | all layers trained, lr 1e-4 | Upper bound of adaptation |

Shared training settings:
- AdamW optimiser with a OneCycle learning-rate schedule, weight decay 1e-4, batch 16, 30 epochs (40 for scratch);
- class-balanced loss (`pos_weight` = normals / defects);
- epoch chosen by best validation PR-AUC.

**Results (validation PR-AUC):**

| HOG+SVM | Scratch | R18 frozen | R50 frozen | R18 partial | R18 full |
|---|---|---|---|---|---|
| 0.934 | 0.953 ± 0.007 | 0.437 ± 0.023 | 0.527 ± 0.004 | 0.989 ± 0.005 | **0.998 ± 0.002** |

**What it means.**
- H1 and H1b are supported as trends, but the confidence intervals overlap with only 21 defective validation boards.
- Frozen features fail badly. ImageNet's global features do not capture a tiny bent pin; the backbone must adapt.
- A bigger frozen backbone (ResNet-50) does not fix that.
- pcb1 is near the **ceiling**: clean accuracy cannot show further improvements. That is why the later phases test
  scarcity, corruption and attacks.

**Choice: ResNet-18 full fine-tune → `baseline_v1`** (the median-PR-AUC seed, seed 2). It is the most accurate model, and
ResNet-18 is fast enough (54 ms end to end on GPU). Every later phase uses the same architecture, so differences come from
the training method, not the network.

---

## 8. Phase 2 — does GAN augmentation help when defects are scarce?

**Hypothesis.** H2: at 25% of the training defects, GAN-augmented training (G2) beats ordinary augmentation (G1) by more
than one seed standard deviation.

### 8.1 How the synthetic defects are made

```mermaid
flowchart LR
    TD["Train defect images<br/>+ masks (one level)"] --> PX["Cut 64×64 patches around<br/>each defect (RGB + mask)"]
    PX --> GAN["DCGAN<br/>6000 iterations"]
    GAN --> GEN["2000 generated<br/>patches + masks"]
    GEN --> AUD["Automated audit<br/>mask size · memorization · duplicates"]
    AUD --> CMP["Paste mask pixels onto<br/>normal train boards, at an<br/>aligned real-defect location"]
    CMP --> SYN["Synthetic defective images<br/>2 per real defective image"]
```

| Choice | Value | Why |
|---|---|---|
| Generate patches, not whole boards | 64×64 crops around defects | ~58 defect images cannot train a full-image GAN; defects are local |
| 4 channels | RGB + defect mask | The mask says *where* the defect is, so it can be pasted without its background |
| Architecture | DCGAN with upsample+conv generator; spectral-norm discriminator | Small, stable on tiny data. The first transposed-conv version gave checkerboard artifacts and was rejected |
| DiffAugment | flips, rotations, translation, brightness/contrast on real and fake | Stops the discriminator memorising 36–124 patches |
| One GAN per data level | trained only on that level's training defects | No leakage from more data into the scarce levels |
| Compositing | phase-correlation alignment (boards appear at 0° and 180°) | Defects land where real defects occur on the board, not on the cloth |
| Amount | 2 synthetic images per real defective image | Pre-registered ratio; keeps real data dominant |
| Matched compute | steps per epoch depend on the real data size only | G2 must not win just by training longer |

**Automated audit** (all levels):
- mask-size check;
- **memorization check:** distance to the nearest real patch, including flipped and rotated copies, must be above the 5th
  percentile of real-to-real distances. No memorization was found;
- **duplicate filter:** removed 7–34% of samples (partial mode collapse);
- diversity: generated samples reach 78–89% of the real patches' diversity.

### 8.2 The experiment
3 arms × 3 data levels × 3 seeds = **27 runs**:
- **G0:** real data only (flips);
- **G1:** plus ordinary augmentation (brightness ±0.1, contrast 0.85–1.15, shifts ≤ 16 px);
- **G2:** G1 plus the GAN composites.

| Level | G0 | G1 | G2 |
|---|---|---|---|
| 25% | 0.952 | 0.913 | 0.924 |
| 50% | 0.969 | 0.969 | 0.972 |
| 100% | 0.998 | 0.987 | 0.990 |

**H2 is falsified.**
- At 25%, G2 − G1 = +0.011 ± 0.041, and the sign changes between seeds. G2 is below G0 in every seed.
- pcb2–pcb4 show the same: G2 ≈ G1. On test, GAN data is never better than no augmentation.
- One plausible reason (not tested): the GAN creates *additive* defects, while a missing component is an *absence*.
  Recall on missing components drops with synthetic data.

### 8.3 The visual quality reviews
- **Two independent AI reviews** of the generated samples were done at high resolution: ours, and a second tool given only
  the images and a written prompt. They replace the human check the brief asks for, which the team could not do; this is
  disclosed.
- **Both reviews agree on these points:**
  - 50% is the best-looking level.
  - At 25% and 100%, many generated pins are **rotated horizontally**, while real pins are vertical. The cause is that the
    rotations in DiffAugment were always on and leaked into the generator (a known GAN failure).
  - Several percent of kept samples show no visible defect under the mask.
  - Many composites land in implausible places.
- **Consequence:** at 100%, both reviews reject more than the pre-set limit of 5 of 48 kept samples. The pre-stated rule
  is therefore applied: a **stricter rebuild**, run as a validation-only sensitivity analysis. The test set cannot be used
  again.
  - The GANs were retrained without rotations, and the pins are now vertical like the real ones.
  - A visibility filter was added.
  - Each defect is pasted where its nearest real defect sits.

### 8.4 Sensitivity analysis: does cleaner GAN data change the conclusions? (`reports/sens_gan.md`)
The protocol was written before any model was trained on the strict data. 9 G2 runs and 3 P4+GAN runs were redone.

| Question | Original GAN data | Strict GAN data | Reading |
|---|---|---|---|
| Clean PR-AUC at 25% (G2) | 0.924 | 0.939 (G1 0.913, G0 0.952) | Still no real benefit: H2 stays falsified |
| P4+GAN PGD-10 recall, ε = 2/255 | 0.84 ± 0.19 | 0.68 ± 0.47 | Kept by the pre-set rule, but fragile |
| P4+GAN clean PR-AUC | 0.78 | 0.44 | Higher clean cost |
| Seeds with real robustness (high recall *and* normal false rejects under attack) | 1–2 of 3 | 1 of 3 | Without GAN data: 0 of 3 |

**Lesson.** Recall under attack alone can mislead. A model that rejects *every* board under attack also has recall 1.0.
That is why the false-reject rate under attack is reported next to it.

---

## 9. Phase 3 — how easily is the model fooled?

**Threat model** (`reports/threat_model.md`).
- **Attacker:** can change the uploaded digital image by at most ε per pixel (L∞), with ε ∈ {1, 2, 4, 8}/255.
- **Goal:** turn a FAIL into a PASS (hide a defect), or force false rejects.
- **Not covered:** physical attacks (stickers, lighting) and compromised cameras.

**Choices that make the attack realistic:**

| Choice | Why |
|---|---|
| Attack the **full-resolution** upload, not the 384 px tensor | That is what an attacker can actually change |
| Exact differentiable INTER_AREA resize inside the attack | The gradient sees the same downscale as the service, so the attack is not weakened by a mismatch |
| Round the attacked image to **uint8** | A real image file has integer pixels; an attack that only works in floating point is not real |
| Score through the **real service path** | The number reported is what the API would answer |
| White-box (FGSM, PGD-10, PGD-50) **and** transfer (surrogate ResNet-18, surrogate scratch CNN) | White-box is the worst case; transfer is an attacker without our weights |

**Results (validation, recall on defective boards):**

| Attack | ε=1 | ε=2 | ε=4 | ε=8 |
|---|---|---|---|---|
| PGD-10 on P1 baseline | 0.00 | 0.00 | 0.00 | 0.00 |
| PGD-10 on P2 GAN-augmented | 0.00 | 0.00 | 0.00 | 0.00 |
| Transfer (same-architecture surrogate) → P1 | 0.07 | 0.00 | 0.00 | 0.00 |

- **H3 supported:** one grey level flips every defective board to PASS, and every good board to FAIL.
- **H3b:** GAN augmentation gives no real robustness. FGSM and transfer attacks overstate it; PGD breaks it.
- **H3c falsified:** transfer is *not* much weaker. An attacker with public data and the same architecture breaks the
  model without our weights.

Conclusion for Phase 4: the defense must be judged against PGD, transfer **and** an adaptive attack, never against FGSM
alone.

---

## 10. Phase 4 — making it robust, and what it costs

**Hypotheses.**
- **H4:** PGD adversarial training lifts PGD-10 recall at ε = 2/255 to ≥ 0.70.
- **H4-cost:** it costs clean accuracy.
- **H4-transfer:** transfer attacks no longer work.
- **H4-GAN:** GAN data adds no robustness.
- **H4-corr:** corruption training helps corruptions, not attacks.

### 10.1 Families trained (all ResNet-18 full fine-tune, 30 epochs, 3 seeds each = 21 runs)

| Family | What changes | Why it is there |
|---|---|---|
| **P4** | PGD adversarial training | The pre-registered defense |
| **P4+GAN** | P4 + the Phase 2 synthetic defects (100% level) | Does GAN data change robust training? (the research question) |
| **C-aug** | random realistic corruptions in training (brightness, blur, JPEG, noise, p = 0.5) | Robustness to ordinary image quality, which is a different threat |
| **P4_aug** (Amendment 2) | P4 + ordinary augmentation instead of GAN data | Control: is it the GAN, or *any* extra augmentation? |
| **P4W_GAN** (Amendment 2) | P4+GAN, warm-started from P1 | Can starting from a good model keep clean recall? |

**Adversarial training settings** (identical for every P4 family):
- PGD with ε = 4/255, 7 steps of 1/255, applied at the 384 px model input;
- 50% of each batch adversarial;
- ε ramped up over the first 5 epochs.

| Setting | Why |
|---|---|
| ε = 4/255 in training | Covers the main evaluation range (1–4/255); 8/255 is kept as an out-of-training stress test |
| Ramp over 5 epochs | Standard practice: full ε from the first step makes it hard for training to get started |
| Epoch chosen on **robust** validation PR-AUC (PGD-10) | Otherwise selection picks the most accurate but least robust epoch |

### 10.2 What happened

| Model (validation) | Clean recall | Clean PR-AUC | PGD-10 recall ε=2 | Transfer ε=4 | False rejects under blur |
|---|---|---|---|---|---|
| P1 baseline | 1.00 | 0.998 | 0.00 | 0.00 | 1.00 |
| P2 GAN-aug | 0.98 | 0.990 | 0.00 | 0.24 | 0.64 |
| P4 (pre-registered) | 0.86 | 0.691 | 0.00 | 0.32 | 1.00 |
| **P4+GAN** | 0.92 | 0.778 | **0.84** | **0.90** | 0.96 |
| P4_aug (control) | 0.63 | 0.578 | 0.02 | 0.29 | 1.00 |
| C-aug | 1.00 | 0.997 | 0.00 | 0.00 | **0.08** |

- **H4 falsified.** The pre-registered P4 never learned robustness: its robust PR-AUC stayed around 0.05 in every epoch.
- **H4-GAN falsified, and this is the main finding.** Only the GAN data made adversarial training work. The P4_aug control
  rules out "any extra augmentation helps".
  - *Explanation, not tested:* with 58 real defects, robust training must cover an ε-ball around each defect, and extra
    defect examples give it more of the defect region to cover.
- **H4-cost confirmed, and large:** clean PR-AUC drops from 0.998 to 0.78.
- **Corruptions are a separate problem:** C-aug fixes blur and brightness false rejects but has zero attack robustness. No
  model has both.
- **The robustness is one-sided.** Attacks rarely *hide* a defect, but they can still *force false rejects*: about 70% of
  good boards at ε = 4/255 for the family. For the deployed seed itself (robust_v1), 97% already at ε = 2/255.
  - It fails safe, since nothing defective passes; with the 5:1 costs that is the safer side to fail on.
  - But an attacker can stop the line.

### 10.3 Is the robustness real? (checking for gradient masking)
A defense can look robust only because its gradients are useless to the attacker. We checked with two attacks that do not
rely on the standard gradient:
- **Adaptive attack:** PGD-100 with 5 random restarts and a margin loss aimed directly at PASS. It got **1 of 21**
  defective boards to PASS at every ε up to 8/255.
- **Square Attack:** gradient-free, 1000 queries. Also **1 of 21**. The same budget makes the undefended baseline miss
  11–12 of 21.

A black-box attack doing no better than a white-box one is the expected sign of no gradient masking.

### 10.4 Selection and the three amendments (all disclosed)
- **Amendment 1:** the Square Attack budget was fixed (ε 4 and 8/255, 1000 queries), before any defended result.
- **Amendment 2:** P4_aug and P4W_GAN were added after P4 failed, before any attack evaluation of them.
- **Amendment 3:** the pre-registered selection rule required mean clean recall ≥ 0.95, which no defended family reached.
  - So the rule picks the undefended P1.
  - We deployed **P4+GAN seed 2** instead, as a disclosed post-hoc deviation, written down before the adaptive attack was
    run.
  - Shipping P1 under the name "robust" would have been misleading.
- **Team decision (2026-12-26): ship `robust_v1`.** `baseline_v1` is the one-line rollback for sites where blur or
  lighting, not attackers, is the main risk.

---

## 11. Every model we trained

| Group | Models | Count | Kept? |
|---|---|---|---|
| Phase 1 | HOG+SVM; scratch CNN; ResNet-18 frozen / partial / full; ResNet-50 frozen | 6 types × 3 seeds (SVM deterministic) | ResNet-18 full seed 2 → **baseline_v1** |
| Phase 2 | GAN per data level (25/50/100%) | 3 GANs | Weights in `models/gan/` |
| Phase 2 | G0 / G1 / G2 classifiers × 3 levels | 27 runs | Evidence only |
| Phase 4 | P4, P4+GAN, C-aug, P4_aug, P4W_GAN | 15 runs | P4+GAN seed 2 → **robust_v1** |
| Bonus U-Net | ResNet-18-encoder U-Net | 3 seeds | Not in the product |
| Bonus RL | patch detectors (2-fold + full) and DQN agents (3 main + 4 sensitivity) | 10 | Dropped (negative result) |
| Bonus pcb2–4 | Phase 1–4 key runs on 3 more boards | 48 checkpoints | Evidence only |
| Sensitivity analysis | strict GANs + G2 and P4+GAN reruns | 3 GANs + 12 runs | Validation-only side analysis (§8.4) |

All checkpoints (about 4.6 GB) are on Hugging Face (`TheRealOKAI/visionguard-models`); `python -m src.hf_models download`
fetches them.

**Selectable in the product.** Besides robust_v1 (default) and baseline_v1, the five other Phase 1 types are registered
as `r18_partial_v1`, `r18_frozen_v1`, `r50_frozen_v1`, `scratch_v1` and `svm_v1`. Each uses the same seed rule as
baseline_v1 (the median validation PR-AUC of its 3 seeds, decided on validation only), its own validation threshold, and
no REFER band. `python -m src.model_zoo` registers them and writes `models/registry/compare.json`, which the web UI's
**Models** page shows. Training FLOPs there are computed, not logged: PyTorch's `FlopCounterMode` counts the per-image
forward, training forward+backward and PGD input-gradient FLOPs on the real networks, and these are multiplied by each
run's schedule (steps × batch, PGD steps, per-epoch validation). The SVM's FLOPs count only the kernel evaluations.
Test numbers on that page are read from the one-time Step 9 results; the test set was not run again.

---

## 12. The product

```mermaid
flowchart LR
    U["Operator / reviewer<br/>browser"] --> WEB["Web UI, React + nginx<br/>:8080 (default)"]
    U --> DB["Streamlit dashboard<br/>:8501 (optional)"]
    WEB -- "/api proxy" --> API["FastAPI<br/>:8000"]
    DB -- HTTP --> API
    CLI["Other systems<br/>curl / MES"] -- HTTP --> API
    API --> V["Input validation<br/>type · size · dimensions · product"]
    V --> M["Loaded model version<br/>from models/registry/"]
    M --> G["Grad-CAM heatmap<br/>(labelled approximate)"]
    API --> SQL[("SQLite audit log<br/>image SHA-256, version,<br/>thresholds, verdict, feedback")]
    API --> MON["Monitoring endpoint<br/>latency, false accepts/rejects,<br/>PSI score drift"]
    HF["Hugging Face<br/>model weights"] -. "download if missing,<br/>SHA-256 checked" .-> M
```

| Feature | Choice | Why |
|---|---|---|
| API | FastAPI: `/predict`, `/feedback`, `/history`, `/report/{id}`, `/monitoring`, `/health` | Standard, typed, documents itself at `/docs` |
| Input validation | PNG/JPEG/BMP only, ≤ 20 MB, sides 256–6000 px, real image decode, product must be `pcb1` | Reject what the model was never validated on instead of guessing |
| Versioned models | Model + threshold + temperature + REFER band loaded together by version; SHA-256 checked | A threshold belongs to one model; mixing them silently breaks the decision |
| Rollback | `VG_MODEL_VERSION=baseline_v1 docker compose up -d api` | One line, and every inspection records which version decided |
| Audit log | SQLite; stores the image's **SHA-256**, not its name or pixels | Traceable without storing customer images or names |
| Reviewer override | Needs a reviewer token (`X-Reviewer-Token`), recorded with the reviewer's name | Only authorised people can change a verdict |
| Heatmap | Grad-CAM × score, labelled "approximate" | Shows where the score came from; it is not a defect mask (the U-Net was not good enough) |
| Report | Downloadable HTML per inspection | Evidence for a quality record |
| Monitoring | Counts from reviewer feedback, latency p50/p95, PSI drift of scores against validation | Detects when the production images drift away from the validated setup |
| User interfaces | **Web UI** (React + TypeScript, served by nginx, default) and the **Streamlit** dashboard (optional); both use the same API | The web UI is the polished product face (themes, team page, decision scale, model picker, model comparison page); Streamlit stays as a quick research dashboard and always uses the active model |
| Deployment | Docker images + compose (API + web UI; Streamlit via a profile), CPU, `OMP_NUM_THREADS=8` | Runs anywhere; the thread limit fixed a 3.7 s CPU latency caused by oversubscription |

**Measured latency** (100 real uploads of full-resolution JPEGs): Docker CPU p50 127 ms / p95 209 ms (about 7 images/s);
local GPU p50 54 ms / p95 61 ms (about 18 images/s).

**Testing.**
- 20 unit and integration tests (`pytest`), including one that runs every selectable model through the API. They check, for example, that the API gives the same score as the research
  code, the input validation, reviewer authentication, and the weight-hash check.
- `scripts/e2e_web.py` does the same for the web UI, and also inspects a defective board with each of the 7 models.
- `scripts/e2e_dashboard.py` drives a **real Chrome browser** through the whole demo against the Docker build: upload,
  FAIL / PASS / REFER, wrong token refused, feedback, report download, every page. It fails on any server error.

---

## 13. Bonus stages

### 13.1 U-Net segmentation
- **What:** a U-Net with a ResNet-18 encoder that predicts the defect mask pixel by pixel. Loss: BCE with pos_weight 10,
  plus soft Dice. 40 epochs, 3 seeds.
- **Results:**
  - Validation: Dice 0.45 ± 0.10, pixel AUROC 0.84. Test: Dice 0.51, pixel AUROC 0.96.
  - It finds solder blobs and misses bent pins, and the seed spread is large.
- **Choice: not used in the product.** It is not reliable enough to show as "the defect". Grad-CAM, labelled approximate,
  stays.

### 13.2 RL budgeted tile inspection
- **Idea:** split the board into 16 tiles and let an RL agent inspect only the tiles it needs, to save compute.
- **What was built:**
  - a patch detector per tile, cross-fitted so the agent never sees over-confident scores;
  - a DQN agent with action masking, replay buffer, target network and Double-DQN;
  - the brief's reward (−1 per tile, +10 correct, −100 missed defect, −20 false reject, −5 refer);
  - random, fixed-order and saliency-first baselines, plus the full-image model.
- **Result: H5 falsified.** The agent learned to PASS without looking: recall 0.25 ± 0.32 against 0.95 for the full-image
  model.
  - With about 10% defective boards, "always PASS" scores almost as well as guessing, and inspecting costs reward.
  - One tile call takes 1.59 ms and a full-image call 2.80 ms, so any policy needing more than about 2 tiles is slower
    anyway.
- **Decision gate: RL is not kept.** It is reported as a negative result.

### 13.3 pcb2, pcb3, pcb4
- **Baseline:** reaches PR-AUC ≥ 0.989 on every board.
- **GAN vs ordinary augmentation:** about the same.
- **Attacks:** PGD at ε = 1/255 breaks every baseline.
- **Robust training:** the pre-registered recipe fails on every board. The working P4+GAN recipe was not tried there
  (compute).

---

## 14. Final test (Step 9, run once)

- **Setup:** pcb1 test, 220 images, 21 defective. Run once on 2026-12-26, after everything was frozen.
- **Every validation conclusion held:**
  - partial fine-tuning beats scratch and HOG+SVM;
  - GAN data never beats no augmentation;
  - undefended models break at ε = 1/255;
  - **P4+GAN keeps recall 0.90 at ε = 2/255**, while P4 gets 0.14 and P4_aug 0.16.
- **robust_v1 decisions:**

  | Truth | PASS | REFER | FAIL |
  |---|---|---|---|
  | Defective board (21) | **0** | 5 | 16 |
  | Good board (199) | 157 | 41 | 1 |

- **Test ECE:** 0.065.
- **Scratches** were never auto-failed; all 3 were referred.
- **Shift audit:**
  - blur makes both P1 and robust_v1 reject every good board;
  - with brightness +40, robust_v1 is far more stable than P1 (25% vs 99.5% false rejects);
  - pcb1 models fail on the other boards (AUROC 0.48–0.81), while each board's own model reaches PR-AUC ≥ 0.955.

---

## 15. The research question, answered

> *How does GAN-assisted augmentation affect both clean defect-detection performance and adversarial robustness under
> controlled data scarcity?*

- **Clean performance: no benefit at any scarcity level** (25/50/100%, 4 boards, 3 seeds).
- **Robustness:**
  - On its own, none: P2 breaks at ε = 1/255.
  - Combined with adversarial training, it was the **only** factor that made robust training succeed. Confirmed on test,
    and again with cleaner GAN data, but only in 1–2 of 3 seeds: GAN data *can enable* robust training; it does not
    guarantee it.
- **Under scarcity for robustness: not measured.** Adversarial training was run at 100% data only (compute). This is the
  natural next experiment.
- **Strength of evidence:**
  - The clean-accuracy result is solid: many seeds, levels and boards.
  - The robustness result rests on 3 seeds on one board, with one weak seed. It is promising, not proven.

---

## 16. Decision log: every important choice and why

| # | Decision | Alternatives considered | Why we chose it |
|---|---|---|---|
| 1 | VisA, CC BY 4.0 | DeepPCB, MVTec AD | Only licence compatible with a commercial section |
| 2 | Own 60/20/20 split + near-duplicate rule | VisA's train/test split | The brief needs an untouched test set *and* validation; near-duplicates would leak |
| 3 | Nested 25/50/100% scarcity subsets | Independent random subsets | Isolates the effect of data amount |
| 4 | 384×384, INTER_AREA, normalisation inside the model | 224 px; bilinear | Small defects stay visible (not tested at 224); anti-aliasing; attacks act on real pixels |
| 5 | PR-AUC as main metric; recall first | Accuracy, AUROC | 10% positives; a missed defect is the costly error |
| 6 | 3 seeds, mean ± std, bootstrap CIs | 1 seed | Seed spread is often larger than the effects |
| 7 | Written hypotheses + disclosed amendments | Deciding after seeing results | Prevents cherry-picking; the reader can see what was planned |
| 8 | Threshold minimises 5·FN + 1·FP | 0.5; maximise F1 | Encodes the real business cost; confirmed by the team |
| 9 | ResNet-18 everywhere after Phase 1 | ResNet-50, scratch CNN | Most accurate, fast; same architecture isolates training effects |
| 10 | Full fine-tuning for the baseline | Partial fine-tuning (the brief's main setting) | Best PR-AUC (0.998 vs 0.989); both are reported |
| 11 | GAN on 64×64 RGB+mask patches, pasted with alignment | Full-image GAN; diffusion model | Too little data for full images; a GAN fits the compute budget; masks enable clean pasting |
| 12 | Memorization, duplicate and mask audit + two visual reviews | Visual check only | Scales to 2000 samples; memorization would be cheating |
| 13 | Attacks at full resolution, uint8, through the service path | Attack the 384 px tensor | Measures what a real attacker could do |
| 14 | Judge the defense with adaptive and gradient-free attacks | FGSM/PGD only | Rules out gradient masking (fake robustness) |
| 15 | PGD training at ε = 4/255 with a 5-epoch ramp; select on robust PR-AUC | larger ε; select on clean PR-AUC | Covers the main evaluation range; easier start; selects robust epochs |
| 16 | Temperature scaling | Isotonic regression, Platt | One parameter cannot overfit 217 images; keeps the ranking |
| 17 | REFER band with referral cost 0.25 | Hard PASS/FAIL | Turns overlap into human review instead of silent errors |
| 18 | Deploy P4+GAN seed 2 (Amendment 3) | P1 (the rule's pick) | Only robust model; disclosed post-hoc; P1 stays as rollback |
| 19 | Grad-CAM as the heatmap, labelled approximate | U-Net mask | U-Net Dice 0.45 is not reliable enough to present as "the defect" |
| 20 | Drop RL | Ship the RL inspector | Failed its pre-set decision gate |
| 21 | SQLite + image SHA-256 audit log | Store images/file names | Traceable without personal data |
| 22 | Docker CPU image with a thread limit | GPU image | Runs on any machine; 127 ms is fast enough for a re-check station |
| 23 | Weights on Hugging Face with a hash check | Git LFS | Free, standard; the hash in git prevents a swapped model |
| 24 | On-premise licence per line + validation package | Pay-per-image API | Factories keep images on site; every product needs its own validation |

---

## 17. Repository structure

```text
Vision-Guard/
├── README.md                 install, data, reproduce, run the product
├── project-breakdown.md      this document
├── vision-guard.md           the step-by-step build checklist
├── requirements.txt          pinned packages
├── Dockerfile, docker-compose.yml
├── configs/
│   ├── preprocess.yaml       the one preprocessing definition
│   ├── service.yaml          active model version, rollback version, upload limits, HF repo
│   ├── phase1/ phase2/ phase4/   one YAML per experiment
├── splits/                   frozen train/val/test manifests (+ scarcity subsets), pcb1–pcb4
├── src/
│   ├── data/                 inventory, split, 384 px cache
│   ├── models/               CNNs, HOG+SVM, detector wrapper (Grad-CAM)
│   ├── train.py              one trainer for Phases 1, 2 and 4 (augmentation, synthetic data, PGD training)
│   ├── metrics.py            PR-AUC, cost-optimal threshold, bootstrap CIs
│   ├── gan/                  DCGAN, build + audit + compositing, review sheets
│   ├── attacks/              differentiable INTER_AREA, FGSM/PGD/transfer, service-path scoring
│   ├── defense/              corruptions, calibration, REFER band, adaptive + Square attacks
│   ├── rl/                   tiles, patch detector, DQN environment and agent
│   ├── service/              FastAPI app, model registry, benchmark
│   ├── phase*_report.py, step8.py, step9.py   report generators (numbers come only from results/)
│   ├── train_unet.py         bonus U-Net
│   └── hf_models.py          Hugging Face upload/download with SHA-256 check
├── web/                      React + TypeScript web UI (default): blue/dark/light themes, team page; nginx in Docker
├── app/dashboard.py          Streamlit dashboard (optional UI)
├── models/
│   ├── registry/baseline_v1/ frozen baseline (weights, model.json with thresholds + hash)
│   ├── registry/robust_v1/   frozen deployed model
│   └── gan/                  GAN weights per data level
├── results/                  every run: config.yaml, metrics.json, val_scores.csv (checkpoints on Hugging Face)
│   └── test/                 the one-time test results + RUN_ONCE.lock
├── reports/                  phase reports, preregistrations, conclusions, model card, final report, build log
├── scripts/                  run scripts per phase, browser end-to-end test
└── tests/                    pytest suite
```

---

## 18. How to run it

```bash
git clone https://github.com/therealokai/Vision-Guard && cd Vision-Guard
pip install -r requirements.txt
python -m src.hf_models download        # deployed models (~90 MB); add --what all for every checkpoint
docker compose up --build               # web UI http://localhost:8080 · API http://localhost:8000/docs
docker compose up --build api dashboard # or the Streamlit UI on http://localhost:8501
```

- **Reviewer token for the demo:** `demo-token`.
- **Good test images:** `Anomaly/000.JPG` → FAIL, `Normal/0000.JPG` → PASS, `Normal/0208.JPG` → REFER, all from
  `data/raw/VisA/pcb1/Data/Images/`.
- **Rollback:** `VG_MODEL_VERSION=baseline_v1 docker compose up -d api`.
- **Reproducing an experiment:** each phase is one script plus one report command. Commands and times are in the README.

---

## 19. Limits (what we do not claim)

- **One board type, one camera setup.** Other boards need their own models (shown on test).
- **Small evaluation sets:** 21 defective boards per split, so every recall figure has wide intervals.
- **Robustness:**
  - digital L∞ only, with nothing physical;
  - one-sided, since attacks can still force false rejects;
  - from one recipe, with one weak seed.
- **The robust model is not corruption-robust:** blur makes it reject good boards.
- **About 21% of boards go to a human.** The product assumes a human review step.
- **ImageNet-pretrained weights** have non-commercial terms. A sale needs legal review or the licence-clean scratch CNN
  (PR-AUC 0.953).
- **GAN quality:** two AI reviews found rotated and invisible synthetic defects. A strict rebuild fixed the rotation, and
  the conclusions held. The human sign-off the brief asks for was replaced by two independent AI reviews (disclosed).
