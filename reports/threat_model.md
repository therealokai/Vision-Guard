# Threat model (Phase 3)

Written 2026-12-25, before any attack was implemented or run.

## Asset and decision under attack
The PASS / FAIL decision of the VisionGuard inspection service for a PCB image (pcb1). The service
receives a full-resolution RGB image (1404×1070, 8-bit), resizes it to 384×384 (`cv2.INTER_AREA`), scales
to [0, 1], and the CNN outputs a defect probability compared with the frozen threshold.

## Attacker goals
| Priority | Goal | Commercial harm | Measured as |
|---|---|---|---|
| **Primary** | Make a **defective** board look **normal** (false accept) | faulty product ships | recall / false-accept rate on attacked defective images |
| Secondary | Make a **good** board look **defective** (false reject) | scrap, line stoppage, loss of trust | false-reject rate on attacked normal images |

## Attacker knowledge
| Setting | Knowledge | Attack |
|---|---|---|
| **White-box** | full weights, architecture, preprocessing, threshold | FGSM, PGD crafted on the target itself |
| **Transfer (black-box)** | same training data and task, but **not** the target weights | PGD crafted on a surrogate model, then sent to the target unchanged |

Surrogates: (a) the same architecture trained with a different seed (ResNet-18 full FT, Phase 1 seed 0
→ applied to seeds 1, 2 and to the GAN models); (b) a different architecture (scratch CNN, Phase 1 seed 0).

## Attacker capability (the budget)
- **Digital only:** the attacker changes pixel values of the image file sent to the service. No physical
  stickers, lighting or camera changes — those are a different threat and are **not** evaluated here.
  Robustness claims in this project are only about this digital setting.
- **Norm:** L∞ on the full-resolution image in [0, 1] pixel scale.
- **Budgets:** ε ∈ {1/255, 2/255, 4/255, 8/255}. 1/255 is one grey level — invisible; 8/255 is the usual
  upper bound in the literature and still hard to see.
- The attacked image must be a valid 8-bit image: perturbations are applied at full resolution, then
  **rounded to uint8** before the service sees them.

## Attack surface = the whole pipeline
Attacks are optimised through a differentiable version of the service preprocessing (area resize to
384×384 → model, which normalizes internally). The final success is then measured on the **real**
service path (uint8 image → `cv2.resize(INTER_AREA)` → model → threshold), so any mismatch between the
differentiable resize and OpenCV works *against* the attacker, never in its favour.

## Out of scope
Physical/real-world attacks, poisoning of training data, model stealing, denial of service, attacks on
the API/infrastructure (handled by input validation and normal security practice in Step 6).

## Evaluation data
Validation split (held out from training; the test split stays untouched until Step 9). All 217 images:
21 defective (primary goal) and 196 normal (secondary goal).
