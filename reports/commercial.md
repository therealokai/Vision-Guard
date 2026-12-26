# Commercial section (business judgement, not measurement; agreed by the team 2026-12-26)

## Customer and problem
Electronics manufacturers and contract assemblers (EMS) inspect boards after soldering and assembly.
Automated optical inspection (AOI) machines exist but are rule-based, expensive to re-program per product, and
produce many false calls that humans re-check; fully manual inspection is slow and inconsistent between shifts.
VisionGuard targets the **re-check / second-opinion step**: a learned model per product that turns each image into a
defensible decision with evidence and an audit trail.

## Customer value (what the prototype demonstrates, and how far)
| Value | What our evidence shows | What it does *not* show yet |
|---|---|---|
| Repeatable decisions | Same image → same score/verdict (API = research code, tested); versioned model + thresholds | Stability across cameras, lighting, shifts |
| Fewer missed defects at a known cost | Threshold set from an explicit cost ratio (missed defect = 5× false reject); REFER band for uncertain boards | The true cost ratio of a real customer |
| Faster review of routine boards | 54 ms (GPU) / 127 ms (CPU, Docker) median per full-resolution upload; only REFER/FAIL need a human | Real throughput on a line, with real image transfer |
| Traceability | Every inspection logged: image hash, model version, thresholds, score, verdict, reviewer feedback, downloadable report | Integration with MES / quality systems |
| Security awareness | Bounded digital attacks measured; adversarially trained model; adaptive attack tested | Physical tampering, compromised cameras |

## Business model options
1. **On-premise licence per production line** (annual), including per-product model training. Fits factories that
   cannot send images off-site.
2. **Per-inspection API** for small manufacturers (pay per image), hosted.
3. **Enterprise subscription** with model-update service: new product → pilot images → validated model version,
   with the controlled-rollback workflow we built.

**Chosen: option 1 (on-premise licence per line) plus the validation package below.** Reasons:
- Factories rarely allow images of unreleased boards to leave the site.
- Our test audit shows every new product needs its own model anyway (pcb1 models fail on pcb2–pcb4), so per-product
  validation is real work a customer will pay for.
- The rollback and audit features suit a controlled on-site deployment.

Option 3 is the follow-on offer once a customer has several products; option 2 is not pursued yet (hosted images, uptime and
security obligations).

Every option needs a **per-product, per-camera validation package**: pilot images, a held-out test, a model card
and a signed-off threshold. That package is a sellable service in itself.

## Reality check (why this is not yet a product)
- **Public benchmark ≠ factory.** One board type (VisA pcb1), one fixed camera and pose, ~100 defective images.
  Transfer to other boards fails: on the test audit, pcb1 models reach only AUROC 0.48–0.81 on pcb2–pcb4, while each
  board's own model reaches PR-AUC ≥ 0.955 (`reports/final_test.md`). Every new product needs its own model and validation.
- **Small evidence base.** ~21 defective images per validation/test split; every recall figure has wide intervals.
- **Rights.** VisA is CC BY 4.0 (commercial use with attribution), but the ImageNet-pretrained weights have
  non-commercial terms — needs legal review or a licence-clean backbone (`reports/licenses.md`).
- **Robustness is bounded, one-sided and digital only.** The undefended model is fooled by a 1-grey-level change.
  - The adversarially trained robust_v1 resists attempts to *hide* a defect: 1 of 21 defective validation boards
    reached PASS under an adaptive attack up to ε = 8/255.
  - Attacks can still force false rejects of good boards.
  - About 23% of boards are referred to a human, and clean accuracy drops (PR-AUC 0.998 → 0.78 family mean).
  - Blur makes it reject most good boards (`reports/phase4.md`).

  A customer must choose between attack robustness and clean/corruption performance; we cannot offer both yet.
  Nothing is claimed about physical attacks.
- **Needed before a paid deployment:** customer pilot images, rights clearance, safety/quality review of the REFER
  workflow, production drift monitoring (built in as PSI on scores), and an economic case comparing the cost of
  missed defects and re-checks with the licence price.
