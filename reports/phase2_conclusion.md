## Conclusion

**H2 is falsified.** At 25% of the training defects (14 images), adding audited GAN defects (G2) does not
beat ordinary augmentation (G1): ΔPR-AUC = +0.011 ± 0.041, and the sign changes between seeds
(−0.033, +0.065, 0.000). Against no augmentation (G0), G2 is *worse* in all three seeds
(−0.027 ± 0.004). At 50% and 100% there is no measurable difference either way (all paired differences
within ±0.02), which matches the predicted ceiling at 100%.

**Ordinary augmentation does not help either** (not predicted). G1 is below G0 at 25% (−0.038 ± 0.043) and
slightly but consistently below at 100% (−0.011 ± 0.002, all seeds negative). Proposed explanation, *not
tested*: VisA pcb1 is captured with a fixed camera, pose and lighting, and validation shares those
conditions, so invariance to brightness, contrast and shifts buys nothing; meanwhile the shift is
implemented with `torch.roll`, which wraps pixels around the border and creates artificial edges. A clean
test would be an ablation of each transform (future work).

**Per defect type (very small counts — hypothesis only).** At 25%, recall on *missing* components drops
from 12/12 (G0) to 9/12 (G1) to 7/12 (G2), while bent / melt / scratch stay at 100%. A missing component is
an *absence*; the GAN generates *additive* defects (blobs, strokes, bent pins), so synthetic data may push
the detector toward "something was added" cues. G0 misses half the multi-defect images at 25% and 50%
(3/6), which G1 and G2 catch (6/6) — the only per-type gain from augmentation.

**Why the GAN probably did not help** (linked to the audit, `gan_quality_audit.md`): patch type and paste
location are sampled independently; many patches carry a streak texture; composites are small and faint;
and the real detector is already strong even with 14 defects (G0 PR-AUC 0.952), so there is little room.

**Decision.** By the selection rule on validation, the best detector is **G0 at 100%** (no augmentation),
equal to baseline_v1 within noise. **GAN augmentation is not adopted for the product**, as the brief
requires when it does not improve real-data performance. G2 at 100% (`results/phase2/G2_L100`) is kept as
the "GAN-augmented CNN (P2)" for Phase 3 and Phase 4, because the research question also asks whether GAN
augmentation changes *adversarial robustness* — that part is still open.

**Cost.** One GAN per level: 4–5 min training + ~1 min audit/compositing on the RTX 5060; detector training
time is matched across arms by design.

**Limitations.** One GAN seed per level; synthetic:real ratio fixed at 2:1 (pre-registered, not tuned);
visual review by the AI assistant pending human confirmation; ~4 validation images per defect type.
