# GAN quality audit (Phase 2)

Generator: DCGAN (upsample + conv) on 64×64 patches, 4 channels = RGB + defect mask, values in [-1, 1]. Discriminator: spectral norm, DiffAugment (dihedral, translation ≤8 px, brightness/contrast) on real and fake. One GAN per data level, trained ONLY on that level's TRAIN defect patches, 6000 iterations, batch 64, seed 0.

## Automated checks

- **Mask check:** generated mask area between 8 px and 1.5× the largest real patch mask area.
- **Memorization check:** squared-pixel nearest-neighbour distance from each generated patch to all real training patches *including their 8 flips/rotations* (the discriminator saw those). Discard if below the 5th percentile of real-to-real nearest-neighbour distances (between different real patches).
- **Duplicate check (mode collapse):** greedy de-duplication; a sample is dropped if it is closer than the memorization threshold to an already-kept sample.
- **Diversity:** mean pairwise squared-pixel distance inside a set (fake vs real).

| Level | Real defect imgs | Real patches | Generated | Pass mask | Pass memorization | Pass duplicate | Kept | Composited | NN dist fake→real (median) | NN dist real→real (median) | Memorization thr | Diversity fake / real | Align resp. | GAN train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 25% | 14 | 36 | 2000 | 1964 | 2000 | 1294 | 1294 | 28 | 0.231 | 0.202 | 0.063 | 0.438 / 0.491 | 0.44 | 302 |
| 50% | 29 | 67 | 2000 | 1895 | 2000 | 1756 | 1756 | 58 | 0.213 | 0.183 | 0.034 | 0.401 / 0.491 | 0.42 | 231 |
| 100% | 58 | 124 | 2000 | 1980 | 2000 | 1490 | 1490 | 116 | 0.219 | 0.167 | 0.039 | 0.360 / 0.459 | 0.44 | 231 |

No generated patch failed the memorization check at any level: the GAN does not copy training patches (fake→real NN distance is *larger* than real→real). Diversity of fakes is 78–89% of the real patches (see table), and the duplicate check removed 7–34% of the remaining samples as near-identical — evidence of partial mode collapse, handled by de-duplication rather than ignored.

## Compositing

Only generated *mask* pixels are pasted (soft alpha = Gaussian-blurred mask) onto random TRAIN normal boards. Location: a real training-defect centre transferred to the normal board by alignment (phase correlation, trying 0° and 180°, because boards appear in both orientations). The first version pasted at raw coordinates and put most defects on the background cloth (see the build log); alignment fixed this. Median phase-correlation response is reported above.

### 25% level

![loss](../results/phase2/gan_L25/loss_curves.png)

![grid](../results/phase2/gan_L25/grid.png)

![composites](../results/phase2/gan_L25/composites.png)

### 50% level

![loss](../results/phase2/gan_L50/loss_curves.png)

![grid](../results/phase2/gan_L50/grid.png)

![composites](../results/phase2/gan_L50/composites.png)

### 100% level

![loss](../results/phase2/gan_L100/loss_curves.png)

![grid](../results/phase2/gan_L100/grid.png)

![composites](../results/phase2/gan_L100/composites.png)

## Visual review

**Reviewer:** first pass by an AI coding assistant, from the sample grids and composite panels
above, written **before** any G0/G1/G2 detector result was available. **A team member must confirm or
correct this review** (brief: "human and automated quality checks"); record your name and changes here.

**Audit loop before the final sets (all done before any detector was trained on synthetic data):**
1. *Version 1* (transposed-convolution generator, raw-coordinate compositing) was rejected:
   checkerboard artifacts, a few repeated layouts (e.g. 100% grid #3/#8/#9/#13 nearly identical), and most
   composited defects landed on the background cloth next to the board (boards appear at 0° and 180°).
2. *Version 2* (final): upsample + conv generator, duplicate filter, alignment-based compositing.
   The final sets in `data/synth/` were frozen when the detector sweep started.

### Per-sample decisions (generated samples #0–#47 of each grid)

Automated DROP marks come from the mask / memorization / duplicate checks. Visual categories:

| Level | Looks like a real defect family (accept) | Plausible but degraded (accept, noted) | Artifact-dominated (would reject) |
|---|---|---|---|
| 25% | large transducer blobs #4 #10 #12 #24 #30 #39 #46; curved board scratches #1 #11 #33 #45; pin streaks #9 #14 #16 #25 | #0 #2 #3 #5 #6 #8 #15 #17–#23 #28 #29 #31 #32 #35–#37 #40–#42 #44 (horizontal streak texture) | #7 #34 #43 (mostly streak texture, weak defect) |
| 50% | transducer blobs #6 #16 #20 #24 #38 #44; scratches #19 #21 #25 #29 #33 #35 #37 #40; bent-pin strokes #3 #17 #30 #31 | #0 #1 #2 #4 #8–#15 #18 #22 #23 #26 #27 #28 #34 #36 #43 #46 #47 | #12 #32 #41 #45 (washed-out blobs, unclear structure) |
| 100% | bent-pin strokes #3 #5 #13 #35 #47; transducer-edge blobs #9 #23 #28 #40 #46; solder blobs #24 #30 | #0–#2 #4 #6–#8 #10–#12 #14 #15 #17–#20 #22 #25–#27 #29 #31 #33 #36 #38 #39 #41–#44 | none clearly |

Visual "would reject" samples (≈ 7 of 144 inspected) were **not** removed from the training pool: removal
was only automated (scales to 2000 samples) and the visual pass could cover only 48 per level. This is a
known gap, stated rather than hidden.

### Known weaknesses of the final synthetic sets

1. **Patch–location mismatch.** The generated patch and the paste location are sampled independently, so a
   transducer-sized defect can be pasted onto a small solder spot (25% and 50% composite panel 1). A
   class-conditional GAN (patch type ↔ location) would fix this; out of scope for this iteration.
2. **Horizontal streak texture** in many generated patches (more at 25%, fewest training patches).
3. **Small and faint composites:** only mask pixels are pasted, and many generated masks are small.
4. **Blurrier than real patches** at 64×64 — typical for a DCGAN trained on 36–124 patches.
5. **What is good:** no memorization at any level; defect families present in the training patches
   (bent pins, scratches, transducer and solder defects) are all reproduced; composites land on plausible
   regions most of the time after alignment.

These weaknesses are the main candidates for explaining the Phase 2 result, whichever way it goes.

### Second pass (AI assistant, high resolution, 2026-12-26)

The original grids are saved at 75 dpi (about 90 px per sample), which is too small to judge texture and masks. The same 48
samples were re-rendered at full patch resolution, each shown plain and with its mask next to the real patches
(`python -m src.gan.review_sheets` → `results/phase2/gan_L{25,50,100}/review_*.png`). The second pass was done after the
Phase 2 and Step 9 results were known, so it cannot have influenced them. It is still an AI review: the human sign-off below
is required.

**Would reject (artifact-dominated: no visible defect under the mask, or mask on a faint smear).** The automated checks
kept all of these samples.

| Level | Reject | Count | Change from the first pass |
|---|---|---|---|
| 25% | #7 #17 #34 #40 #43 #45 | 6 / 48 | adds #17 #40 #45; **#45 was wrongly listed as a scratch** (it is a faint grey streak) |
| 50% | #12 #32 #41 #45 | 4 / 48 | same |
| 100% | #2 #7 #17 #27 #31 #44 | 6 / 48 | first pass said "none clearly" |

**Good samples** (look like a real defect family, mask on the defect):
- **25%:** sensor rings #12 #24 #30 #39 #46; board scratches #1 #11 #33; pin blobs #9 #18; solder blobs #15 #41.
- **50%:** sensor rings #6 #16 #20 #24 #38 #44; white sensor discs #1 #4 #10 #43; bent pins #2 #3 #8 #9 #17 #22 #23 #30 #31;
  board scratches #19 #21 #25 #28 #29 #33 #35 #37 #40; dark spot on a pin #46.
- **100%:** sensor rings #9 #23 #28 #38 #46; solder blobs #12 #14 #24 #26 #30; bent tips #29 #39 #47.

Everything else is "plausible but degraded".

**New findings:**
1. **Rotated defects.** Many generated pins and bent tips lie horizontally (25%: #14 #16 #19–#22 #26 #28; 100%: #3 #5 #8
   #13 #15 #35), but every real pin is vertical. The likely cause is that the discriminator's DiffAugment included the 8
   flips and rotations, so the generator learned rotated defects as real. A pasted horizontal pin defect on a vertical
   header is not physically plausible.
2. **Masks on undamaged pins (100%).** In #3 #5 #8 #13 #15 #35, a second mask runs along a straight horizontal pin, and the
   background has strong horizontal smearing. The first pass accepted #3 #5 #13 #35 as bent pins; they are degraded.
3. **50% is the best level.** It is sharper, keeps the real orientation and has the clearest scratches. 25% is streaky
   (few training patches); 100% is smeared. Quality does not increase with data here.
4. **Composites** (`composites.png`, 8 panels per level). About 3 of 24 panels place the defect on the grey cloth beside the
   board (50% panel 5, 100% panels 1–2). Dark-ringed sensor patches are pasted between the two sensors, where no
   sensor exists (25% panel 1, 50% panel 1). Many pasted defects are a few pixels at board scale, so those images are close to
   "normal board labelled defective".

**What this means for the results.**
- About 8–12% of kept samples are artifact-dominated, a type–location mismatch is common, and some composites are nearly
  invisible. Together these add label noise to the G2 training sets.
- This is consistent with H2 being falsified (GAN data did not improve clean accuracy).
- The robustness benefit of P4+GAN was obtained *despite* these defects.
- **By the rule written above** (rebuild if more than about 5 of 48 are rejected at a level), 25% and 100% are one sample
  over the line on this AI pass.
- If the human review confirms this, the stricter rebuild must be run and reported as a **validation-only sensitivity
  analysis**. The test set was used once in Step 9 and cannot be used again.

### Human review and sign-off (to be filled in by the team)

**How to review (about 20 minutes).** For each level (25, 50, 100), open the high-resolution sheets in
`results/phase2/gan_L<level>/`:
- `review_real.png`: real defect patches, for reference;
- `review_gen_0.png` and `review_gen_1.png`: generated samples #0–#47, each shown plain and with its yellow mask.

The small `grid.png` shows the same samples at low resolution.
For each generated sample, ask: *"Would a quality engineer believe this is a real defect on this board?"*

| Category | Meaning |
|---|---|
| **Accept** | It looks like one of the real defect families (bent pin, scratch, blob on the transducer, solder blob), and the yellow mask covers the defect. |
| **Degraded** | It is clearly a defect, but blurry or has horizontal streaks. |
| **Reject** | It is mostly texture or noise, has no clear defect, or the mask does not match what you see. |

Then open `composites.png` in the same folders. Each panel shows a real normal board with a generated defect pasted in.
Check that the defect lands **on the board**, not on the grey cloth, and is visible.

**What to send back.** Only the disagreements. For example: "25%: #7 should be Accept; #20 should be Reject".
- **If fewer than about 10% are rejected per level** (about 5 of 48), the synthetic sets stand and nothing is rerun.
- **If more are rejected,** the synthetic sets are rebuilt with a stricter filter and the 9 G2 runs and the P4+GAN runs are
  redone. Those results are then reported as a sensitivity analysis next to the originals, not as a replacement.

| Level | Samples you would move (from → to) | Composites OK? (yes / which panels not) | Reviewer, date |
|---|---|---|---|
| 25% | | | |
| 50% | | | |
| 100% | | | |

**Sign-off:** "I reviewed the three grids and composites; the table above is our final decision." Name: ____ Date: ____

### Outcome (2026-12-26)
**Second independent AI review.** An independent AI tool received only the images and a written prompt. It agreed with 15 of
our 16 rejects. It added rejects that were mostly already removed by the automated filter; its new rejects among kept samples
are 50% #18 and 100% #33. It also judged 15 of 24 composites implausible. At 100%, both reviews reject more than 5 of 48 kept
samples, so the pre-set rule applied.

**Rule applied.** The synthetic sets were rebuilt (strict GANs without rotation augmentation, a visibility filter, matched
placement), and the affected models were retrained as a validation-only sensitivity analysis (`reports/sens_gan.md`):
- the rotation artifact is gone;
- clean conclusions are unchanged;
- the robustness effect is kept but fragile.

**Human sign-off.** The team could not do the visual check themselves. Two independent AI reviews replace it, and this is
disclosed as a deviation from the brief.

