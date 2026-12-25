## Conclusion

No hypothesis was pre-registered for this bonus; it is reported as an exploratory result.

- **It localises some defect types, unreliably.** Mean Dice on defective validation boards is 0.45 ± 0.10 and pixel
  AUROC 0.84 ± 0.07, with large seed-to-seed spread (Dice 0.30 / 0.50 / 0.53; pixel precision 0.07 / 0.41 / 0.70).
  Three seeds and 21 defective validation images are not enough to call one seed "the" result.
- **What the example figure shows (seed 0, the weakest seed):** compact defects (extra solder / blobs near the pins)
  are found; thin, elongated defects (bent pins) are mostly missed; and the network fires on a fixed structure near the
  top of the board on every image — a systematic false positive that explains seed 0's pixel precision of 0.07.
- **It is not a better detector.** As an image-level score (max pixel), it reaches AUROC 0.79 ± 0.14, far below the
  Phase 1 classifier (PR-AUC 0.998). Segmentation and detection are kept separate.
- **Product use.** The service keeps Grad-CAM (labelled "approximate") and does not ship the U-Net mask: a mask that is
  wrong on some seeds and blind to bent pins would look more authoritative than it is. A U-Net mask could replace
  Grad-CAM only after more defective training masks and a per-defect-type localisation check.
- Dice/IoU use a pixel threshold chosen on validation, so they are optimistic; the test-set numbers (Step 9) use that
  frozen threshold.
