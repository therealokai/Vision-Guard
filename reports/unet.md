# BONUS — U-Net defect segmentation (pcb1)

ResNet-18 encoder (ImageNet) + 4-stage skip-connection decoder, 384×384 input, trained on TRAIN masks only (normal images contribute empty masks), BCE (pos_weight 10) + soft Dice on defective images, 40 epochs, flips. Checkpoint chosen on validation pixel AUROC; pixel threshold = max pixel-F1 on validation.

## Pixel-level metrics (validation, 21 defective / 217 images) — kept separate from image-level metrics

| Metric | Mean ± std (3 seeds) | Per seed |
|---|---|---|
| dice_mean_defective | 0.445 ± 0.100 | 0.304, 0.502, 0.528 |
| iou_mean_defective | 0.348 ± 0.088 | 0.225, 0.398, 0.422 |
| pixel_auroc | 0.835 ± 0.069 | 0.841, 0.916, 0.748 |
| pixel_precision | 0.393 ± 0.261 | 0.067, 0.409, 0.705 |
| pixel_recall | 0.505 ± 0.184 | 0.250, 0.678, 0.587 |
| image_auroc_from_max_pixel | 0.788 ± 0.139 | 0.601, 0.934, 0.830 |

Dice / IoU are averaged over defective images at the validation-chosen pixel threshold (optimistic). Pixel AUROC uses every defect pixel and a fixed random sample of 2 M normal pixels (threshold-free). The last row is an *image-level* score (max pixel probability), reported only for comparison with Phase 1.

Training time 305 s per seed, 14.3 M parameters.

![examples](figures/unet_examples.png)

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

