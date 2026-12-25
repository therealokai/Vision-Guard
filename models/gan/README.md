# Phase 2 GAN checkpoints (training assets only — never used at inference)

One DCGAN per data level (`pcb1_L25`, `pcb1_L50`, `pcb1_L100`), trained only on that level's TRAIN defect
patches. Generator and discriminator saved separately. Architecture: `src/gan/dcgan.py`; pipeline and audit:
`src/gan/build.py`; report: `reports/gan_quality_audit.md`. Provenance: VisA pcb1 (CC BY 4.0), split seed 0,
GAN seed 0, 6000 iterations. Result: synthetic defects did not improve real-data performance
(`reports/phase2.md`), so they are not used in the product.
