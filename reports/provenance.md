# Data provenance

| Field | Value |
|---|---|
| Dataset | VisA (Visual Anomaly), Zou et al., "SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation", ECCV 2022 |
| Source URL | https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar (listed on the AWS Open Data Registry) |
| Archive size | 1,929,840,640 bytes |
| Archive SHA-256 | `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362` |
| Downloaded | 2026-12-25 |
| License | CC BY 4.0 (`LICENSE-DATASET` in the archive, SHA-256 `9e5f1b3c…f0f90cd94`) |
| Subsets extracted | pcb1, pcb2, pcb3, pcb4 (other 8 VisA categories not used) |
| Location | `data/raw/VisA/` (git-ignored; re-create with the URL above + `tar -xf … pcb1 pcb2 pcb3 pcb4 LICENSE-DATASET`) |
| Labels used | `image_anno.csv` per subset: image path, label (`normal` or comma-separated defect types), mask path |
| Native resolution | pcb1/pcb2 1404x1070, pcb3 1562x960, pcb4 1358x1104 (RGB JPEG); masks PNG, same size |
| Official VisA splits | Not used; we make our own stratified 60/20/20 split (below) because the brief requires a train/val/untouched-test protocol |

## Processing steps

1. `python -m src.data.prepare --subsets pcb1 pcb2 pcb3 pcb4`
   - full decode of every image and mask; anomaly masks must be non-empty and match image size
     → 0 corrupt files removed (see `reports/data_inventory.md`);
   - near-duplicate linking (capture order + thumbnail similarity), group-level stratified split,
     split seed **0**, fractions 0.6 / 0.2 / 0.2;
   - nested data-scarcity subsets of TRAIN defects: 25% / 50% / 100%.
2. Outputs: `data/index_<subset>.csv`, `splits/<subset>_{train,val,test}.txt`,
   `splits/<subset>_train_defect_{25,50,100}.txt`.
3. Model preprocessing (resize, normalization) is defined in Step 2 in `configs/preprocess.yaml`
   and recorded here when fixed.

## Seeds

| Use | Seed |
|---|---|
| Train/val/test split + scarcity subsets | 0 (`SPLIT_SEED` in `src/data/prepare.py`) |
| Model training (every comparison) | 0, 1, 2 |

## Environment

Python 3.12.13 (conda env `okai`), torch 2.11.0+cu130, NVIDIA RTX 5060 Laptop GPU (8 GB), 15 GB RAM, Linux.
Exact package versions: `requirements.txt`.

## Attribution (required by CC BY 4.0)

"VisA" dataset by Amazon (Zou, Jeong, Pemula, Zhang, Dabeer), licensed under CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/. Images were resized/normalized for model training;
no other changes. This attribution must appear in the README, the dashboard "About" page and the report.
