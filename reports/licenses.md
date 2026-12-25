# License audit

Audited 2026-12-25. Library licenses read from installed package metadata (`importlib.metadata`).

## Data

| Resource | License | Commercial use | Used in product? | Obligations |
|---|---|---|---|---|
| VisA (pcb1–pcb4) | CC BY 4.0 | Yes, with attribution | **Yes** | Attribution + license link + note of changes (see `reports/provenance.md`) |
| DeepPCB | README: research only (repo code MIT does not override this) | No | **No** — not downloaded | — |
| MVTec AD | CC BY-NC-SA 4.0 | No | **No** — not downloaded | — |

## Pretrained weights

| Weights | Code license | Training-data terms | Risk | Decision |
|---|---|---|---|---|
| torchvision ResNet-18 / ResNet-50 `IMAGENET1K_V1` | BSD-3-Clause (torchvision) | ImageNet terms of access are for non-commercial research/education | **Open legal question** for a commercial product: weights are derived from ImageNet | Allowed for this academic prototype. Before any sale: legal review, or ship the from-scratch CNN (Model A) / weights trained on licensed data. Recorded in the risk register and model card. |

## Libraries (as installed in `okai`)

| Package | Version | License | Commercial OK |
|---|---|---|---|
| torch | 2.11.0+cu130 | BSD-3-Clause | Yes |
| torchvision | 0.26.0+cu130 | BSD-3-Clause | Yes |
| numpy | 2.3.5 | BSD-3-Clause | Yes |
| pandas | 3.0.3 | BSD-3-Clause | Yes |
| pillow | 12.3.0 | MIT-CMU | Yes |
| opencv-python-headless | 5.0.0.93 | Apache-2.0 | Yes |
| matplotlib | 3.11.0 | Matplotlib License (PSF-based) | Yes |
| scikit-learn | 1.9.0 | BSD-3-Clause | Yes |
| PyYAML | 6.0.3 | MIT | Yes |
| fastapi | 0.136.3 | MIT | Yes |
| uvicorn | 0.50.0 | BSD-3-Clause | Yes |
| python-multipart | 0.0.32 | Apache-2.0 | Yes |
| streamlit | 1.58.0 | Apache-2.0 | Yes |
| pytest | 9.2.0 | MIT (dev only) | Yes |

CUDA runtime libraries (NVIDIA, pulled in by torch) are under the NVIDIA EULA. Redistribution in a
Docker image is allowed for the runtime components; re-check if the image is distributed commercially.
