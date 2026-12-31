# VisionGuard AI — robust PCB defect inspection (MSc capstone)

An image of a printed circuit board goes in; a **PASS / FAIL / REFER** decision comes out, with a calibrated
defect score, an approximate heatmap, and an audit record. The model was built in four measured stages
(CNN + transfer learning → GAN augmentation → adversarial attacks → adversarial defense), plus two bonus
stages (U-Net segmentation, RL tile inspection).

| Read this | For |
|---|---|
| [`project-breakdown.md`](project-breakdown.md) | the whole project explained in depth: requirements, every model, every choice and why, diagrams |
| [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md) | the full write-up: hypotheses, results, research question, commercial section, risks |
| [`reports/BUILD_LOG.md`](reports/BUILD_LOG.md) | what was built in each step, why, and what went wrong |
| [`reports/HUMAN_TASKS.md`](reports/HUMAN_TASKS.md) | what the team still has to do by hand |
| [`reports/model_card.md`](reports/model_card.md) | the deployed model: scope, metrics, budgets, failure modes |
| `reports/phase*.md`, `reports/final_test.md` | per-phase evidence and the one-time test-set results |

## 1. Install

Tested on Linux, Python 3.12, NVIDIA RTX 5060 Laptop GPU (8 GB), CUDA 13 build of PyTorch.

```bash
conda create -n okai python=3.12 -y && conda activate okai
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130   # or /cpu
pip install -r requirements.txt
python -m pytest -q tests                      # data-dependent tests skip until step 2 is done
```

## 2. Data (VisA, CC BY 4.0)

```bash
mkdir -p data/raw/VisA && cd data/raw
curl -L -o VisA_20220922.tar https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
sha256sum VisA_20220922.tar   # 2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362
tar -xf VisA_20220922.tar -C VisA pcb1 pcb2 pcb3 pcb4 LICENSE-DATASET && cd ../..
python -m src.data.prepare --subsets pcb1 pcb2 pcb3 pcb4   # inventory + splits (committed in splits/, re-creates them identically)
python -m src.data.cache --subsets pcb1                    # 384x384 cache used for training
```

## 2b. Pre-trained weights (no retraining needed)

All weights are on Hugging Face: https://huggingface.co/TheRealOKAI/visionguard-models (paths mirror this repo).

```bash
python -m src.hf_models download              # deployed models only (~90 MB): enough for the API, dashboard and Docker demo
python -m src.hf_models download --what all   # every trained checkpoint (~4.6 GB): regenerate reports / Step 9 without training
```

The service also downloads a missing deployed model by itself on first start. Every downloaded model must match the SHA-256
recorded in `models/registry/<version>/model.json` (committed in git), or it is refused. Use another repo with `VG_HF_REPO=user/repo`.

## 3. Reproduce the experiments (GPU times on the RTX 5060)

| Step | Command | Time |
|---|---|---|
| Phase 1 baselines | `bash scripts/run_phase1.sh && python -m src.phase1_report` | ~25 min |
| Phase 2 GAN | `python -m src.gan.build --levels 25 50 100 && bash scripts/run_phase2.sh && python -m src.phase2_report` | ~50 min |
| Phase 3 attacks | `python -m src.attacks.run && python -m src.phase3_report` | ~25 min |
| Phase 4 defense | `bash scripts/run_phase4.sh && bash scripts/run_phase4_eval.sh`, then `python -m src.phase4_report select`, `python -m src.defense.evaluate calibrate <run>`, `... adaptive <run>`, `python -m src.phase4_report report --freeze` | ~4 h |
| Bonus U-Net | `python -m src.train_unet --seed {0,1,2}; python -m src.train_unet --report` | ~20 min |
| Bonus RL | `python -m src.rl.tiles cache && python -m src.rl.tiles train && python -m src.rl.tiles score && python -m src.rl.dqn train && python -m src.rl.dqn report` | ~1 h |
| Bonus pcb2–4 | `python -m src.step8 run && python -m src.step8 report` | ~2 h |
| Final test (once!) | `python -m src.step9 run && python -m src.step9 report` | ~30 min |

Every run writes `results/<experiment>/<name>/seed<k>/{config.yaml, metrics.json, val_scores.csv}`;
reports are generated from those files only. Seeds: split 0; training 0, 1, 2.
Frozen models live in `models/registry/<version>/` (read-only, SHA-256 in `model.json`).

**Latency protocol.** Model-only: batch 1, 10 warm-up runs, CUDA-synchronized, bf16 (`src/train.py:time_inference`).
End-to-end: real HTTP uploads of full-resolution JPEGs, 5 warm-up requests excluded, p50/p95 client latency
and throughput with 1 and 4 clients (`python -m src.service.benchmark --url ... --label ...`).

## 4. Run the product

There are two user interfaces over the same API. The **web UI (React) is the default**; the Streamlit dashboard is optional.

| What you want | Command | Open |
|---|---|---|
| **Web UI (default)** | `docker compose up --build` | http://localhost:8080 |
| Streamlit UI only | `docker compose up --build api dashboard` | http://localhost:8501 |
| Both UIs | `docker compose --profile streamlit up --build` | :8080 and :8501 |
| Stop everything | `docker compose --profile streamlit down` | |

The API is always on http://localhost:8000 (interactive docs at `/docs`). The web UI has blue (default), dark and light
themes, a team page, and the same features as the dashboard: upload, verdict, calibrated score on the decision scale,
heatmap, reviewer feedback, report download, history, and monitoring.
In the web UI you can also **pick which model inspects the board** (robust_v1 is the default; the six Phase 1 models are
selectable too), and the **Models** page compares all of them: test accuracy, robustness, size, FLOPs, latency and
training resources. Weights that are not on disk are downloaded from Hugging Face the first time a model is selected.
The API takes `model_version` in `POST /predict`; `GET /models` lists the choices.

**Check the whole demo in a real browser** (after `docker compose up`):
- web UI: `python scripts/e2e_web.py`;
- Streamlit: `python scripts/e2e_dashboard.py` (with the streamlit profile running).

Both tests:
- upload a FAIL, a PASS and a REFER board;
- check that a wrong reviewer token is refused and that feedback is recorded;
- download the report and open every page;
- fail on any server error.

They need `playwright` and Chrome (dev only, not in `requirements.txt`).

Demo reviewer token: `demo-token` (set in `docker-compose.yml`; change it for any real use).

**Without Docker:**

```bash
VG_REVIEWER_TOKENS="alice:secret" uvicorn src.service.api:app --port 8000   # 1. the API
cd web && npm install && npm run dev                                         # 2a. web UI on http://localhost:5173 (needs Node 20+)
VG_API_URL=http://localhost:8000 streamlit run app/dashboard.py              # 2b. or the Streamlit UI on http://localhost:8501
```

**API in one call:**

```bash
curl -X POST localhost:8000/predict -F "file=@board.jpg;type=image/jpeg" -F product=pcb1
# -> {image_id, score, raw_score, verdict, model_version, threshold:{t_low,t_high,raw_threshold,temperature},
#     latency_ms, heatmap (base64 PNG), heatmap_note, uncertainty_note}
```

Other endpoints: `POST /feedback` (header `X-Reviewer-Token`), `GET /history`, `GET /report/{image_id}`
(downloadable HTML), `GET /monitoring`, `GET /health`. Full schemas: `http://localhost:8000/docs`.

**Rollback:** `VG_MODEL_VERSION=baseline_v1 docker compose up -d api` (or set `active_version` in
`configs/service.yaml` and restart). Roll forward with `docker compose up -d api`. The active version is shown by `/health` and stored with every
inspection.

**Measured latency** (100 real uploads of 1404×1070 JPEGs, `results/service/benchmark_*.json`):
Docker CPU p50 127 ms / p95 209 ms, ~7 img/s; local RTX 5060 p50 54 ms / p95 61 ms, ~18 img/s
(both measured while another training job shared the machine). The image sets `OMP_NUM_THREADS=8`;
adjust it to the host's physical cores.

## 5. Scope and limits (short)

Validated only for VisA **pcb1** boards in the VisA camera setup. Robustness claims cover bounded *digital*
L∞ perturbations only — nothing physical. Heatmaps are approximate. See the model card and the risk register
in the final report.

## Attribution and licences

VisA dataset © Amazon, licensed **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/); images were
resized for training. ImageNet-pretrained ResNet weights from torchvision (see `reports/licenses.md` for the
commercial-use caveat). DeepPCB and MVTec AD were not used.
