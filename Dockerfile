# VisionGuard AI — one CPU image for both the API and the dashboard.
FROM python:3.12-slim
# OMP_NUM_THREADS: torch defaults to every logical core; oversubscription made CPU inference ~25x slower (measured)
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=8
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# CPU build of the pinned torch/torchvision (same versions as requirements.txt), then the rest
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu \
 && grep -vE "^(torch|torchvision)==" requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt
COPY src/ src/
COPY app/ app/
COPY configs/ configs/
COPY models/registry/ models/registry/
# validation scores of the registered models (drift reference for /monitoring)
COPY results/phase1/r18_full/seed2/val_scores.csv results/phase1/r18_full/seed2/val_scores.csv
COPY results/phase4/P4_GAN/seed2/val_scores.csv results/phase4/P4_GAN/seed2/val_scores.csv
RUN useradd -m vg && mkdir -p results/service && chown -R vg results/service
USER vg
EXPOSE 8000 8501
CMD ["uvicorn", "src.service.api:app", "--host", "0.0.0.0", "--port", "8000"]
