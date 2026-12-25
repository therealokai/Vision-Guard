"""End-to-end latency / throughput of a running API (local uvicorn or docker), real HTTP, real JPEG uploads.

python -m src.service.benchmark --url http://localhost:8000 --n 100 --label local_gpu
-> results/service/benchmark_<label>.json
Protocol: N validation images (full resolution JPEG), 5 warm-up requests excluded; latency = client-side wall
time per request (upload + decode + preprocess + model + Grad-CAM + audit write + response);
throughput = sequential and with 4 concurrent clients.
"""
import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from src.data.cache import VISA
from src.utils import ROOT


def one(url, data, product="pcb1"):
    t = time.perf_counter()
    r = requests.post(f"{url}/predict", files={"file": ("b.jpg", data, "image/jpeg")},
                      data={"product": product, "image_id": f"bench-{uuid.uuid4().hex}"}, timeout=120)
    r.raise_for_status()
    return (time.perf_counter() - t) * 1000, r.json()["latency_ms"]


def main(url, n, label):
    ids = (ROOT / "splits/pcb1_val.txt").read_text().split()[:n]
    blobs = [open(VISA / i, "rb").read() for i in ids]
    for b in blobs[:5]:
        one(url, b)
    lat = [one(url, b) for b in blobs]
    client = np.array([a for a, _ in lat]); server = np.array([b for _, b in lat])
    t = time.perf_counter()
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda b: one(url, b), blobs))
    conc = len(blobs) / (time.perf_counter() - t)
    res = {"label": label, "url": url, "n": len(blobs), "image_size": "1404x1070 JPEG", "model_version": requests.get(f"{url}/health").json()["model_version"],
           "client_latency_ms_p50": float(np.median(client)), "client_latency_ms_p95": float(np.percentile(client, 95)),
           "server_latency_ms_p50": float(np.median(server)), "server_latency_ms_p95": float(np.percentile(server, 95)),
           "throughput_sequential_img_s": float(1000 / client.mean()), "throughput_4_clients_img_s": float(conc)}
    out = ROOT / f"results/service/benchmark_{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--label", default="local")
    a = ap.parse_args()
    main(a.url, a.n, a.label)
