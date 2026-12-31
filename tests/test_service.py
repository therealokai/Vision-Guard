"""Product tests: API output == research-code output for the same images; validation; audit; reviewer auth."""
import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.cache import VISA, cache_paths
from src.utils import ROOT

pytestmark = pytest.mark.skipif(not cache_paths("pcb1")[0].exists(), reason="needs data cache")
os.environ["VG_MODEL_VERSION"] = "baseline_v1"
os.environ["VG_DB_PATH"] = os.path.join(tempfile.mkdtemp(), "audit.db")
os.environ["VG_REVIEWER_TOKENS"] = "alice:secret-a"

from fastapi.testclient import TestClient  # noqa: E402
from src.service import api  # noqa: E402
from src.models.detector import CNNDetector  # noqa: E402

client = TestClient(api.app)
VAL = pd.read_csv(ROOT / "models/registry/baseline_v1/../../../results/phase1/r18_full/seed2/val_scores.csv")


def post(path, product="pcb1", image_id=None, ctype="image/jpeg"):
    data = open(VISA / path, "rb").read()
    form = {"product": product} | ({"image_id": image_id} if image_id else {})
    return client.post("/predict", files={"file": ("x.jpg", data, ctype)}, data=form)


def test_api_equals_research_path():
    """Same images: API raw score == CNNDetector on the cached training-pipeline tensor (the 'notebook' path)."""
    card = api.MODEL.card
    det = CNNDetector(card["arch"], ROOT / "models/registry/baseline_v1/model.pt", card["threshold"])
    idx = pd.read_csv(ROOT / "data/index_pcb1.csv")
    X = np.load(cache_paths("pcb1")[0], mmap_mode="r")
    picks = pd.concat([VAL[VAL.y == 1].head(3), VAL[VAL.y == 0].head(3)])
    for i, img in enumerate(picks.image):
        r = post(img, image_id=f"eq{i}").json()
        row = int(np.where(idx.image == img)[0][0])
        ref = float(det.score(torch.from_numpy(np.array(X[row])).permute(2, 0, 1)[None].float() / 255)[0])
        assert abs(r["raw_score"] - ref) < 1e-5
        assert r["verdict"] == ("FAIL" if ref >= card["threshold"] else "PASS")
        assert r["model_version"] == "baseline_v1" and r["heatmap"] and "NOT a defect segmentation" in r["heatmap_note"]


def test_input_validation():
    img = VAL.image[0]
    assert post(img, product="pcb9").status_code == 422
    assert post(img, ctype="application/pdf").status_code == 415
    small = cv2.imencode(".png", np.zeros((100, 100, 3), np.uint8))[1].tobytes()
    assert client.post("/predict", files={"file": ("s.png", small, "image/png")}).status_code == 422
    assert client.post("/predict", files={"file": ("g.png", b"not an image", "image/png")}).status_code == 422
    assert post(img, image_id="dup").status_code == 200 and post(img, image_id="dup").status_code == 409


def test_feedback_history_report_monitoring():
    post(VAL[VAL.y == 1].image.iloc[0], image_id="fb1")
    body = {"image_id": "fb1", "reviewer_verdict": "defective", "note": "confirmed melt"}
    assert client.post("/feedback", json=body, headers={"X-Reviewer-Token": "wrong"}).status_code == 403
    r = client.post("/feedback", json=body, headers={"X-Reviewer-Token": "secret-a"})
    assert r.status_code == 200 and r.json()["reviewer"] == "alice"
    h = client.get("/history").json()
    row = [x for x in h if x["image_id"] == "fb1"][0]
    assert row["reviewer_id"] == "alice" and len(row["image_sha256"]) == 64 and "x.jpg" not in str(h)
    rep = client.get("/report/fb1")
    assert rep.status_code == 200 and "attachment" in rep.headers["content-disposition"] and "confirmed melt" in rep.text
    m = client.get("/monitoring").json()
    assert m["with_feedback"] >= 1 and m["n_inspections"] >= 1


def test_model_info():
    m = client.get("/model").json()
    assert m["version"] == "baseline_v1" and m["products"] == ["pcb1"] and len(m["sha256_model"]) == 64
    assert m["t_low"] <= m["t_high"] and m["raw_threshold"] == api.MODEL.card["threshold"]


def test_model_selection():
    """Every registered model is selectable; the API raw score equals that model's detector on the cached tensor."""
    from src.service import registry
    listed = client.get("/models").json()
    assert listed["active"] == "baseline_v1" and len(listed["models"]) == len(api.VERSIONS) >= 7
    idx = pd.read_csv(ROOT / "data/index_pcb1.csv")
    X = np.load(cache_paths("pcb1")[0], mmap_mode="r")
    img = VAL[VAL.y == 1].image.iloc[0]
    x = torch.from_numpy(np.array(X[int(np.where(idx.image == img)[0][0])])).permute(2, 0, 1)[None].float() / 255
    data = open(VISA / img, "rb").read()
    for m in listed["models"]:
        r = client.post("/predict", files={"file": ("x.jpg", data, "image/jpeg")}, data={"model_version": m["version"]})
        assert r.status_code == 200 and r.json()["model_version"] == m["version"]
        ref = float(registry.load(m["version"]).det.score(x)[0])
        assert abs(r.json()["raw_score"] - ref) < 1e-4, m["version"]
        assert client.get("/model", params={"version": m["version"]}).json()["version"] == m["version"]
    bad = client.post("/predict", files={"file": ("x.jpg", data, "image/jpeg")}, data={"model_version": "../../etc"})
    assert bad.status_code == 422
