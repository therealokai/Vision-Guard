"""Drive every dashboard page against a real running API (started here on a free port, baseline_v1, temp DB)."""
import os
import socket
import subprocess
import sys
import tempfile
import time

import pytest
import requests

from src.data.cache import VISA, cache_paths
from src.utils import ROOT

pytestmark = pytest.mark.skipif(not cache_paths("pcb1")[0].exists(), reason="needs data cache")


@pytest.fixture(scope="module")
def api_url():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = {**os.environ, "VG_MODEL_VERSION": "baseline_v1", "VG_DB_PATH": os.path.join(tempfile.mkdtemp(), "a.db"),
           "VG_REVIEWER_TOKENS": "alice:tok"}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.service.api:app", "--port", str(port)], cwd=ROOT, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            requests.get(url + "/health", timeout=1); break
        except requests.ConnectionError:
            time.sleep(0.5)
    img = (ROOT / "splits/pcb1_val.txt").read_text().split()[0]
    requests.post(url + "/predict", files={"file": ("a.jpg", open(VISA / img, "rb").read(), "image/jpeg")},
                  data={"product": "pcb1", "image_id": "dash1"}).raise_for_status()
    yield url
    p.terminate(); p.wait()


@pytest.mark.parametrize("page", ["Inspect", "History", "Monitoring", "About"])
def test_dashboard_pages_render(api_url, page, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("VG_API_URL", api_url)
    at = AppTest.from_file(str(ROOT / "app/dashboard.py"), default_timeout=60).run()
    assert not at.exception
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    if page == "History":
        assert len(at.dataframe) == 1
    if page == "Monitoring":
        assert any(m.label == "Inspections" for m in at.metric)
