import json

import pytest

from src.hf_models import ensure, sha256
from src.utils import ROOT


def test_registry_weights_match_card_hash():
    d = ROOT / "models/registry/robust_v1"
    card = json.loads((d / "model.json").read_text())
    assert ensure(d / "model.pt", card["sha256_model"]) == d / "model.pt"


def test_tampered_weights_are_refused(tmp_path):
    f = tmp_path / "model.pt"; f.write_bytes(b"not the real weights")
    with pytest.raises(RuntimeError, match="does not match"):
        ensure(f, "0" * 64)
    assert ensure(f, sha256(f)) == f
