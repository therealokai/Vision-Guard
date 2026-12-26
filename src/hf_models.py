"""Model weights on the Hugging Face Hub, so nobody has to retrain.

The HF repo mirrors this project's paths (models/registry/..., results/.../model.pt), so a download drops every file
exactly where the code expects it. The repo id comes from VG_HF_REPO or `hf_repo` in configs/service.yaml.

  python -m src.hf_models download                     # deployed models only (models/registry/*, ~90 MB) -> run the demo
  python -m src.hf_models download --what all          # + every trained checkpoint (~4.6 GB) -> Step 9 / reports without retraining
  python -m src.hf_models upload --repo USER/visionguard-models   # maintainers only, after `hf auth login`
"""
import argparse
import hashlib
import os
from pathlib import Path

from src.utils import ROOT, load_config

PATTERNS = {"registry": ["models/registry/**"],
            "all": ["models/registry/**", "models/gan/**", "results/**/*.pt", "results/**/*.pkl"]}


def repo_id(repo=None):
    r = repo or os.environ.get("VG_HF_REPO") or load_config(ROOT / "configs/service.yaml").get("hf_repo")
    if not r:
        raise SystemExit("No Hugging Face repo set: pass --repo, set VG_HF_REPO, or set hf_repo in configs/service.yaml")
    return r


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ensure(path: Path, expected_sha256: str | None = None) -> Path:
    """Return path; download it from the HF repo first if it is missing. Refuses weights whose hash differs from git."""
    if not path.exists():
        from huggingface_hub import hf_hub_download
        rel = path.resolve().relative_to(ROOT).as_posix()
        print(f"{rel} not found locally: downloading from Hugging Face ({repo_id()})", flush=True)
        hf_hub_download(repo_id(), rel, local_dir=ROOT)
    if expected_sha256 and sha256(path) != expected_sha256:
        raise RuntimeError(f"{path} SHA-256 does not match the model card committed in git: refusing to load it")
    return path


def download(what="registry", repo=None):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id(repo), allow_patterns=PATTERNS[what], local_dir=ROOT)
    print(f"downloaded '{what}' from {repo_id(repo)} into {ROOT}")


def upload(repo, private=False):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    readme = ROOT / "results/hf_README.md"
    readme.write_text(
        "---\nlicense: other\ntags: [pcb, defect-detection, visa, adversarial-robustness]\n---\n"
        "# VisionGuard AI — model weights\n\nWeights for https://github.com/therealokai/Vision-Guard (PCB defect inspection, "
        "VisA pcb1). Paths mirror the code repository. Use `python -m src.hf_models download` from the code repo.\n\n"
        "* `models/registry/robust_v1` — deployed model (adversarially trained ResNet-18 + GAN data)\n"
        "* `models/registry/baseline_v1` — rollback model (undefended ResNet-18)\n"
        "* `results/**/model.pt` — every trained run (3 seeds per experiment)\n\n"
        "Trained on the VisA dataset (© Amazon, CC BY 4.0). Backbone initialised from torchvision ImageNet weights "
        "(see `reports/licenses.md` in the code repo for the commercial-use caveat). Validated for VisA pcb1 only.\n")
    api.upload_file(path_or_fileobj=str(readme), path_in_repo="README.md", repo_id=repo)
    api.upload_large_folder(repo_id=repo, repo_type="model", folder_path=str(ROOT), allow_patterns=PATTERNS["all"])
    print(f"uploaded to https://huggingface.co/{repo}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "upload"])
    ap.add_argument("--what", choices=list(PATTERNS), default="registry")
    ap.add_argument("--repo")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    download(a.what, a.repo) if a.cmd == "download" else upload(repo_id(a.repo), a.private)
