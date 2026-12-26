---
license: other
tags: [pcb, defect-detection, visa, adversarial-robustness]
---
# VisionGuard AI — model weights

Weights for https://github.com/therealokai/Vision-Guard (PCB defect inspection, VisA pcb1). Paths mirror the code repository. Use `python -m src.hf_models download` from the code repo.

* `models/registry/robust_v1` — deployed model (adversarially trained ResNet-18 + GAN data)
* `models/registry/baseline_v1` — rollback model (undefended ResNet-18)
* `results/**/model.pt` — every trained run (3 seeds per experiment)

Trained on the VisA dataset (© Amazon, CC BY 4.0). Backbone initialised from torchvision ImageNet weights (see `reports/licenses.md` in the code repo for the commercial-use caveat). Validated for VisA pcb1 only.
