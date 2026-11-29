"""Local ImageNet-1K backbone checkpoints; model construction never downloads."""

from pathlib import Path

import torch
from torch import nn


PRETRAINED_ROOT = Path(__file__).resolve().parents[1] / "Pweight"
IMAGENET_CHECKPOINTS = {
    "deeplabv3plus_r50": "resnet50-0676ba61.pth",
    "segformer_mit_b2": "mit_b2_20220624-66e8bf70.pth",
    "upernet_swin_b": "swin_b-68c6b09e.pth",
    "unetformer_r18": "resnet18-f37072fd.pth",
}


def local_pretrained_path(model_name: str) -> Path:
    path = PRETRAINED_ROOT / IMAGENET_CHECKPOINTS[model_name]
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing local ImageNet-1K checkpoint for {model_name}: {path}. "
            "Place the required official checkpoint in Pweight before training. "
            "Automatic downloads are disabled."
        )
    return path


def load_local_backbone_weights(backbone: nn.Module, model_name: str) -> None:
    """Load the full TorchVision backbone before discarding its classifier."""
    checkpoint = local_pretrained_path(model_name)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    backbone.load_state_dict(state, strict=True)
