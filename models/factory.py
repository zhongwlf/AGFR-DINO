"""Model registry shared by training, testing, and inference.

All registered models accept normalized RGB tensors and return one full-resolution
tensor of raw logits.  Keeping that contract here prevents model-specific loss or
post-processing differences from leaking into the benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from torch import nn

from .deeplabv3plus import build_deeplabv3plus_r50
from .segformer import build_segformer_b2
from .unetformer import build_unetformer_r18
from .upernet_swin import build_upernet_swin_b


@dataclass(frozen=True)
class ModelSpec:
    display_name: str
    base_lr: float
    default_batch_per_device: int
    pretraining: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "deeplabv3plus_r50": ModelSpec(
        "DeepLabV3+ R50", 1e-4, 4, "ImageNet-1K (TorchVision ResNet50 V1)"
    ),
    "segformer_mit_b2": ModelSpec(
        "SegFormer MiT-B2", 6e-5, 4, "ImageNet-1K (official MiT-B2 checkpoint)"
    ),
    "upernet_swin_b": ModelSpec(
        "UPerNet Swin-B", 6e-5, 4, "ImageNet-1K (TorchVision Swin-B V1)"
    ),
    "unetformer_r18": ModelSpec(
        "UNetFormer R18", 1e-4, 4, "ImageNet-1K (TorchVision ResNet18 V1)"
    ),
    "sam2msnet": ModelSpec(
        "SAM2MSNet Hiera-L", 1e-4, 1, "SAM2 Hiera-L foundation checkpoint"
    ),
    "sffnet": ModelSpec(
        "SFFNet ConvNeXt-Tiny", 6e-5, 1, "timm ConvNeXt-Tiny, ImageNet-12K -> 1K"
    ),
}
MODEL_NAMES: tuple[str, ...] = tuple(MODEL_SPECS)

_ALIASES = {
    "deeplab": "deeplabv3plus_r50",
    "deeplabv3+": "deeplabv3plus_r50",
    "deeplabv3plus": "deeplabv3plus_r50",
    "deeplabv3plus_r50": "deeplabv3plus_r50",
    "segformer": "segformer_mit_b2",
    "segformer_b2": "segformer_mit_b2",
    "segformer_mit_b2": "segformer_mit_b2",
    "upernet": "upernet_swin_b",
    "upernet_swin_b": "upernet_swin_b",
    "unetformer": "unetformer_r18",
    "unetformer_r18": "unetformer_r18",
    "sam2msnet": "sam2msnet",
    "sam2_msnet": "sam2msnet",
    "sffnet": "sffnet",
}


def canonical_model_name(name: str) -> str:
    """Normalize a user-facing model alias and reject silent fallbacks."""

    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return _ALIASES[key]
    except KeyError as exc:
        choices = ", ".join(MODEL_NAMES)
        raise ValueError(f"Unknown model {name!r}. Choose one of: {choices}") from exc


def build_model(
    name: str,
    *,
    num_classes: int = 11,
    pretrained: bool = True,
    sam2_checkpoint: str | Path | None = None,
    segformer_checkpoint: str | Path | None = None,
    **model_kwargs: Any,
) -> nn.Module:
    """Build one benchmark model with a common output contract.

    ``pretrained=False`` is used when restoring a complete benchmark checkpoint,
    avoiding a redundant backbone checkpoint read before ``load_state_dict``.
    Pretrained baselines read their ImageNet weights from the project Pweight
    directory; they never fall back to network downloads.
    """

    canonical = canonical_model_name(name)
    # Keep optional timm/wavelet imports out of the original five model paths.
    if canonical == "sffnet":
        from .SFFNet import build_sffnet

        return build_sffnet(num_classes=num_classes, pretrained=pretrained, **model_kwargs)
    builders: dict[str, Callable[..., nn.Module]] = {
        "deeplabv3plus_r50": build_deeplabv3plus_r50,
        "segformer_mit_b2": build_segformer_b2,
        "upernet_swin_b": build_upernet_swin_b,
        "unetformer_r18": build_unetformer_r18,
    }
    if canonical == "sam2msnet":
        from SAM2MSnet import SAM2MSNet

        checkpoint = Path(sam2_checkpoint).resolve() if sam2_checkpoint else None
        if pretrained and (checkpoint is None or not checkpoint.is_file()):
            raise FileNotFoundError(
                "SAM2MSNet pretraining requires the local SAM2 Hiera-L checkpoint. "
                f"Configured path: {checkpoint}"
            )
        return SAM2MSNet(
            checkpoint_path=checkpoint if pretrained else None,
            num_classes=num_classes,
            build_device="cpu",
            require_pretrained=pretrained,
            **model_kwargs,
        )

    model_pretrained: bool | str | Path = pretrained
    if canonical == "segformer_mit_b2" and pretrained and segformer_checkpoint:
        checkpoint = Path(segformer_checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"MiT-B2 checkpoint does not exist: {checkpoint}")
        model_pretrained = checkpoint
    return builders[canonical](
        num_classes=num_classes,
        pretrained=model_pretrained,
        **model_kwargs,
    )
