# SPDX-License-Identifier: Apache-2.0
"""UPerNet with a Swin-Base backbone and no MMCV runtime dependency.

Upstream references
-------------------
* Swin semantic-segmentation repository:
  https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation
  pinned locally at commit ``87e6f90577435c94f3e92c7db1d36edc234d91f6``.
* The UPerHead/PPM/FPN layout follows ``mmseg/models/decode_heads/uper_head.py``
  in that repository.
* Upstream license: Apache-2.0, preserved verbatim at
  ``upstream_sources/Swin-Transformer-Semantic-Segmentation/LICENSE``.

Adaptation notes
----------------
The original project requires MMCV/MMSegmentation.  This module implements the
same four-level PPM + top-down FPN decoder with ordinary PyTorch layers and uses
TorchVision's Swin-B implementation for the encoder.  ``pretrained=True`` means
exactly ``Swin_B_Weights.IMAGENET1K_V1`` -- it never selects IN22K weights.
The auxiliary MMSeg head is intentionally omitted because the benchmark uses a
single, common CE + Dice objective for every model.  ``forward`` always returns
full-resolution, unnormalised logits (no softmax/sigmoid).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torchvision.models import swin_b

if __package__:
    from .pretrained import load_local_backbone_weights
else:
    from pretrained import load_local_backbone_weights


__all__ = ["UPerNetSwinB", "build_upernet_swin_b"]


class ConvBNReLU(nn.Sequential):
    """Conv2d -> BatchNorm2d -> ReLU used by the original UPer head."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        padding: int = 0,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class PyramidPoolingModule(nn.Module):
    """Pooling pyramid module (PPM) from PSPNet/UPerNet."""

    def __init__(
        self,
        in_channels: int,
        channels: int,
        pool_scales: Sequence[int] = (1, 2, 3, 6),
    ) -> None:
        super().__init__()
        if not pool_scales or any(scale <= 0 for scale in pool_scales):
            raise ValueError("pool_scales must contain positive integers")

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),
                    ConvBNReLU(in_channels, channels, 1),
                )
                for scale in pool_scales
            ]
        )

    def forward(self, x: Tensor) -> list[Tensor]:
        output_size = x.shape[-2:]
        return [
            F.interpolate(
                branch(x), size=output_size, mode="bilinear", align_corners=False
            )
            for branch in self.branches
        ]


class UPerHead(nn.Module):
    """MMCV-free UPerNet decoder for four encoder feature levels."""

    def __init__(
        self,
        in_channels: Sequence[int],
        channels: int,
        num_classes: int,
        pool_scales: Sequence[int] = (1, 2, 3, 6),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError("UPerHead expects exactly four feature levels")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")

        self.psp_modules = PyramidPoolingModule(
            in_channels[-1], channels, pool_scales
        )
        self.psp_bottleneck = ConvBNReLU(
            in_channels[-1] + len(pool_scales) * channels,
            channels,
            3,
            padding=1,
        )

        self.lateral_convs = nn.ModuleList(
            [ConvBNReLU(in_ch, channels, 1) for in_ch in in_channels[:-1]]
        )
        self.fpn_convs = nn.ModuleList(
            [ConvBNReLU(channels, channels, 3, padding=1) for _ in in_channels[:-1]]
        )
        self.fpn_bottleneck = ConvBNReLU(
            len(in_channels) * channels, channels, 3, padding=1
        )
        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.classifier = nn.Conv2d(channels, num_classes, kernel_size=1)

    def _psp_forward(self, x: Tensor) -> Tensor:
        return self.psp_bottleneck(torch.cat([x, *self.psp_modules(x)], dim=1))

    def forward(self, features: Sequence[Tensor]) -> Tensor:
        if len(features) != 4:
            raise ValueError(f"expected 4 features, got {len(features)}")

        laterals = [
            lateral(feature)
            for lateral, feature in zip(self.lateral_convs, features[:-1])
        ]
        laterals.append(self._psp_forward(features[-1]))

        # Top-down FPN path.  Avoid in-place addition so checkpointing/DDP stay
        # well behaved and to match the newer MMSeg implementation style.
        for level in range(len(laterals) - 1, 0, -1):
            upsampled = F.interpolate(
                laterals[level],
                size=laterals[level - 1].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            laterals[level - 1] = laterals[level - 1] + upsampled

        fpn_outputs = [
            conv(lateral)
            for conv, lateral in zip(self.fpn_convs, laterals[:-1])
        ]
        fpn_outputs.append(laterals[-1])

        output_size = fpn_outputs[0].shape[-2:]
        fpn_outputs[1:] = [
            F.interpolate(
                output, size=output_size, mode="bilinear", align_corners=False
            )
            for output in fpn_outputs[1:]
        ]
        fused = self.fpn_bottleneck(torch.cat(fpn_outputs, dim=1))
        return self.classifier(self.dropout(fused))


class SwinBFeatureEncoder(nn.Module):
    """Expose normalised 1/4, 1/8, 1/16 and 1/32 Swin-B features."""

    channels = (128, 256, 512, 1024)

    def __init__(self, pretrained: bool = True, progress: bool = True) -> None:
        super().__init__()
        backbone = swin_b(weights=None, progress=progress)
        if pretrained:
            load_local_backbone_weights(backbone, "upernet_swin_b")

        # TorchVision stages emit NHWC tensors.  The classifier and pooling are
        # discarded so that every retained parameter participates in training.
        self.features = backbone.features
        self.output_norms = nn.ModuleList(
            [
                nn.LayerNorm(self.channels[0]),
                nn.LayerNorm(self.channels[1]),
                nn.LayerNorm(self.channels[2]),
                backbone.norm,
            ]
        )
        self._stage_indices = (1, 3, 5, 7)

    def forward(self, x: Tensor) -> list[Tensor]:
        outputs: list[Tensor] = []
        next_output = 0
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index == self._stage_indices[next_output]:
                x_out = self.output_norms[next_output](x)
                outputs.append(x_out.permute(0, 3, 1, 2).contiguous())
                next_output += 1
                if next_output == len(self._stage_indices):
                    break
        return outputs


class UPerNetSwinB(nn.Module):
    """UPerNet-Swin-B returning ``[B, num_classes, H, W]`` raw logits.

    Args:
        num_classes: Number of mutually exclusive semantic classes.
        pretrained: Load the TorchVision ImageNet-1K V1 Swin-B weights.
        decoder_channels: UPer/FPN feature width (official configuration: 512).
        pool_scales: PPM adaptive-pooling output sizes.
        dropout: Segmentation-head dropout probability.
        progress: Passed to TorchVision for API compatibility; weights are local.
    """

    def __init__(
        self,
        num_classes: int = 11,
        pretrained: bool = True,
        decoder_channels: int = 512,
        pool_scales: Sequence[int] = (1, 2, 3, 6),
        dropout: float = 0.1,
        progress: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.backbone = SwinBFeatureEncoder(pretrained=pretrained, progress=progress)
        self.decode_head = UPerHead(
            in_channels=self.backbone.channels,
            channels=decoder_channels,
            num_classes=num_classes,
            pool_scales=pool_scales,
            dropout=dropout,
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"expected RGB BCHW input, got shape {tuple(x.shape)}")
        input_size = x.shape[-2:]
        logits = self.decode_head(self.backbone(x))
        return F.interpolate(
            logits, size=input_size, mode="bilinear", align_corners=False
        )


def build_upernet_swin_b(
    num_classes: int = 11, pretrained: bool = True, **kwargs: object
) -> UPerNetSwinB:
    """Factory used by the training framework's model registry."""

    return UPerNetSwinB(
        num_classes=num_classes,
        pretrained=pretrained,
        **kwargs,
    )
