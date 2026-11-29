# Portions adapted from OpenMMLab MMSegmentation.
# Copyright (c) OpenMMLab. All rights reserved.
# Upstream is Apache-2.0 licensed; see upstream_sources/mmsegmentation/LICENSE.
# SPDX-License-Identifier: Apache-2.0
"""DeepLabV3+ with an ImageNet-1K ResNet-50 backbone.

Upstream references
-------------------
* MMSegmentation (OpenMMLab): https://github.com/open-mmlab/mmsegmentation
* Adapted head files:
  ``mmseg/models/decode_heads/aspp_head.py`` and
  ``mmseg/models/decode_heads/sep_aspp_head.py``.
* The exact vendored source and its LICENSE are kept in
  ``upstream_sources/mmsegmentation``.

Adaptation notes
----------------
This is a dependency-light PyTorch implementation for the local benchmark.  It
keeps MMSegmentation's depthwise-separable ASPP/decoder design, but replaces
MMCV modules and registries with standard ``torch.nn`` layers.  The backbone is
torchvision's standard ResNet-50 so that ``pretrained=True`` unambiguously uses
the ImageNet-1K V1 weights.  The auxiliary training head from the MMSeg config
is intentionally omitted: every benchmark model exposes one tensor of raw
logits and is supervised by the same external CE + Dice loss.

Input:  ``[B, 3, H, W]`` RGB tensor, normalized by the data pipeline.
Output: raw logits ``[B, num_classes, H, W]`` (no sigmoid/softmax).
"""

from __future__ import annotations

from typing import Final, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torchvision.models import resnet50

if __package__:
    from .pretrained import load_local_backbone_weights
else:  # Preserve direct execution of this file's forward-pass self-check.
    from pretrained import load_local_backbone_weights


IMAGENET1K_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET1K_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)


class ConvBNReLU(nn.Sequential):
    """Convolution followed by BatchNorm and ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class DepthwiseSeparableConv(nn.Sequential):
    """MMCV-style depthwise convolution followed by pointwise convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        padding: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__(
            ConvBNReLU(
                in_channels,
                in_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                groups=in_channels,
            ),
            ConvBNReLU(in_channels, out_channels, 1),
        )


class ResNet50Encoder(nn.Module):
    """ResNet-50 feature extractor returning stride-4 and final features."""

    def __init__(self, *, pretrained: bool, output_stride: int) -> None:
        super().__init__()
        if output_stride not in (8, 16):
            raise ValueError(f"output_stride must be 8 or 16, got {output_stride}")

        # Preserve pretrained convolution shapes while replacing spatial stride
        # with dilation, as in DeepLab.  OS=8 matches MMSeg's ``r50-d8`` config.
        replace_stride = (
            [False, True, True] if output_stride == 8 else [False, False, True]
        )
        backbone = resnet50(
            weights=None,
            replace_stride_with_dilation=replace_stride,
        )
        if pretrained:
            load_local_backbone_weights(backbone, "deeplabv3plus_r50")

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        low_level = self.layer1(x)  # [B, 256, H/4, W/4]
        x = self.layer2(low_level)
        x = self.layer3(x)
        high_level = self.layer4(x)  # [B, 2048, H/OS, W/OS]
        return low_level, high_level


class ASPP(nn.Module):
    """Depthwise-separable atrous spatial pyramid pooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilations: Sequence[int],
    ) -> None:
        super().__init__()
        if not dilations or dilations[0] != 1:
            raise ValueError("dilations must start with 1 for the 1x1 branch")

        branches: list[nn.Module] = [ConvBNReLU(in_channels, out_channels, 1)]
        branches.extend(
            DepthwiseSeparableConv(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=rate,
                dilation=rate,
            )
            for rate in dilations[1:]
        )
        self.branches = nn.ModuleList(branches)
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNReLU(in_channels, out_channels, 1),
        )
        self.project = ConvBNReLU(
            out_channels * (len(dilations) + 1), out_channels, 3, padding=1
        )

    def forward(self, x: Tensor) -> Tensor:
        size = x.shape[-2:]
        pooled = F.interpolate(
            self.image_pool(x), size=size, mode="bilinear", align_corners=False
        )
        return self.project(torch.cat([pooled, *(branch(x) for branch in self.branches)], dim=1))


class DeepLabV3Plus(nn.Module):
    """DeepLabV3+ R50 segmentation model returning full-resolution logits.

    Args:
        num_classes: Number of mutually exclusive semantic classes.
        pretrained: Load torchvision ResNet-50 ImageNet-1K V1 backbone weights.
        output_stride: Encoder output stride.  ``8`` follows MMSeg's standard
            DeepLabV3+ R50-D8 recipe; ``16`` is a lower-memory alternative.
        decoder_channels: ASPP and decoder channel width.
        dropout: Dropout probability immediately before the classifier.
    """

    def __init__(
        self,
        num_classes: int = 11,
        *,
        pretrained: bool = True,
        output_stride: int = 8,
        decoder_channels: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")

        self.num_classes = num_classes
        self.backbone = ResNet50Encoder(
            pretrained=pretrained, output_stride=output_stride
        )
        rates = (1, 12, 24, 36) if output_stride == 8 else (1, 6, 12, 18)
        self.aspp = ASPP(2048, decoder_channels, rates)
        self.low_level_projection = ConvBNReLU(256, 48, 1)
        self.decoder = nn.Sequential(
            DepthwiseSeparableConv(
                decoder_channels + 48, decoder_channels, padding=1
            ),
            DepthwiseSeparableConv(
                decoder_channels, decoder_channels, padding=1
            ),
            nn.Dropout2d(dropout),
            nn.Conv2d(decoder_channels, num_classes, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        input_size = x.shape[-2:]
        low_level, high_level = self.backbone(x)
        high_level = self.aspp(high_level)
        low_level = self.low_level_projection(low_level)
        high_level = F.interpolate(
            high_level,
            size=low_level.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        logits = self.decoder(torch.cat([high_level, low_level], dim=1))
        return F.interpolate(
            logits, size=input_size, mode="bilinear", align_corners=False
        )


def build_deeplabv3plus_r50(
    num_classes: int = 11, *, pretrained: bool = True, **kwargs: object
) -> DeepLabV3Plus:
    """Stable factory used by the benchmark model registry."""

    return DeepLabV3Plus(
        num_classes=num_classes, pretrained=pretrained, **kwargs
    )


if __name__ == "__main__":
    model = DeepLabV3Plus(num_classes=11, pretrained=False).eval()
    sample = torch.randn(1, 3, 128, 128)
    with torch.inference_mode():
        output = model(sample)
    print(f"input={tuple(sample.shape)}, logits={tuple(output.shape)}")
