# SPDX-License-Identifier: GPL-3.0-only
"""UNetFormer-R18 adapted for the common semantic-segmentation interface.

Upstream reference
------------------
GeoSeg / UNetFormer by Wang et al.:
https://github.com/WangLibo1995/GeoSeg
The source is pinned locally at commit
``9453fe48209c4626b29e35e61bab93b61212c4b1``; see
``upstream_sources/GeoSeg/LICENSE`` and ``geoseg/models/UNetFormer.py``.
The preserved upstream license is GNU GPL v3.

Adaptation notes
----------------
The author's decoder structure (global-local window attention, weighted feature
fusion, and feature-refinement head) is retained.  The original default
``swsl_resnet18`` backbone is deliberately replaced with TorchVision ResNet-18;
``pretrained=True`` selects exactly ``ResNet18_Weights.IMAGENET1K_V1`` so the
fair benchmark never silently uses SWSL/IG-1B data.  The original auxiliary
training output is omitted to keep the common CE + Dice supervision identical
across models.  ``forward`` therefore always returns one full-resolution raw
logit tensor and never applies sigmoid or softmax.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torchvision.models import resnet18

if __package__:
    from .pretrained import load_local_backbone_weights
else:
    from pretrained import load_local_backbone_weights


__all__ = ["UNetFormerR18", "UNetFormer", "build_unetformer_r18"]


class ConvBNReLU(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        stride: int = 1,
        bias: bool = False,
    ) -> None:
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=bias,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


class ConvBN(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        stride: int = 1,
        bias: bool = False,
    ) -> None:
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=bias,
            ),
            nn.BatchNorm2d(out_channels),
        )


class Conv(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        stride: int = 1,
        bias: bool = False,
    ) -> None:
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=bias,
            )
        )


class SeparableConvBN(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        )


class MLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=1)
        self.activation = nn.ReLU6(inplace=True)
        self.fc2 = nn.Conv2d(hidden_features, in_features, kernel_size=1)
        self.dropout = nn.Dropout(dropout, inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        x = self.dropout(self.activation(self.fc1(x)))
        return self.dropout(self.fc2(x))


def _safe_pad(x: Tensor, pad: tuple[int, int, int, int]) -> Tensor:
    """Use reflection like GeoSeg, falling back for very small feature maps."""

    left, right, top, bottom = pad
    height, width = x.shape[-2:]
    reflection_is_valid = (
        left < width and right < width and top < height and bottom < height
    )
    return F.pad(x, pad, mode="reflect" if reflection_is_valid else "replicate")


class GlobalLocalAttention(nn.Module):
    def __init__(
        self,
        dim: int = 64,
        num_heads: int = 8,
        qkv_bias: bool = False,
        window_size: int = 8,
        relative_position_embedding: bool = True,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("attention dimension must be divisible by num_heads")
        if window_size <= 1:
            raise ValueError("window_size must be greater than one")

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.window_size = window_size
        self.relative_position_embedding = relative_position_embedding

        self.qkv = Conv(dim, 3 * dim, kernel_size=1, bias=qkv_bias)
        self.local_3x3 = ConvBN(dim, dim, kernel_size=3)
        self.local_1x1 = ConvBN(dim, dim, kernel_size=1)
        self.projection = SeparableConvBN(
            dim, dim, kernel_size=window_size
        )

        pool_padding = window_size // 2 - 1
        self.attention_x = nn.AvgPool2d(
            kernel_size=(window_size, 1),
            stride=1,
            padding=(pool_padding, 0),
        )
        self.attention_y = nn.AvgPool2d(
            kernel_size=(1, window_size),
            stride=1,
            padding=(0, pool_padding),
        )

        if relative_position_embedding:
            table_size = (2 * window_size - 1) ** 2
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros(table_size, num_heads)
            )
            coords = torch.stack(
                torch.meshgrid(
                    torch.arange(window_size),
                    torch.arange(window_size),
                    indexing="ij",
                )
            )
            coords_flat = coords.flatten(1)
            relative_coords = coords_flat[:, :, None] - coords_flat[:, None, :]
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += window_size - 1
            relative_coords[:, :, 1] += window_size - 1
            relative_coords[:, :, 0] *= 2 * window_size - 1
            self.register_buffer(
                "relative_position_index",
                relative_coords.sum(-1),
                persistent=False,
            )
            nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def _pad_to_windows(self, x: Tensor) -> Tensor:
        height, width = x.shape[-2:]
        pad_height = (-height) % self.window_size
        pad_width = (-width) % self.window_size
        if pad_height or pad_width:
            x = _safe_pad(x, (0, pad_width, 0, pad_height))
        return x

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        local = self.local_1x1(x) + self.local_3x3(x)

        padded = self._pad_to_windows(x)
        padded_height, padded_width = padded.shape[-2:]
        qkv = self.qkv(padded)

        windows_h = padded_height // self.window_size
        windows_w = padded_width // self.window_size
        qkv = qkv.reshape(
            batch,
            3,
            self.num_heads,
            self.head_dim,
            windows_h,
            self.window_size,
            windows_w,
            self.window_size,
        )
        qkv = qkv.permute(1, 0, 4, 6, 2, 5, 7, 3).contiguous()
        qkv = qkv.reshape(
            3,
            batch * windows_h * windows_w,
            self.num_heads,
            self.window_size * self.window_size,
            self.head_dim,
        )
        query, key, value = qkv.unbind(0)

        attention = (query @ key.transpose(-2, -1)) * self.scale
        if self.relative_position_embedding:
            relative_bias = self.relative_position_bias_table[
                self.relative_position_index.reshape(-1)
            ].reshape(
                self.window_size * self.window_size,
                self.window_size * self.window_size,
                self.num_heads,
            )
            attention = attention + relative_bias.permute(2, 0, 1).unsqueeze(0)
        attention = attention.softmax(dim=-1) @ value

        attention = attention.reshape(
            batch,
            windows_h,
            windows_w,
            self.num_heads,
            self.window_size,
            self.window_size,
            self.head_dim,
        )
        attention = attention.permute(0, 3, 6, 1, 4, 2, 5).contiguous()
        attention = attention.reshape(batch, channels, padded_height, padded_width)
        attention = attention[:, :, :height, :width]

        horizontal = self.attention_x(_safe_pad(attention, (0, 0, 0, 1)))
        vertical = self.attention_y(_safe_pad(attention, (0, 1, 0, 0)))
        output = horizontal + vertical + local
        output = self.projection(_safe_pad(output, (0, 1, 0, 1)))
        return output[:, :, :height, :width]


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int = 64,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        window_size: int = 8,
    ) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attention = GlobalLocalAttention(
            dim=dim, num_heads=num_heads, window_size=window_size
        )
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dropout=dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class WeightedFusion(nn.Module):
    def __init__(
        self, in_channels: int, decode_channels: int, epsilon: float = 1e-8
    ) -> None:
        super().__init__()
        self.pre_conv = Conv(in_channels, decode_channels, kernel_size=1)
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32))
        self.epsilon = epsilon
        self.post_conv = ConvBNReLU(decode_channels, decode_channels, kernel_size=3)

    def forward(self, x: Tensor, residual: Tensor) -> Tensor:
        x = F.interpolate(
            x, size=residual.shape[-2:], mode="bilinear", align_corners=False
        )
        weights = F.relu(self.weights)
        weights = weights / (weights.sum() + self.epsilon)
        x = weights[0] * self.pre_conv(residual) + weights[1] * x
        return self.post_conv(x)


class FeatureRefinementHead(nn.Module):
    def __init__(self, in_channels: int, decode_channels: int) -> None:
        super().__init__()
        self.pre_conv = Conv(in_channels, decode_channels, kernel_size=1)
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32))
        self.epsilon = 1e-8
        self.post_conv = ConvBNReLU(decode_channels, decode_channels, kernel_size=3)

        self.pixel_attention = nn.Sequential(
            nn.Conv2d(
                decode_channels,
                decode_channels,
                kernel_size=3,
                padding=1,
                groups=decode_channels,
            ),
            nn.Sigmoid(),
        )
        hidden_channels = max(1, decode_channels // 16)
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            Conv(decode_channels, hidden_channels, kernel_size=1),
            nn.ReLU6(inplace=True),
            Conv(hidden_channels, decode_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.shortcut = ConvBN(decode_channels, decode_channels, kernel_size=1)
        self.projection = SeparableConvBN(
            decode_channels, decode_channels, kernel_size=3
        )
        self.activation = nn.ReLU6(inplace=True)

    def forward(self, x: Tensor, residual: Tensor) -> Tensor:
        x = F.interpolate(
            x, size=residual.shape[-2:], mode="bilinear", align_corners=False
        )
        weights = F.relu(self.weights)
        weights = weights / (weights.sum() + self.epsilon)
        x = weights[0] * self.pre_conv(residual) + weights[1] * x
        x = self.post_conv(x)

        shortcut = self.shortcut(x)
        attended = self.pixel_attention(x) * x + self.channel_attention(x) * x
        return self.activation(self.projection(attended) + shortcut)


class ResNet18FeatureEncoder(nn.Module):
    channels = (64, 128, 256, 512)

    def __init__(self, pretrained: bool = True, progress: bool = True) -> None:
        super().__init__()
        backbone = resnet18(weights=None, progress=progress)
        if pretrained:
            load_local_backbone_weights(backbone, "unetformer_r18")
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = self.stem(x)
        feature1 = self.layer1(x)
        feature2 = self.layer2(feature1)
        feature3 = self.layer3(feature2)
        feature4 = self.layer4(feature3)
        return feature1, feature2, feature3, feature4


class UNetFormerDecoder(nn.Module):
    def __init__(
        self,
        encoder_channels: tuple[int, int, int, int],
        decode_channels: int,
        dropout: float,
        window_size: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.pre_conv = ConvBN(encoder_channels[-1], decode_channels, kernel_size=1)
        self.block4 = TransformerBlock(
            decode_channels, num_heads=8, window_size=window_size
        )
        self.fuse3 = WeightedFusion(encoder_channels[-2], decode_channels)
        self.block3 = TransformerBlock(
            decode_channels, num_heads=8, window_size=window_size
        )
        self.fuse2 = WeightedFusion(encoder_channels[-3], decode_channels)
        self.block2 = TransformerBlock(
            decode_channels, num_heads=8, window_size=window_size
        )
        self.refine1 = FeatureRefinementHead(
            encoder_channels[-4], decode_channels
        )
        self.segmentation_head = nn.Sequential(
            ConvBNReLU(decode_channels, decode_channels),
            nn.Dropout2d(dropout, inplace=False),
            Conv(decode_channels, num_classes, kernel_size=1),
        )

    def forward(
        self, features: tuple[Tensor, Tensor, Tensor, Tensor]
    ) -> Tensor:
        feature1, feature2, feature3, feature4 = features
        x = self.block4(self.pre_conv(feature4))
        x = self.block3(self.fuse3(x, feature3))
        x = self.block2(self.fuse2(x, feature2))
        x = self.refine1(x, feature1)
        return self.segmentation_head(x)


class UNetFormerR18(nn.Module):
    """UNetFormer with an ImageNet-1K ResNet-18 encoder.

    Args:
        num_classes: Number of mutually exclusive semantic classes.
        pretrained: Load TorchVision ResNet18 ImageNet-1K V1 weights.
        decode_channels: Decoder width; the author's R18 default is 64.
        dropout: Segmentation-head spatial dropout probability.
        window_size: Local self-attention window size.
        progress: Passed to TorchVision for API compatibility; weights are local.
    """

    def __init__(
        self,
        num_classes: int = 11,
        pretrained: bool = True,
        decode_channels: int = 64,
        dropout: float = 0.1,
        window_size: int = 8,
        progress: bool = True,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if decode_channels % 8 != 0:
            raise ValueError("decode_channels must be divisible by 8")

        self.num_classes = num_classes
        self.backbone = ResNet18FeatureEncoder(
            pretrained=pretrained, progress=progress
        )
        self.decoder = UNetFormerDecoder(
            encoder_channels=self.backbone.channels,
            decode_channels=decode_channels,
            dropout=dropout,
            window_size=window_size,
            num_classes=num_classes,
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"expected RGB BCHW input, got shape {tuple(x.shape)}")
        input_size = x.shape[-2:]
        logits = self.decoder(self.backbone(x))
        return F.interpolate(
            logits, size=input_size, mode="bilinear", align_corners=False
        )


# Compatibility with the author's public class name.
UNetFormer = UNetFormerR18


def build_unetformer_r18(
    num_classes: int = 11, pretrained: bool = True, **kwargs: object
) -> UNetFormerR18:
    """Factory used by the training framework's model registry."""

    return UNetFormerR18(
        num_classes=num_classes,
        pretrained=pretrained,
        **kwargs,
    )
