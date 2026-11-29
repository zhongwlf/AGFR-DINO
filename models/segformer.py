# Portions adapted from NVIDIA SegFormer.
# Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
# See upstream_sources/SegFormer/LICENSE for the NVIDIA Source Code License.
# LicenseRef-NVIDIA-SegFormer -- non-commercial research/evaluation only.
"""SegFormer-B2 with the official MiT-B2 encoder and lightweight MLP head.

Upstream references
-------------------
* NVIDIA SegFormer: https://github.com/NVlabs/SegFormer
* Adapted files: ``mmseg/models/backbones/mix_transformer.py`` and
  ``mmseg/models/decode_heads/segformer_head.py``.
* The exact vendored source and NVIDIA LICENSE are retained in
  ``upstream_sources/SegFormer``.
* ImageNet-1K checkpoint published by OpenMMLab/NVIDIA's implementation:
  https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/
  mit_b2_20220624-66e8bf70.pth

Adaptation notes
----------------
MMCV registries, checkpoint helpers, and resize wrappers were replaced by
standard PyTorch.  The MiT module names intentionally follow NVIDIA's original
implementation so its ImageNet-1K checkpoint can be loaded directly.  The
decoder preserves the official B2 embedding width (768) and feature order.

Input:  ``[B, 3, H, W]`` RGB tensor, normalized by the data pipeline.
Output: raw logits ``[B, num_classes, H, W]`` (no sigmoid/softmax).
"""

from __future__ import annotations

import math
from os import PathLike
from pathlib import Path
from typing import Final, Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F

if __package__:
    from .pretrained import local_pretrained_path
else:
    from pretrained import local_pretrained_path


MIT_B2_IMAGENET1K_URL: Final[str] = (
    "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/"
    "mit_b2_20220624-66e8bf70.pth"
)
IMAGENET1K_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET1K_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)


def drop_path(
    x: Tensor, drop_prob: float = 0.0, training: bool = False
) -> Tensor:
    """Per-sample stochastic depth used by the MiT residual blocks."""

    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        return drop_path(x, self.drop_prob, self.training)


class DWConv(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=True)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        batch, _, channels = x.shape
        x = x.transpose(1, 2).reshape(batch, channels, height, width)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


class MixFFN(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        *,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        x = self.fc1(x)
        x = self.dwconv(x, height, width)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class EfficientSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        qkv_bias: bool,
        attn_drop: float,
        proj_drop: float,
        sr_ratio: int,
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by heads={num_heads}")
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        batch, tokens, channels = x.shape
        head_dim = channels // self.num_heads
        q = self.q(x).reshape(batch, tokens, self.num_heads, head_dim)
        q = q.permute(0, 2, 1, 3)

        kv_input = x
        if self.sr_ratio > 1:
            kv_input = x.permute(0, 2, 1).reshape(batch, channels, height, width)
            kv_input = self.sr(kv_input).reshape(batch, channels, -1)
            kv_input = self.norm(kv_input.permute(0, 2, 1))

        kv = self.kv(kv_input).reshape(
            batch, -1, 2, self.num_heads, head_dim
        )
        kv = kv.permute(2, 0, 3, 1, 4)
        key, value = kv.unbind(0)
        attention = (q @ key.transpose(-2, -1)) * self.scale
        attention = self.attn_drop(attention.softmax(dim=-1))
        x = (attention @ value).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj_drop(self.proj(x))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        *,
        qkv_bias: bool,
        drop: float,
        attn_drop: float,
        drop_path_rate: float,
        sr_ratio: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = EfficientSelfAttention(
            dim,
            num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            sr_ratio=sr_ratio,
        )
        self.drop_path = (
            DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MixFFN(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), height, width))
        return x + self.drop_path(self.mlp(self.norm2(x), height, width))


class OverlapPatchEmbed(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        *,
        patch_size: int,
        stride: int,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=patch_size // 2,
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x: Tensor) -> tuple[Tensor, int, int]:
        x = self.proj(x)
        height, width = x.shape[-2:]
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x, height, width


class MixVisionTransformerB2(nn.Module):
    """NVIDIA MiT-B2 encoder, returning strides 4/8/16/32."""

    embed_dims: Final[tuple[int, int, int, int]] = (64, 128, 320, 512)
    depths: Final[tuple[int, int, int, int]] = (3, 4, 6, 3)

    def __init__(
        self,
        *,
        pretrained: bool | str | PathLike[str] = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        num_heads = (1, 2, 5, 8)
        sr_ratios = (8, 4, 2, 1)
        mlp_ratios = (4.0, 4.0, 4.0, 4.0)

        self.patch_embed1 = OverlapPatchEmbed(
            3, 64, patch_size=7, stride=4
        )
        self.patch_embed2 = OverlapPatchEmbed(
            64, 128, patch_size=3, stride=2
        )
        self.patch_embed3 = OverlapPatchEmbed(
            128, 320, patch_size=3, stride=2
        )
        self.patch_embed4 = OverlapPatchEmbed(
            320, 512, patch_size=3, stride=2
        )

        path_rates = torch.linspace(0, drop_path_rate, sum(self.depths)).tolist()
        cursor = 0
        for stage in range(4):
            blocks = nn.ModuleList(
                TransformerBlock(
                    self.embed_dims[stage],
                    num_heads[stage],
                    mlp_ratios[stage],
                    qkv_bias=True,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path_rate=path_rates[cursor + index],
                    sr_ratio=sr_ratios[stage],
                )
                for index in range(self.depths[stage])
            )
            setattr(self, f"block{stage + 1}", blocks)
            setattr(
                self,
                f"norm{stage + 1}",
                nn.LayerNorm(self.embed_dims[stage], eps=1e-6),
            )
            cursor += self.depths[stage]

        self.apply(self._init_weights)
        self.pretrained_source: str | None = None
        if pretrained:
            self.load_pretrained(pretrained)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            fan_out = module.kernel_size[0] * module.kernel_size[1]
            fan_out *= module.out_channels / module.groups
            nn.init.normal_(module.weight, mean=0.0, std=math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _unwrap_checkpoint(checkpoint: object) -> Mapping[str, Tensor]:
        if not isinstance(checkpoint, Mapping):
            raise TypeError("MiT-B2 checkpoint must be a mapping")
        for container_key in ("state_dict", "model"):
            nested = checkpoint.get(container_key)
            if isinstance(nested, Mapping):
                checkpoint = nested
                break
        return {
            str(key): value
            for key, value in checkpoint.items()
            if isinstance(value, Tensor)
        }

    @classmethod
    def _convert_mmseg_state_dict(
        cls, state_dict: Mapping[str, Tensor]
    ) -> dict[str, Tensor]:
        """Convert modern MMSeg MiT keys back to NVIDIA's original layout.

        OpenMMLab's downloadable 2022 ImageNet-1K checkpoint stores the same
        MiT-B2 tensors using its refactored ``layers.*`` backbone names.  In
        addition, Q/K/V are packed into ``nn.MultiheadAttention`` parameters
        and the FFN linear layers are represented as 1x1 convolutions.  This
        conversion is exact: it only renames, splits Q from KV, and squeezes
        the two singleton convolution dimensions.
        """

        if not any(key.startswith("layers.") for key in state_dict):
            return dict(state_dict)

        converted: dict[str, Tensor] = {}
        for stage, depth in enumerate(cls.depths):
            old_stage = stage + 1
            source_patch = f"layers.{stage}.0"
            target_patch = f"patch_embed{old_stage}"
            for parameter in ("weight", "bias"):
                converted[f"{target_patch}.proj.{parameter}"] = state_dict[
                    f"{source_patch}.projection.{parameter}"
                ]
                converted[f"{target_patch}.norm.{parameter}"] = state_dict[
                    f"{source_patch}.norm.{parameter}"
                ]

            for block_index in range(depth):
                source = f"layers.{stage}.1.{block_index}"
                target = f"block{old_stage}.{block_index}"
                for norm_name in ("norm1", "norm2"):
                    for parameter in ("weight", "bias"):
                        converted[f"{target}.{norm_name}.{parameter}"] = state_dict[
                            f"{source}.{norm_name}.{parameter}"
                        ]

                dim = cls.embed_dims[stage]
                qkv_weight = state_dict[f"{source}.attn.attn.in_proj_weight"]
                qkv_bias = state_dict[f"{source}.attn.attn.in_proj_bias"]
                converted[f"{target}.attn.q.weight"] = qkv_weight[:dim]
                converted[f"{target}.attn.kv.weight"] = qkv_weight[dim:]
                converted[f"{target}.attn.q.bias"] = qkv_bias[:dim]
                converted[f"{target}.attn.kv.bias"] = qkv_bias[dim:]
                for parameter in ("weight", "bias"):
                    converted[f"{target}.attn.proj.{parameter}"] = state_dict[
                        f"{source}.attn.attn.out_proj.{parameter}"
                    ]
                if stage < 3:
                    for parameter in ("weight", "bias"):
                        converted[f"{target}.attn.sr.{parameter}"] = state_dict[
                            f"{source}.attn.sr.{parameter}"
                        ]
                        converted[f"{target}.attn.norm.{parameter}"] = state_dict[
                            f"{source}.attn.norm.{parameter}"
                        ]

                for source_index, target_name in (
                    (0, "fc1"),
                    (1, "dwconv.dwconv"),
                    (4, "fc2"),
                ):
                    for parameter in ("weight", "bias"):
                        value = state_dict[
                            f"{source}.ffn.layers.{source_index}.{parameter}"
                        ]
                        if source_index in (0, 4) and parameter == "weight":
                            value = value.squeeze(-1).squeeze(-1)
                        converted[f"{target}.mlp.{target_name}.{parameter}"] = value

            for parameter in ("weight", "bias"):
                converted[f"norm{old_stage}.{parameter}"] = state_dict[
                    f"layers.{stage}.2.{parameter}"
                ]
        return converted

    def load_pretrained(
        self, source: bool | str | PathLike[str] = True
    ) -> None:
        """Load ImageNet-1K weights from Pweight or an explicit local file."""

        if source is True:
            source = local_pretrained_path("segformer_mit_b2")
        if isinstance(source, (str, PathLike)):
            checkpoint_path = Path(source).expanduser()
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"MiT-B2 checkpoint not found: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            source_name = str(checkpoint_path.resolve())
        else:
            raise TypeError("pretrained must be True, False, or a checkpoint path")

        state_dict = self._unwrap_checkpoint(checkpoint)
        normalized: dict[str, Tensor] = {}
        for key, value in state_dict.items():
            while key.startswith("module."):
                key = key[len("module.") :]
            if key.startswith("backbone."):
                key = key[len("backbone.") :]
            if key.startswith(("head.", "decode_head.", "auxiliary_head.")):
                continue
            normalized[key] = value

        normalized = self._convert_mmseg_state_dict(normalized)

        incompatible = self.load_state_dict(normalized, strict=False)
        missing = [key for key in incompatible.missing_keys if not key.startswith("head.")]
        unexpected = [
            key
            for key in incompatible.unexpected_keys
            if not key.startswith(("head.", "classifier."))
        ]
        if missing or unexpected:
            raise RuntimeError(
                "Incompatible MiT-B2 ImageNet-1K checkpoint: "
                f"missing={missing[:8]}, unexpected={unexpected[:8]}"
            )
        self.pretrained_source = source_name

    @staticmethod
    def _tokens_to_map(
        x: Tensor, batch: int, height: int, width: int
    ) -> Tensor:
        return x.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        batch = x.shape[0]
        outputs: list[Tensor] = []
        for stage in range(1, 5):
            patch_embed = getattr(self, f"patch_embed{stage}")
            blocks = getattr(self, f"block{stage}")
            norm = getattr(self, f"norm{stage}")
            x, height, width = patch_embed(x)
            for block in blocks:
                x = block(x, height, width)
            x = norm(x)
            x = self._tokens_to_map(x, batch, height, width)
            outputs.append(x)
        return outputs[0], outputs[1], outputs[2], outputs[3]


class LinearEmbedding(nn.Module):
    def __init__(self, input_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        batch, _, height, width = x.shape
        x = self.proj(x.flatten(2).transpose(1, 2))
        return x.transpose(1, 2).reshape(batch, -1, height, width)


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class SegFormerHead(nn.Module):
    def __init__(
        self,
        num_classes: int,
        *,
        embed_dim: int = 768,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.linear_c1 = LinearEmbedding(64, embed_dim)
        self.linear_c2 = LinearEmbedding(128, embed_dim)
        self.linear_c3 = LinearEmbedding(320, embed_dim)
        self.linear_c4 = LinearEmbedding(512, embed_dim)
        self.linear_fuse = ConvBNReLU(embed_dim * 4, embed_dim)
        self.dropout = nn.Dropout2d(dropout)
        self.linear_pred = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, features: tuple[Tensor, ...]) -> Tensor:
        c1, c2, c3, c4 = features
        target_size = c1.shape[-2:]
        projected = []
        for layer, feature in (
            (self.linear_c4, c4),
            (self.linear_c3, c3),
            (self.linear_c2, c2),
            (self.linear_c1, c1),
        ):
            feature = layer(feature)
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(
                    feature,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
            projected.append(feature)
        fused = self.linear_fuse(torch.cat(projected, dim=1))
        return self.linear_pred(self.dropout(fused))


class SegFormerB2(nn.Module):
    """SegFormer MiT-B2 returning full-resolution raw logits."""

    def __init__(
        self,
        num_classes: int = 11,
        *,
        pretrained: bool | str | PathLike[str] = True,
        decoder_channels: int = 768,
        dropout: float = 0.1,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        self.num_classes = num_classes
        self.backbone = MixVisionTransformerB2(
            pretrained=pretrained, drop_path_rate=drop_path_rate
        )
        self.decode_head = SegFormerHead(
            num_classes, embed_dim=decoder_channels, dropout=dropout
        )

    def forward(self, x: Tensor) -> Tensor:
        input_size = x.shape[-2:]
        logits = self.decode_head(self.backbone(x))
        return F.interpolate(
            logits, size=input_size, mode="bilinear", align_corners=False
        )


# Friendly alias for registries that use the family name rather than variant.
SegFormer = SegFormerB2


def build_segformer_b2(
    num_classes: int = 11,
    *,
    pretrained: bool | str | PathLike[str] = True,
    **kwargs: object,
) -> SegFormerB2:
    """Stable factory used by the benchmark model registry."""

    return SegFormerB2(
        num_classes=num_classes, pretrained=pretrained, **kwargs
    )


if __name__ == "__main__":
    model = SegFormerB2(num_classes=11, pretrained=False).eval()
    sample = torch.randn(1, 3, 128, 128)
    with torch.inference_mode():
        output = model(sample)
    print(f"input={tuple(sample.shape)}, logits={tuple(output.shape)}")
