"""Frozen-DINO output adapter with image/Haar-guided 2x spatial reconstruction.

The two arms share initial guide/decoder/head and last-layer projection weights.
Haar filters are fixed buffers, not a second semantic backbone. Local reassembly
uses replicate padding and nearest-parent (floor(output_coordinate / 2)) anchors.
Only ordinary PyTorch ops are used; no custom extensions or pretrained student.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

METHODS = {'dino_guided_reconstruction_multi': 'multi',
           'dino_guided_reconstruction_last': 'last'}
LAYERS = (4, 11, 17, 23)
SEMANTIC_CHANNELS = 128
FEATURE_CHANNELS = 64


def cbr(cin, cout, kernel=1, stride=1, groups=1):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride=stride,
        padding=kernel//2, groups=groups, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class HaarPyramid(nn.Module):
    def __init__(self):
        super().__init__()
        lo = torch.tensor([1., 1.]) / math.sqrt(2.)
        hi = torch.tensor([1., -1.]) / math.sqrt(2.)
        filters = torch.stack([lo[:, None]*lo[None], lo[:, None]*hi[None],
                               hi[:, None]*lo[None], hi[:, None]*hi[None]])
        self.register_buffer('filters', filters[:, None].repeat(3, 1, 1, 1))

    def forward(self, images):
        # Compute on the SAME augmented/ImageNet-normalized RGB as DINO.
        # No trainable operations before DWT; high bands keep their signs.
        result = []
        with torch.autocast(images.device.type, enabled=False):
            low = images.float()
            for _ in range(3):
                b, _, h, w = low.shape
                parts = F.conv2d(low, self.filters.float(), stride=2, groups=3)
                parts = parts.reshape(b, 3, 4, h//2, w//2)
                low = parts[:, :, 0].contiguous()
                result.append(parts[:, :, 1:].reshape(b, 9, h//2, w//2))
        return result


class DetailPyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.haar = HaarPyramid()
        stages = []; previous = 3
        for channels in (32, 64, 128):
            stages.append(nn.ModuleDict({'down': cbr(previous, channels, 3, 2),
                'wavelet_embed': cbr(9, 16, 3), 'fuse': cbr(channels+16, channels)}))
            previous = channels
        self.stages = nn.ModuleList(stages)

    def forward(self, images):
        high = self.haar(images); value = images; results = []
        for stage, band in zip(self.stages, high):
            value = stage['fuse'](torch.cat((stage['down'](value), stage['wavelet_embed'](band)), 1))
            results.append(value)
        return tuple(results)


def local_reassemble_2x(coarse, weights):
    """Nine weights per fine pixel, shared over channels; FP32 accumulation.

    Loop over neighbors to avoid materializing a B*C*9*2H*2W unfold tensor.
    For output (y,x), the coarse center is (y//2,x//2). Neighbors are row-major
    offsets (-1,-1)..(1,1), with border replication. Supports autograd in both
    inputs; double precision is retained for numerical gradient verification.
    """
    b, c, h, w = coarse.shape
    if weights.shape != (b, 9, h*2, w*2):
        raise ValueError('Expected nine weights on an exactly 2x target grid')
    dtype = coarse.dtype
    accumulation_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    with torch.autocast(coarse.device.type, enabled=False):
        padded = F.pad(coarse.to(accumulation_dtype), (1,1,1,1), mode='replicate')
        kernel = weights.to(accumulation_dtype)
        result = torch.zeros((b,c,h*2,w*2), device=coarse.device, dtype=accumulation_dtype)
        for index in range(9):
            dy, dx = divmod(index, 3)
            neighbor = padded[:, :, dy:dy+h, dx:dx+w].repeat_interleave(2, -2).repeat_interleave(2, -1)
            result = result + neighbor * kernel[:, index:index+1]
    return result.to(dtype)


class GuidedReconstruction2x(nn.Module):
    def __init__(self, guide_channels):
        super().__init__()
        self.guide_projection = cbr(guide_channels, 64)
        self.kernel_predictor = nn.Sequential(cbr(192,64), cbr(64,64,3), nn.Conv2d(64,9,1))
        self.detail_residual = nn.Sequential(cbr(192,64), cbr(64,64,3,groups=64),
                                             nn.Conv2d(64,128,1,bias=False))
        self.spatial_gate = nn.Conv2d(192,1,1)
        self.reassembly_scale = nn.Parameter(torch.tensor(.01))
        self.detail_scale = nn.Parameter(torch.tensor(.01))

    def forward(self, semantic, guide):
        if semantic.shape[1] != 128 or guide.shape[-2:] != (semantic.shape[-2]*2, semantic.shape[-1]*2):
            raise ValueError('Require 128 semantic channels and a 2x guide grid')
        initial = F.interpolate(semantic, scale_factor=2, mode='bilinear', align_corners=False)
        detail = self.guide_projection(guide)
        condition = torch.cat((initial, detail), 1)
        logits = self.kernel_predictor(condition)
        weights = torch.softmax(logits.float(), dim=1)
        rebuilt = local_reassemble_2x(semantic, weights)
        value = initial + self.reassembly_scale * (rebuilt-initial)
        condition = torch.cat((value, detail), 1)
        return value + self.detail_scale * self.spatial_gate(condition).sigmoid() * self.detail_residual(condition)


class DinoGuidedReconstruction(nn.Module):
    def __init__(self, mode='multi', num_classes=10):
        super().__init__()
        if mode not in METHODS.values() or num_classes != 10:
            raise ValueError('Choose multi/last with the fixed ten-class schema')
        self.mode = mode
        # Construct identically first; remove unused modules in the last-only arm.
        # This preserves common-module RNG initialization without unused DDP params.
        self.projections = nn.ModuleDict({str(i): cbr(1024,128) for i in LAYERS})
        self.aggregation = cbr(512,128)
        self.detail_pyramid = DetailPyramid()
        self.up8 = GuidedReconstruction2x(128)
        self.up4 = GuidedReconstruction2x(64)
        self.head = cbr(128,64,3)
        self.classifier = nn.Conv2d(64,10,1)
        if mode == 'last':
            for i in LAYERS[:-1]: del self.projections[str(i)]
            del self.aggregation

    @property
    def dino_layers(self):
        return LAYERS if self.mode == 'multi' else (23,)

    def forward_features(self, images, dino_features):
        if images.ndim != 4 or images.shape[1] != 3 or any(s % 16 or s < 32 for s in images.shape[-2:]):
            raise ValueError('Expected RGB with spatial dimensions >=32 and divisible by 16')
        expected = (images.shape[0],1024,images.shape[-2]//16,images.shape[-1]//16)
        if len(dino_features) != len(self.dino_layers) or any(tuple(f.shape) != expected for f in dino_features):
            raise ValueError('DINO layer count / shape mismatch')
        projected = [self.projections[str(i)](f) for i,f in zip(self.dino_layers,dino_features)]
        semantic = self.aggregation(torch.cat(projected,1)) if self.mode == 'multi' else projected[0]
        _, g4, g8 = self.detail_pyramid(images)
        s8 = self.up8(semantic, g8)
        s4 = self.up4(s8, g4)
        return self.head(s4)

    def forward(self, images, dino_features):
        logits = self.classifier(self.forward_features(images,dino_features))
        return F.interpolate(logits, size=images.shape[-2:], mode='bilinear', align_corners=False)
