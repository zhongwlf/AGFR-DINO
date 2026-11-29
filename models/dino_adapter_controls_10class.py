"""Two isolated controls, preserving all historical model implementations.

Guided+Adapter changes only the frozen semantic path. LapDINO-noAdapter
changes only its 48 adapters into identities. All task modules start fresh.
"""
from copy import deepcopy
import torch
from torch import nn
import torch.nn.functional as F

from .lapdino_ce_dice_10class import (LapDINOCEDice, VisualAdapter, LAYERS,
    BACKBONE_DEPTH, BACKBONE_DIM, ARCHITECTURE as LAP_ARCH)
from .dino_guided_reconstruction_10class import DinoGuidedReconstruction

GUIDED='dino_guided_reconstruction_multi_adapter'
LAP_NO='lapdino_l16_no_adapter_ce_dice'
VARIANTS=(GUIDED,LAP_NO)
ADAPTER_PARAMETERS=BACKBONE_DEPTH*2*BACKBONE_DIM*64*2


class GuidedWithInternalAdapters(nn.Module):
    feature_dim=64
    def __init__(self,backbone,activation_checkpointing=True):
        super().__init__()
        # Must be constructed FIRST at the same seed as the historical guided
        # student: constructing adapters first would change every head weight.
        self.reconstruction=DinoGuidedReconstruction(mode='multi')
        self.backbone=backbone.eval().requires_grad_(False)
        if backbone.embed_dim!=1024 or len(backbone.blocks)!=24:
            raise ValueError('Requires official DINOv3-L/16')
        self.attn_adapters=nn.ModuleList([VisualAdapter() for _ in range(24)])
        self.ffn_adapters=nn.ModuleList([VisualAdapter() for _ in range(24)])
        self.activation_checkpointing=activation_checkpointing
        self.feature_tap=nn.Identity()

    # Reuse the exact audited intra-block math, adapters, RoPE and output norm.
    semantic_features=LapDINOCEDice.semantic_features

    def train(self,mode=True):
        super().train(mode);self.backbone.eval();return self

    def forward(self,images):
        if images.ndim!=4 or images.shape[1]!=3 or any(s<64 or s%16 for s in images.shape[-2:]):
            raise ValueError('Expected RGB BCHW, >=64, divisible by16')
        maps=self.semantic_features(images) # WITH gradients to all 48 adapters
        features=self.feature_tap(self.reconstruction.forward_features(images,maps))
        return F.interpolate(self.reconstruction.classifier(features),size=images.shape[-2:],mode='bilinear',align_corners=False)


class LapDINOWithoutAdapters(LapDINOCEDice):
    def __init__(self,backbone,activation_checkpointing=True):
        # Construct the full model before discarding adapters. This preserves RNG
        # consumption and every non-adapter initialization of the full baseline.
        super().__init__(backbone,activation_checkpointing=activation_checkpointing)
        self.attn_adapters=nn.ModuleList([nn.Identity() for _ in range(24)])
        self.ffn_adapters=nn.ModuleList([nn.Identity() for _ in range(24)])

    def semantic_features(self,images):
        # No trainable operation is inside DINO now, so no_grad is correct.
        with torch.no_grad(),torch.autocast(images.device.type,enabled=images.is_cuda,dtype=torch.bfloat16):
            return [value.float() for value in self.backbone.get_intermediate_layers(
                images.float(),n=LAYERS,reshape=True,norm=True)]


ARCHITECTURES={
    GUIDED:dict(backbone='DINOv3-L/16 LVD1689M',layers=list(LAYERS),
        backbone_frozen=True,gradient_through_backbone=True,adapter_blocks=24,
        adapter_count=48,adapter_bottleneck=64,adapter_parameters=ADAPTER_PARAMETERS,
        adapter_location='after attention residual and FFN residual',adapter_up_init='zero',adapter_bias=False,
        semantic_aggregation='four separate1024->128; concat512->128 at1/16',
        geometry='unchanged RGB+fixed Haar three-level pyramid',
        reconstruction='unchanged semantic-conditioned local 3x3 reassembly at1/8,1/4',
        head='unchanged128->64 conv; classifier64->10; bilinear x4',feature_dim=64,
        trainable_parameters=944146+ADAPTER_PARAMETERS,
        initialization='same guided student initial weights at same seed; no existing best checkpoint warm start',
        activation_checkpointing='non-reentrant DINO blocks only; no BN recomputation'),
    LAP_NO:dict(deepcopy(LAP_ARCH),adapter_count=0,adapter_parameters=0,
        adapter_bottleneck=None,adapter_location='none; 48 identities with no parameters',
        gradient_through_backbone=False,trainable_parameters=17922014-ADAPTER_PARAMETERS,
        initialization='same full LapDINO construction RNG; discard adapters; all other initial weights identical',
        activation_checkpointing='unneeded for frozen no_grad DINO; same geometry/decoder computation',
        implementation_status='L/16 CE+Dice adaptation, isolated no-adapter control')}
