"""LapDINO-L/16 paper-based adaptation, NOT an author-code reproduction.

Reference: https://www.mdpi.com/1424-8220/26/12/3843 (Section 3).
Retains intra-block r=64 adapters, four Laplacian levels, cascading MBA,
bidirectional gated cross-attention and a convolutional head. Unspecified
engineering choices are frozen in ARCHITECTURE and the usage document.
The benchmark explicitly replaces Focal+Dice with its original pixel CE+Dice.
"""
import importlib
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

WEIGHT_FILE = 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
BACKBONE_DIM, BACKBONE_DEPTH = 1024, 24
# Match this project's other DINO-L multi-layer experiments, zero-based indices.
LAYERS = (4, 11, 17, 23)
ARCHITECTURE = dict(backbone='DINOv3-L/16 LVD1689M', layers=list(LAYERS), dim=384,
    backbone_dim=BACKBONE_DIM, backbone_depth=BACKBONE_DEPTH,
    layer_selection='same zero-based 4,11,17,23 as existing DINO-L benchmark',
    semantic_aggregation='concat four 1024 maps -> 1x1 Conv 4096->384',
    adapter_bottleneck=64, adapter_location='after each attention residual and FFN residual',
    adapter_bias=False, adapter_up_init='zero', gaussian='5x5 binomial / 256; reflect padding',
    laplacian_levels='L0,L1,L2 high residuals; L3=G3 low residual',
    lap_encoder_channels=[[32,64,128,384],[64,128,384],[128,384],[384]],
    lap_encoder='3x3 stride2 BN GELU', mba='SE reduction16 -> spatial7x7 -> content self-attention',
    content_attention='1x1 QKV; 6 heads; scaled dot product; residual',
    bcf='parallel full cross attention, 6 heads; two spatial softmax gates; modality sum',
    aggregation='concat four 384 maps -> 1x1 Conv 1536->384',
    decoder='3x3 BN GELU 384->192->64 at 1/16; bilinear x16; classifier1x1 64->10',
    feature_dim=64, backbone_frozen=True, gradient_through_backbone=True,
    activation_checkpointing='non-reentrant DINO blocks, excluding BN geometry',
    implementation_status='paper-based L/16 + CE+Dice adaptation; paper uses S/16; author source unavailable in cited page')


def cbr(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.BatchNorm2d(cout),nn.GELU())


def construct_backbone(source_root, weight_root=None):
    path=Path(weight_root)/WEIGHT_FILE if weight_root is not None else None
    if path is not None and not path.is_file():
        raise FileNotFoundError(f'LapDINO-L requires official L/16 LVD weights: {path}. No random or SAT fallback.')
    repo=Path(source_root)/'dinov3'
    if not (repo/'dinov3/hub/backbones.py').is_file(): raise FileNotFoundError(repo)
    sys.path.insert(0,str(repo.resolve()))
    # Existing project already pins and patches this official source for torch 2.1.
    from terrainseg.e1_fusion_10class import optional_import_isolation
    with optional_import_isolation():
        backbone=importlib.import_module('dinov3.hub.backbones').dinov3_vitl16(pretrained=False)
    if path is not None:
        backbone.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return backbone.eval().requires_grad_(False)


class VisualAdapter(nn.Module):
    def __init__(self, dim=BACKBONE_DIM, bottleneck=64):
        super().__init__()
        self.down=nn.Linear(dim,bottleneck,bias=False)
        self.up=nn.Linear(bottleneck,dim,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x): return x+self.up(F.gelu(self.down(x)))


class LaplacianPyramid(nn.Module):
    def __init__(self):
        super().__init__()
        v=torch.tensor([1.,4.,6.,4.,1.])
        self.register_buffer('kernel',(v[:,None]*v[None,:]/256)[None,None].repeat(3,1,1,1))

    def blur(self,x): return F.conv2d(F.pad(x,(2,2,2,2),mode='reflect'),self.kernel.float(),groups=3)

    def forward(self,images):
        with torch.autocast(images.device.type,enabled=False):
            current=images.float(); levels=[]
            for _ in range(3):
                low=self.blur(current)[:,:,::2,::2]
                restored=self.blur(F.interpolate(low,size=current.shape[-2:],mode='bilinear',align_corners=False))
                levels.append(current-restored);current=low
            return levels+[current]


class MapAttention(nn.Module):
    def __init__(self,dim=384,heads=6):
        super().__init__();self.heads=heads
        self.q=nn.Conv2d(dim,dim,1);self.k=nn.Conv2d(dim,dim,1);self.v=nn.Conv2d(dim,dim,1)
        self.proj=nn.Conv2d(dim,dim,1)

    def forward(self,query,context):
        b,c,h,w=query.shape
        def split(x):return x.flatten(2).reshape(b,self.heads,c//self.heads,-1).transpose(-1,-2)
        value=F.scaled_dot_product_attention(split(self.q(query)),split(self.k(context)),split(self.v(context)),dropout_p=0.)
        return self.proj(value.transpose(-1,-2).reshape(b,c,h,w))


class MultiBranchAttention(nn.Module):
    def __init__(self,dim=384):
        super().__init__()
        self.channel=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(dim,dim//16,1),nn.ReLU(),nn.Conv2d(dim//16,dim,1),nn.Sigmoid())
        self.spatial=nn.Conv2d(2,1,7,padding=3)
        self.content=MapAttention(dim)

    def forward(self,x):
        x=x*self.channel(x)
        x=x*self.spatial(torch.cat([x.mean(1,keepdim=True),x.amax(1,keepdim=True)],1)).sigmoid()
        return x+self.content(x,x)


class BidirectionalFusion(nn.Module):
    def __init__(self,dim=384):
        super().__init__();self.semantic_queries=MapAttention(dim);self.geometry_queries=MapAttention(dim)
        self.gate=nn.Conv2d(2*dim,2,1)

    def forward(self,s,g):
        alpha,beta=self.gate(torch.cat([s,g],1)).float().softmax(1).to(s.dtype).split(1,1)
        guided_g=self.semantic_queries(s,g);guided_s=self.geometry_queries(g,s)
        return alpha*guided_s+(1-alpha)*s+beta*guided_g+(1-beta)*g


class LapDINOCEDice(nn.Module):
    feature_dim=64
    def __init__(self,backbone,activation_checkpointing=True):
        super().__init__();self.backbone=backbone.eval().requires_grad_(False)
        if backbone.embed_dim!=BACKBONE_DIM or len(backbone.blocks)!=BACKBONE_DEPTH:
            raise ValueError('LapDINO-L requires DINOv3-L/16: 24 blocks, width 1024')
        self.activation_checkpointing=activation_checkpointing
        self.attn_adapters=nn.ModuleList([VisualAdapter() for _ in range(BACKBONE_DEPTH)])
        self.ffn_adapters=nn.ModuleList([VisualAdapter() for _ in range(BACKBONE_DEPTH)])
        # Preserve the 384-channel geometry/fusion/head design. Only the semantic
        # input projection and intra-block adapters expand with the larger backbone.
        self.semantic_fuse=nn.Conv2d(len(LAYERS)*BACKBONE_DIM,384,1)
        self.pyramid=LaplacianPyramid();self.encoders=nn.ModuleList()
        for channels in ARCHITECTURE['lap_encoder_channels']:
            prev=3;blocks=[]
            for c in channels:blocks.append(cbr(prev,c,2));prev=c
            self.encoders.append(nn.Sequential(*blocks))
        self.enhance=nn.ModuleList([MultiBranchAttention() for _ in range(4)])
        self.fusions=nn.ModuleList([BidirectionalFusion() for _ in range(4)])
        self.aggregate=nn.Conv2d(1536,384,1)
        self.decoder=nn.Sequential(cbr(384,192),cbr(192,64))
        self.feature_tap=nn.Identity()
        self.classifier=nn.Conv2d(64,10,1)

    def train(self,mode=True):
        super().train(mode);self.backbone.eval();return self

    def semantic_features(self,images):
        # Freeze PARAMETERS, not the autograd graph: adapters in early blocks need
        # gradients propagated through every subsequent frozen attention / MLP.
        with torch.autocast(images.device.type,enabled=images.is_cuda,dtype=torch.bfloat16):
            x,(h,w)=self.backbone.prepare_tokens_with_masks(images.float())
            rope=self.backbone.rope_embed(H=h,W=w);maps=[]
            for i,block in enumerate(self.backbone.blocks):
                def run(value,block=block,a=self.attn_adapters[i],f=self.ffn_adapters[i]):
                    value=a(value+block.ls1(block.attn(block.norm1(value),rope=rope)))
                    return f(value+block.ls2(block.mlp(block.norm2(value))))
                x=checkpoint(run,x,use_reentrant=False) if self.training and self.activation_checkpointing else run(x)
                if i in LAYERS:
                    out=self.backbone.norm(x)[:,1+self.backbone.n_storage_tokens:]
                    maps.append(out.transpose(1,2).reshape(images.shape[0],BACKBONE_DIM,h,w).float())
        return maps

    def forward(self,images):
        if images.ndim!=4 or images.shape[1]!=3 or any(s%16 or s<64 for s in images.shape[-2:]):
            raise ValueError('Require RGB BCHW with spatial sizes >=64, divisible by16')
        s=self.semantic_fuse(torch.cat(self.semantic_features(images),1))
        fused=[f(s,m(e(lap))) for lap,e,m,f in zip(self.pyramid(images),self.encoders,self.enhance,self.fusions)]
        value=self.decoder(self.aggregate(torch.cat(fused,1)))
        # Tap the low-resolution 64-channel decoder representation for t-SNE.
        value=self.feature_tap(value)
        return self.classifier(F.interpolate(value,size=images.shape[-2:],mode='bilinear',align_corners=False))
