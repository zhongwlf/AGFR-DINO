"""Six additive guided-reconstruction controls: adapter placement and width.

Indices are zero-based. Only adapter placement/width changes; exported maps,
Haar/RGB guidance, aggregation, reconstruction and segmentation head are fixed.
"""
from copy import deepcopy
from torch import nn
from .dino_adapter_controls_10class import GuidedWithInternalAdapters,ARCHITECTURES as CONTROL_ARCH,GUIDED
from .lapdino_ce_dice_10class import VisualAdapter

REFERENCE=GUIDED
SPECS={
    'dino_guided_adapter_a_all_dual_r32':dict(code='A',layers=list(range(24)),positions=['attention','ffn'],rank=32),
    'dino_guided_adapter_b_all_ffn_r64':dict(code='B',layers=list(range(24)),positions=['ffn'],rank=64),
    'dino_guided_adapter_c_late12_dual_r64':dict(code='C',layers=list(range(12,24)),positions=['attention','ffn'],rank=64),
    'dino_guided_adapter_d_taps_dual_r64':dict(code='D',layers=[4,11,17,23],positions=['attention','ffn'],rank=64),
    'dino_guided_adapter_e_taps_dual_r32':dict(code='E',layers=[4,11,17,23],positions=['attention','ffn'],rank=32),
    'dino_guided_adapter_f_taps_ffn_r64':dict(code='F',layers=[4,11,17,23],positions=['ffn'],rank=64),
}
VARIANTS=tuple(SPECS)
CODES={s['code']:name for name,s in SPECS.items()}


def resolve_variant(value):
    result=CODES.get(value.upper(),value)
    if result not in SPECS:raise ValueError('Choose A-F or a full adapter-layout model ID')
    return result


class GuidedAdapterLayout(GuidedWithInternalAdapters):
    def __init__(self,backbone,variant,activation_checkpointing=True):
        if variant not in SPECS:raise ValueError('Unknown adapter layout')
        # Construct the exact historical r64 model first. This preserves every
        # reconstruction weight and every retained r64 adapter initialization.
        super().__init__(backbone,activation_checkpointing)
        spec=SPECS[variant];self.variant=variant
        if spec['rank']!=64:
            # Construct ALL r32 slots before selecting them, so A/E share exact
            # initial adapter weights at common positions, independent of masks.
            self.attn_adapters=nn.ModuleList([VisualAdapter(bottleneck=spec['rank']) for _ in range(24)])
            self.ffn_adapters=nn.ModuleList([VisualAdapter(bottleneck=spec['rank']) for _ in range(24)])
        for position,modules in [('attention',self.attn_adapters),('ffn',self.ffn_adapters)]:
            for i in range(24):
                if i not in spec['layers'] or position not in spec['positions']:modules[i]=nn.Identity()
        # Reuse the historical intra-block semantic_features method. No no_grad
        # after the first trainable adapter: gradients cross later frozen blocks.


ARCHITECTURES={}
for name,spec in SPECS.items():
    count=len(spec['layers'])*len(spec['positions']);parameters=count*2*1024*spec['rank']
    ARCHITECTURES[name]=dict(deepcopy(CONTROL_ARCH[GUIDED]),experiment_code=spec['code'],
        adapter_block_indices=spec['layers'],adapter_index_convention='zero-based; block0 is first',
        adapter_positions=spec['positions'],adapter_blocks=len(spec['layers']),adapter_count=count,
        adapter_bottleneck=spec['rank'],adapter_parameters=parameters,
        adapter_location='after attention residual and/or FFN residual as explicitly listed',
        trainable_parameters=944146+parameters,total_parameters=303154176+944146+parameters,
        initialization='fresh seed-matched historical guided head; common r64 slots match reference; common r32 slots match A/E; zero up projections',
        exported_layers=[4,11,17,23],reference_model=REFERENCE,
        unchanged_modules='four-level projection/aggregation, RGB/Haar pyramid, both guided upsamplers, head/classifier',
        inactive_adapters='nn.Identity, no parameters; no unused trainable DDP modules')
