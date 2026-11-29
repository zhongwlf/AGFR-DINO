"""Mask2Former + Swin-B, dense CE+Dice adaptation explicitly requested by user.

HF Transformers 4.44.2 retains MS deformable pixel decoder and masked query
decoder. TorchVision Swin-B IN1K matches this project's UPerNet backbone source.
No ADE20K/COCO segmentation weights, matching loss, or auxiliary supervision.
"""
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

WEIGHT_FILE='swin_b-68c6b09e.pth'
ARCHITECTURE=dict(backbone='TorchVision Swin-B window7 ImageNet1K V1',
    depths=[2,2,18,2],heads=[4,8,16,32],embed_dim=128,backbone_trainable=True,
    implementation='Hugging Face Transformers 4.44.2',pixel_decoder='MSDeformAttn; 6 layers; dim256; FFN1024',
    query_decoder='9 masked decoder layers + initial prediction; heads8; FFN2048; 100 queries',
    feature_dim=256,auxiliary_loss=False,hungarian_loss=False,
    semantic_conversion='log(sum_q softmax(class_q)[0:10] * sigmoid(resized mask_q)), then common CE+Dice',
    normalization='GroupNorm / LayerNorm; no BatchNorm',
    activation_checkpointing='non-reentrant full query model (no BN running statistics)',
    implementation_status='dense CE+Dice and IN1K/window7 adaptation; NOT standard Mask2Former training')


def semantic_log_scores(class_logits,mask_logits,size):
    # Compute masks one class at a time after a single low-res query mix would
    # change sigmoid/interpolation order. Instead resize queries in small chunks.
    with torch.autocast(mask_logits.device.type,enabled=False):
        classes=class_logits.float().softmax(-1)[...,:10]
        score=None
        for start in range(0,mask_logits.shape[1],10):
            masks=F.interpolate(mask_logits[:,start:start+10].float(),size=size,mode='bilinear',align_corners=False).sigmoid()
            term=torch.einsum('bqc,bqhw->bchw',classes[:,start:start+10],masks)
            score=term if score is None else score+term
        return score.clamp_min(1e-8).log()


class TorchvisionSwinFeatures(nn.Module):
    def __init__(self,weight_root=None):
        super().__init__()
        from torchvision.models import swin_b
        model=swin_b(weights=None)
        if weight_root is not None:
            path=Path(weight_root)/WEIGHT_FILE
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        self.features=model.features
        self.channels=[128,256,512,1024]
        self.norms=nn.ModuleList([nn.LayerNorm(c) for c in self.channels[:-1]]+[model.norm])

    def forward(self,x):
        outputs=[]
        for i,stage in enumerate(self.features):
            x=stage(x)
            if i in (1,3,5,7):outputs.append(self.norms[len(outputs)](x).permute(0,3,1,2).contiguous())
        return SimpleNamespace(feature_maps=tuple(outputs))


class Mask2FormerCEDice(nn.Module):
    feature_dim=256
    def __init__(self,weight_root=None,activation_checkpointing=True):
        super().__init__()
        from terrainseg.external_baseline_runtime import enable_transformers
        enable_transformers()
        from transformers import Mask2FormerConfig,Mask2FormerForUniversalSegmentation,SwinConfig
        # Instantiate the correct decoder first; replace the temporary encoder
        # only AFTER HF's post_init, so pretrained Swin weights cannot be reset.
        config=Mask2FormerConfig(backbone_config=SwinConfig(embed_dim=128,depths=[2,2,18,2],
            num_heads=[4,8,16,32],window_size=7,out_features=['stage1','stage2','stage3','stage4']),
            num_labels=10,feature_size=256,mask_feature_size=256,hidden_dim=256,
            encoder_feedforward_dim=1024,encoder_layers=6,decoder_layers=10,
            num_attention_heads=8,dim_feedforward=2048,num_queries=100,dropout=0.,
            use_auxiliary_loss=False,output_auxiliary_logits=False,output_hidden_states=True)
        self.query_model=Mask2FormerForUniversalSegmentation(config)
        self.query_model.model.pixel_level_module.encoder=TorchvisionSwinFeatures(weight_root)
        self.feature_tap=nn.Identity()
        self.activation_checkpointing=activation_checkpointing

    def _queries(self,images):
        outputs=self.query_model(pixel_values=images,output_hidden_states=True,output_auxiliary_logits=False,return_dict=True)
        return outputs.class_queries_logits,outputs.masks_queries_logits,outputs.pixel_decoder_last_hidden_state

    def forward(self,images):
        if images.ndim!=4 or images.shape[1]!=3:raise ValueError('Expected normalized RGB BCHW')
        values=checkpoint(self._queries,images,use_reentrant=False) if self.training and self.activation_checkpointing else self._queries(images)
        classes,masks,features=values
        self.feature_tap(features)
        return semantic_log_scores(classes,masks,images.shape[-2:])
