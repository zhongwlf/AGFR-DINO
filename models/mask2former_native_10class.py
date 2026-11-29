"""Original Mask2Former set objective on the existing Swin-B/IN1K architecture.

HF 4.44.2 supplies point losses and Hungarian matching. Explicit corrections:
matching classification cost=2 (HF hardcodes 1); mask normalization uses
torch.distributed rather than relying on an initialized Accelerate state.
References: facebookresearch/Mask2Former criterion.py, matcher.py,
configs/ade20k/semantic-segmentation/maskformer2_R50_bs16_160k.yaml.
"""
from copy import deepcopy
import torch
from torch import nn
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from terrainseg.external_baseline_runtime import enable_transformers
enable_transformers()
from transformers.models.mask2former.modeling_mask2former import Mask2FormerLoss
from .mask2former_ce_dice_10class import Mask2FormerCEDice,semantic_log_scores,ARCHITECTURE as DENSE_ARCH,WEIGHT_FILE

MODEL='mask2former_swin_b_native_loss'
LOSS_CONFIG=dict(class_weight=2.,mask_weight=5.,dice_weight=5.,no_object_weight=.1,
    train_num_points=12544,oversample_ratio=3.,importance_sample_ratio=.75,
    matcher_cost_class=2.,matcher_cost_mask=5.,matcher_cost_dice=5.,
    auxiliary_predictions=9,auxiliary_weighting='same 2/5/5 per prediction, sum without averaging',
    targets='one binary mask per PRESENT semantic class, including background 0; label255 excluded from class list',
    ignore_regions='false in every binary target, following official semantic mapper; not a masked-point-loss extension',
    normalization='mask BCE/Dice divided by clamped DDP average count of target masks; query CE local weighted mean',
    all_ignored='empty mask set; all queries receive no-object classification; differentiable zero mask losses')
ARCHITECTURE=dict(deepcopy(DENSE_ARCH),auxiliary_loss=True,hungarian_loss=True,
    semantic_conversion='unchanged query-to-dense conversion for metrics/inference only',
    implementation_status='original set objective; project-matched Swin-B IN1K/window7/data/optimizer/budget',
    loss_config=LOSS_CONFIG)


def semantic_targets(target):
    if target.ndim!=3 or target.dtype!=torch.long:raise ValueError('Expected int64 BHW class-ID targets')
    if ((target<0)|((target>=10)&(target!=255))).any():raise ValueError('Expected labels0..9 or255')
    masks=[];classes=[]
    for image in target:
        ids=image.unique(sorted=True);ids=ids[ids!=255]
        classes.append(ids)
        masks.append((image[None]==ids[:,None,None]).float())
    return masks,classes


class NativeSetCriterion(Mask2FormerLoss):
    def __init__(self,config,weight_dict):
        super().__init__(config,weight_dict)
        self.matcher.cost_class=config.class_weight

    def get_num_masks(self,class_labels,device):
        n=torch.tensor(sum(len(x) for x in class_labels),dtype=torch.float32,device=device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(n);n/=dist.get_world_size()
        return n.clamp_min(1)

    def loss_masks(self,masks_queries_logits,mask_labels,indices,num_masks):
        if not any(len(src) for src,_ in indices):
            zero=masks_queries_logits.sum()*0
            return dict(loss_mask=zero,loss_dice=zero)
        return super().loss_masks(masks_queries_logits,mask_labels,indices,num_masks)


class Mask2FormerNative(Mask2FormerCEDice):
    def __init__(self,weight_root=None,activation_checkpointing=True):
        # Construct identically to dense baseline; criterion adds no random params.
        super().__init__(weight_root,activation_checkpointing)
        cfg=self.query_model.config
        cfg.use_auxiliary_loss=True;cfg.output_auxiliary_logits=True
        for k in ('class_weight','mask_weight','dice_weight','no_object_weight',
                  'train_num_points','oversample_ratio','importance_sample_ratio'):
            setattr(cfg,k,LOSS_CONFIG[k])
        self.query_model.weight_dict=dict(loss_cross_entropy=2.,loss_mask=5.,loss_dice=5.)
        self.query_model.criterion=NativeSetCriterion(cfg,self.query_model.weight_dict)

    def _native_queries(self,images):
        out=self.query_model(pixel_values=images,output_hidden_states=True,
            output_auxiliary_logits=True,return_dict=True)
        return out.class_queries_logits,out.masks_queries_logits,out.pixel_decoder_last_hidden_state,out.auxiliary_logits

    def forward(self,images,target=None):
        if target is None:return super().forward(images)
        if images.ndim!=4 or images.shape[1]!=3 or tuple(target.shape)!=(images.shape[0],*images.shape[-2:]):
            raise ValueError('RGB/target dimensions differ')
        values=checkpoint(self._native_queries,images,use_reentrant=False) if self.training and self.activation_checkpointing else self._native_queries(images)
        classes,masks,features,aux=values
        self.feature_tap(features)
        if len(aux)!=9:raise ValueError('Expected initial prediction plus9 decoder predictions')
        # Loss calculation stays OUTSIDE activation checkpoint and in FP32.
        # Point sampling and matching therefore are not rerun by backward.
        with torch.autocast(images.device.type,enabled=False):
            masks_gt,classes_gt=semantic_targets(target)
            losses=self.query_model.get_loss_dict(masks.float(),classes.float(),masks_gt,classes_gt,
                [{k:v.float() for k,v in stage.items()} for stage in aux])
            loss=sum(losses.values())
            logits=semantic_log_scores(classes.detach(),masks.detach(),images.shape[-2:])
        return logits,dict(loss=loss,**losses)
