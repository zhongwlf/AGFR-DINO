# Downloads

**Dataset and trained benchmark weights: available after paper acceptance.**
downloads.json intentionally has null release URLs. Replace them after actual publication.
Data: data/{train,val,test}/{img,mask10}/; released checkpoints:checkpoints/<CLI_ID>/best.pt.
Locally trained checkpoints:runs/<internal_id>/seed_1024/checkpoints/best.pt.

## Official pretrained weights

Place separately in Pweight/. These are not trained benchmark weights.
Keep tokens and signed download URLs private.

| Model | Filename | Official link |
|---|---|---|
| DeepLabv3+ | resnet50-0676ba61.pth | [TorchVision](https://download.pytorch.org/models/resnet50-0676ba61.pth) |
| SegFormer | mit_b2_20220624-66e8bf70.pth | [OpenMMLab](https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/mit_b2_20220624-66e8bf70.pth) |
| UPerNet/Mask2Former | swin_b-68c6b09e.pth | [TorchVision](https://download.pytorch.org/models/swin_b-68c6b09e.pth) |
| UNetFormer | resnet18-f37072fd.pth | [TorchVision](https://download.pytorch.org/models/resnet18-f37072fd.pth) |
| SAM2MSNet | sam2_hiera_large.pt | [SAM2](https://github.com/facebookresearch/sam2#model-description) |
| SFFNet | convnext_tiny.in12k_ft_in1k_384.safetensors | [timm](https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k_384), rename model.safetensors |
| AGFR-DINO/LapDINO/selection | dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth | [DINOv3](https://github.com/facebookresearch/dinov3#pretrained-models) |
| Selection | dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth | [DINOv3](https://github.com/facebookresearch/dinov3#pretrained-models) |
| Selection | dinov2_vitb14_reg4_pretrain.pth | [DINOv2](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth) |

Prepare the first four files with `python prepare_pretrained_weights.py`.
DINOv3 requires Meta-native .pth, not renamed Transformers safetensors.
DINOv3 source revision6876159a11b4df116f30f667f8c9888617df0751;
DINOv2 revision7764ea0f912e53c92e82eb78a2a1631e92725fc8.
Original D0_SOURCE.json records revisions and compatibility patch.

## Availability check

Official links were checked on 2026-11-29. The five direct checkpoint links returned HTTP 200 to header requests; the SAM2, DINOv3 and timm model pages were reachable. Weight files were not downloaded during this check. Use the DINOv3 official page to complete any required access request and license steps; authenticated or signed download URLs are not included here.

The dataset and trained weights have not yet been released. The `null` values in `downloads.json` explicitly mark pending releases, rather than broken download links.
