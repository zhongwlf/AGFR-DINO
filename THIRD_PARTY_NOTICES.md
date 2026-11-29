# Third-party notices

MIT covers project-owned code only, not upstream works.

| Component | Source | Terms |
|---|---|---|
| models/segformer.py | [NVlabs/SegFormer](https://github.com/NVlabs/SegFormer) | NVIDIA Source Code License, non-commercial research/evaluation; upstream_sources/SegFormer/LICENSE |
| models/unetformer.py | [GeoSeg](https://github.com/WangLibo1995/GeoSeg) | GPL-3.0; models/UNETFORMER_LICENSE.txt and upstream license |
| models/upernet_swin.py | [Swin segmentation](https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation) | Apache-2.0; original upstream license |
| upstream_sources/dinov2 | [DINOv2](https://github.com/facebookresearch/dinov2) | Original license in directory |
| upstream_sources/dinov3 | [DINOv3](https://github.com/facebookresearch/dinov3) | DINOv3 LICENSE.md, not MIT |
| sam2/,sam2_configs/ | [SAM2](https://github.com/facebookresearch/sam2) | Apache-2.0; sam2/LICENSE and original headers |
| SAM2MSnet.py | [SAM2MS](https://github.com/zhongwlf/SAM2MS) | No explicit root license found in inspected upstream tree; confirm redistribution permission before public distribution. Not MIT. |
| models/SFFNet.py,MDAF.py,FMS.py,SppCSPC.py | [SFFNet](https://github.com/yysdck/SFFNet) | No explicit root license found; confirm file-level terms/permission before public distribution. Not MIT. |
| Mask2Former runtime | [Transformers](https://github.com/huggingface/transformers),[Mask2Former](https://github.com/facebookresearch/Mask2Former) | Installed separately; original Apache-2.0/MIT terms |

LapDINO is a local paper-based adaptation ([paper](https://www.mdpi.com/1424-8220/26/12/3843)), not verified author code.
It uses L/16, pixel CE+Dice and no adapters in this benchmark.
Pretrained checkpoints are not distributed.
This local preparation includes the requested model files; missing upstream license metadata has not been resolved.
Resolve the SAM2MS/SFFNet cases before public distribution.
