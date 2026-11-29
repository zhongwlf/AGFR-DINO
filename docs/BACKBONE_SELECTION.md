# Backbone selection / 骨干选型

| Frozen backbone | Full-val mIoU | Full-val off-road IoU | Full-val OA | Sampled kNN mIoU | Sampled kNN off-road IoU |
|---|---:|---:|---:|---:|---:|
| DINOv2-B/14 + registers | 39.64 | 21.56 | 61.04 | 49.10 | 39.89 |
| **DINOv3-L/16 LVD-1689M** | 47.38 | 23.66 | 67.66 | 53.54 | 37.27 |
| DINOv3-L/16 SAT-493M | 31.99 | 16.20 | 54.05 | 49.51 | 36.71 |


完整验证集2,956张，指标%；这里汇总已有结果，没有重新训练或编造新增结果。
Train-only prototypes: support_mode=all, grid stride4, at most8 points/tile/class and32/source/class.
`support-per-class=2000` does not cap the all-mode experiment.
L2-normalize vectors, average within source/class, then across sources, then L2-normalize.
Cosine scores are bilinearly upsampled before argmax. No decoder, optimizer or TTA.
DINOv2 replicate-pads512→518 for patch14; DINOv3 uses512/patch16; SAT uses its own mean/std.
Last-layer spatial features exclude special tokens.

kNN uses train-only support, k10,400 queries/class ×10=4,000 validation queries.
采样kNN不是完整验证指标；DINOv2在采样越野道路IoU更好，LVD-L/16在完整验证主指标更好。
LVD full-val mIoU gains:7.73 points over DINOv2,15.39 over SAT.
This supports the tested choice, not a matched-scale ablation or universal superiority claim.

## Reproduction / 复现

```bash
python dino_prototype_eval_10class.py --models dinov2_vitb14_reg dinov3_vitl16 dinov3_vitl16_sat493m --data-root data --weight-root Pweight --source-root upstream_sources --output backbone_runs/val_seed1024 --device cuda:0 --batch-size 1 --precision fp32 --support-mode all
```


Required weights: see DOWNLOADS. Train/val pixels will be available after acceptance.
Original aggregate CSVs and protocol summary are included; support/query identity inventories and feature caches are excluded.
Protocol summary retains support/query hashes for later consistency checks.
