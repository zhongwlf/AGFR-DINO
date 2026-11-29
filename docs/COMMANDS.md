# Commands for all nine models / 九个模型完整命令

Run from the repository root after installing dependencies and placing data/pretrained weights as described in [downloads](DOWNLOADS.md).
训练前按照[下载说明](DOWNLOADS.md)准备资源，在仓库根目录运行。所有命令使用global batch=80、100 epochs、seed=1024。

Single GPU: eight CE+Dice models use micro=2 and accumulation=40. Native Mask2Former requires micro=80 with no accumulation and sufficient VRAM; prefer eight GPUs for that model. Eight GPUs: all models use micro=10 and accumulation=1. These are command/preflight-checked configurations, not a new full-training run.
单卡Mask2Former的micro=80对显存要求很高；不要将其改成micro=2而仍声称无累积的global=80。多卡NCCL训练使用Linux。

Append --dry-run to a training command to print the batch plan. Append --check-only to validate resource paths and TRAIN/VAL inputs. Use --resume none with a fresh output-root for a new run. Set CUDA_VISIBLE_DEVICES before launching when selecting GPUs.
训练命令可加--dry-run查看配置，或--check-only检查训练/验证输入及本地权重。更改batch或训练协议时使用新输出目录并指定--resume none。

## DeepLabv3+

Single GPU / 单卡：

```bash
python train.py --model deeplabv3plus --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs / 八卡：

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model deeplabv3plus --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation / 推理与评价：

```bash
python infer.py --model deeplabv3plus --checkpoint runs/deeplabv3plus_r50/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/deeplabv3plus --device cuda:0
```

## SegFormer

Single GPU / 单卡：

```bash
python train.py --model segformer --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs / 八卡：

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model segformer --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation / 推理与评价：

```bash
python infer.py --model segformer --checkpoint runs/segformer_mit_b2/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/segformer --device cuda:0
```

## UPerNet

Single GPU / 单卡：

```bash
python train.py --model upernet --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs / 八卡：

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model upernet --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation / 推理与评价：

```bash
python infer.py --model upernet --checkpoint runs/upernet_swin_b/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/upernet --device cuda:0
```

## UNetFormer

Single GPU / 单卡：

```bash
python train.py --model unetformer --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs / 八卡：

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model unetformer --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation / 推理与评价：

```bash
python infer.py --model unetformer --checkpoint runs/unetformer_r18/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/unetformer --device cuda:0
```

## SAM2MSNet

Single GPU / 单卡：

```bash
python train.py --model sam2msnet --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs / 八卡：

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model sam2msnet --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation / 推理与评价：

```bash
python infer.py --model sam2msnet --checkpoint runs/sam2msnet/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/sam2msnet --device cuda:0
```

## SFFNet

Single GPU / 单卡：

```bash
python train.py --model sffnet --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs / 八卡：

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model sffnet --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation / 推理与评价：

```bash
python infer.py --model sffnet --checkpoint runs/sffnet/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/sffnet --device cuda:0
```

## Mask2Former

Single GPU / 单卡：

```bash
python train.py --model mask2former --gpus 1 --micro-batch 80 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs / 八卡：

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model mask2former --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation / 推理与评价：

```bash
python infer.py --model mask2former --checkpoint runs/mask2former_swin_b_native_loss/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/mask2former --device cuda:0
```

## LapDINO

Single GPU / 单卡：

```bash
python train.py --model lapdino --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs / 八卡：

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model lapdino --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation / 推理与评价：

```bash
python infer.py --model lapdino --checkpoint runs/lapdino_l16_no_adapter_ce_dice/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/lapdino --device cuda:0
```

## AGFR-DINO (Ours)

Single GPU / 单卡：

```bash
python train.py --model agfr_dino --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs / 八卡：

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model agfr_dino --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation / 推理与评价：

```bash
python infer.py --model agfr_dino --checkpoint runs/dino_guided_adapter_a_all_dual_r32/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/agfr_dino --device cuda:0
```

Omit --masks for unlabeled images; add --no-save-images with --masks for metrics only.
无标签图像省略--masks；仅计算指标时保留--masks并增加--no-save-images。
