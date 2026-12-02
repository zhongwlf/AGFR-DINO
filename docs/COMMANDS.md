# Commands for all nine models

Run from the repository root after installing dependencies and placing data/pretrained weights as described in [downloads](DOWNLOADS.md).
All commands use global batch 80, 100 epochs and seed 1024.

Single GPU: eight CE+Dice models use micro=2 and accumulation=40. Native Mask2Former requires micro=80 with no accumulation and sufficient VRAM; prefer eight GPUs for that model. Eight GPUs: all models use micro=10 and accumulation=1. These are command/preflight-checked configurations, not a new full-training run.
Single-GPU Mask2Former with micro-batch 80 requires substantial GPU memory. Setting micro-batch 2 without accumulation does not retain global batch 80. Use Linux for multi-GPU NCCL training.

Append --dry-run to a training command to print the batch plan. Append --check-only to validate resource paths and TRAIN/VAL inputs. Use --resume none with a fresh output-root for a new run. Set CUDA_VISIBLE_DEVICES before launching when selecting GPUs.
When changing the batch size or training protocol, use a new output directory and specify `--resume none`.

## DeepLabv3+

Single GPU:

```bash
python train.py --model deeplabv3plus --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model deeplabv3plus --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation:

```bash
python infer.py --model deeplabv3plus --checkpoint runs/deeplabv3plus_r50/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/deeplabv3plus --device cuda:0
```

## SegFormer

Single GPU:

```bash
python train.py --model segformer --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model segformer --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation:

```bash
python infer.py --model segformer --checkpoint runs/segformer_mit_b2/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/segformer --device cuda:0
```

## UPerNet

Single GPU:

```bash
python train.py --model upernet --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model upernet --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation:

```bash
python infer.py --model upernet --checkpoint runs/upernet_swin_b/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/upernet --device cuda:0
```

## UNetFormer

Single GPU:

```bash
python train.py --model unetformer --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model unetformer --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation:

```bash
python infer.py --model unetformer --checkpoint runs/unetformer_r18/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/unetformer --device cuda:0
```

## SAM2MSNet

Single GPU:

```bash
python train.py --model sam2msnet --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model sam2msnet --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation:

```bash
python infer.py --model sam2msnet --checkpoint runs/sam2msnet/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/sam2msnet --device cuda:0
```

## SFFNet

Single GPU:

```bash
python train.py --model sffnet --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model sffnet --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation:

```bash
python infer.py --model sffnet --checkpoint runs/sffnet/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/sffnet --device cuda:0
```

## Mask2Former

Single GPU:

```bash
python train.py --model mask2former --gpus 1 --micro-batch 80 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model mask2former --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation:

```bash
python infer.py --model mask2former --checkpoint runs/mask2former_swin_b_native_loss/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/mask2former --device cuda:0
```

## LapDINO

Single GPU:

```bash
python train.py --model lapdino --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model lapdino --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation:

```bash
python infer.py --model lapdino --checkpoint runs/lapdino_l16_no_adapter_ce_dice/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/lapdino --device cuda:0
```

## AGFR-DINO (Ours)

Single GPU:

```bash
python train.py --model agfr_dino --gpus 1 --micro-batch 2 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Eight GPUs:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model agfr_dino --micro-batch 10 --global-batch 80 --epochs 100 --seed 1024 --data-root data --output-root runs
```

Inference and evaluation:

```bash
python infer.py --model agfr_dino --checkpoint runs/dino_guided_adapter_a_all_dual_r32/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/agfr_dino --device cuda:0
```

Omit --masks for unlabeled images; add --no-save-images with --masks for metrics only.
Omit `--masks` for unlabeled images. To compute metrics only, keep `--masks` and add `--no-save-images`.
