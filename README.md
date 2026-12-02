# AGFR-DINO: Fine-Grained Aerial Terrain Segmentation for UGVs

[English](README.md) | [Simplified Chinese](README.zh-CN.md)

Code for **Fine-Grained Aerial Terrain Segmentation for UGVs: A Dataset and Foundation Model Adaptation**.
The proposed model is **Adaptive Guided Feature Reconstruction with DINO (AGFR-DINO)**.
Our UAV-view dataset distinguishes typical urban and off-road surfaces (asphalt, concrete and unpaved roads),
with multi-region, four-season and day/night coverage. Semantic segmentation provides fine-grained
terrain analysis, using semantics to connect UGVs with terrain properties and support future
complex cost-map construction and embodied planning for UGVs.

[GitHub repository](https://github.com/zhongwlf/AGFR-DINO)

## Release status

Code for the nine models in Table II, selected paper figures and tables, and aggregate experimental results are provided.
**The dataset and trained benchmark weights will be released after paper acceptance.**
No dataset tiles, masks, pretrained weights or trained weights are bundled.
Folders are retained using `.gitkeep`. Release links will be added to the [download instructions](docs/DOWNLOADS.md).
Qualitative assets are selected paper figures, not the dataset distribution.

## Method and reported results

![Architecture](assets/architecture.png)

AGFR-DINO freezes DINOv3-L/16 and inserts width-32 adapters after attention and FFN residuals in all 24 blocks.
Outputs from blocks 4/11/17/23 (zero-based) are aggregated and reconstructed using RGB–wavelet guidance.
The architecture figure, released code and configurations all use **r=32**.

Table II uses 2,782 test tiles, seed 1024; values are percentages.
mIoU/mF1/mAcc average nine foreground classes; OA includes background.
Background confusions still count against foreground scores.

| Model | mIoU | mF1 | OA | mAcc | Off-road IoU |
|---|---:|---:|---:|---:|---:|
| DeepLabv3+ | 67.63 | 79.85 | 82.28 | 79.21 | 39.16 |
| SegFormer | 67.89 | 80.02 | 82.76 | 79.13 | 40.70 |
| UPerNet | 68.01 | 80.23 | 82.71 | 79.40 | 41.79 |
| UNetFormer | 65.62 | 78.42 | 81.45 | 77.06 | 39.03 |
| SAM2MSNet | 67.38 | 79.75 | 82.12 | 78.56 | 43.81 |
| SFFNet | 67.88 | 80.09 | 82.57 | 79.79 | 42.62 |
| Mask2Former | 69.57 | 81.34 | 83.50 | 80.96 | 44.16 |
| LapDINO | 70.65 | 82.03 | 83.99 | 81.72 | 45.13 |
| **AGFR-DINO (Ours)** | 72.83 | 83.63 | 85.12 | 84.17 | 49.00 |


Full per-class IoU: [CSV](results/benchmark_expanded.csv). Adapter controls: [paper table](results/peft_rows.tex).
All models use global batch 80; model-specific learning rates, losses and precision are listed in [reproduction details](docs/REPRODUCIBILITY.md).

![Model comparison](assets/qualitative_comparison.png)

![Adapter diagnostic](assets/adapter_feature_affinity_case1704.png)

The adapter image is a selected concrete-road test example. Ground truth selects a diagnostic reference patch only;
the cosine maps share a reference location and color scale.

## Why DINOv3-L/16?

The completed frozen-backbone selection experiment uses only training labels to fit class prototypes and evaluates segmentation on
all **2,956 validation tiles**. It is separate from Table-II trained-model test scores.

| Frozen backbone | Full-val mIoU | Full-val off-road IoU | Full-val OA | Sampled kNN mIoU | Sampled kNN off-road IoU |
|---|---:|---:|---:|---:|---:|
| DINOv2-B/14 + registers | 39.64 | 21.56 | 61.04 | 49.10 | 39.89 |
| **DINOv3-L/16 LVD-1689M** | 47.38 | 23.66 | 67.66 | 53.54 | 37.27 |
| DINOv3-L/16 SAT-493M | 31.99 | 16.20 | 54.05 | 49.51 | 36.71 |


LVD-1689M leads full-val mIoU (47.38%) over DINOv2-B/14+registers (39.64%) and SAT-493M (31.99%),
supporting its selection among these three evaluated candidates. This changes both scale and pretraining;
it does not isolate model size or prove superiority over all DINO variants.
The 4,000-query kNN experiment has a different denominator: DINOv2 wins sampled off-road IoU.
[Protocol and limitations](docs/BACKBONE_SELECTION.md).

## Installation

Use Python 3.10/3.11 and an NVIDIA CUDA GPU; multi-GPU NCCL targets Linux.
Recorded training: PyTorch 2.7.0/CUDA 11.8, 8×RTX4090. Local verification: PyTorch 2.1.1/CUDA 12.1.

```bash
git clone https://github.com/zhongwlf/AGFR-DINO.git
cd AGFR-DINO
python -m venv .venv
source .venv/bin/activate
# Install a CUDA-matched torch/torchvision pair first.
pip install -r requirements.txt
python tools/check_release.py
python train.py --model agfr_dino --dry-run
```


PowerShell activation: `.venv\Scripts\Activate.ps1`.
Mask2Former requires `transformers==4.44.2`; the DINO path requires BF16-capable CUDA.
Required DINO source snapshots and the compatibility patch are included with original licenses.
Training/inference never silently download weights.

## Data and weights

After acceptance, install the dataset/weights following [DOWNLOADS](docs/DOWNLOADS.md).
Custom data must follow the same layout:

```text
data/
  train/img/       train/mask10/
  val/img/         val/mask10/
  test/img/        test/mask10/
Pweight/           # official pretrained weights
checkpoints/       # future trained checkpoints
```


Images and same-name single-channel ID masks are 512×512. IDs 0–9 are valid; 255 is ignored.
Source identifiers preceding `__` must be disjoint across splits. See [class schema](configs/classes.json).
Dataset size: 2,036 source images; 18,358 tiles (12,620 train / 2,956 validation / 2,782 test).

## Single-GPU and multi-GPU training

| CLI ID | Table-II model | Internal checkpoint ID | Global batch | 8-GPU micro batch |
|---|---|---|---:|---:|
| `deeplabv3plus` | DeepLabv3+ | `deeplabv3plus_r50` | 80 | 10 |
| `segformer` | SegFormer | `segformer_mit_b2` | 80 | 10 |
| `upernet` | UPerNet | `upernet_swin_b` | 80 | 10 |
| `unetformer` | UNetFormer | `unetformer_r18` | 80 | 10 |
| `sam2msnet` | SAM2MSNet | `sam2msnet` | 80 | 10 |
| `sffnet` | SFFNet | `sffnet` | 80 | 10 |
| `mask2former` | Mask2Former | `mask2former_swin_b` | 80 | 10 |
| `lapdino` | LapDINO | `lapdino_l16_ce_dice` | 80 | 10 |
| `agfr_dino` | AGFR-DINO (Ours), dual r32 | `dino_guided_adapter_a_all_dual_r32` | 80 | 10 |


All nine IDs use the public CLI; replace `agfr_dino` with any ID above.
All nine models use global batch **80**. CE+Dice models use gradient accumulation when needed; native Mask2Former requires accumulation=1 (single-GPU example below).

```bash
python train.py --model agfr_dino --gpus 1 --micro-batch 2 --dry-run
python train.py --model agfr_dino --gpus 1 --micro-batch 2 --check-only

# Single GPU: micro2 x accumulation40 = global80
python train.py --model agfr_dino --gpus 1 --micro-batch 2 --output-root runs

# Eight GPUs: micro10 x 8 = global80
python train.py --model agfr_dino --gpus 8 --micro-batch 10 --output-root runs
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model agfr_dino --micro-batch 10 --output-root runs

# Conventional baselines: global80
python train.py --model segformer --gpus 1 --micro-batch 2
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py --model segformer --micro-batch 10

# Native Mask2Former loss / LapDINO without adapters
python train.py --model mask2former --gpus 8 --micro-batch 10
python train.py --model lapdino --gpus 8 --micro-batch 10
```


`--dry-run` only prints the configuration without accessing data or a GPU; `--check-only` requires installed training data and pretrained resources.
Use `CUDA_VISIBLE_DEVICES` to select devices (PowerShell: `$env:CUDA_VISIBLE_DEVICES="0"`).
Defaults: 100 epochs, seed 1024. Resume reads `last.pt`; use `--resume none` with a new output folder.
Checkpoints: `runs/<internal_id>/seed_1024/checkpoints/best.pt`.
Single-GPU accumulation preserves nominal global batch, **not** multi-GPU SyncBN statistics or bitwise training.
GPU count×micro must divide global batch; adjust micro for memory.


Native Mask2Former requires accumulation=1 because its set-loss normalization is not implemented for micro-batch accumulation. Its single-GPU command therefore uses **micro=80, global=80** and requires enough GPU memory; it is not a practical recommendation for a 24-GB GPU. Prefer **8 GPUs × micro=10**. No automatic batch reduction occurs. Resource paths can be set with `--weight-root` and `--source-root`.

```bash
python train.py --model mask2former --gpus 1 --micro-batch 80 --global-batch 80
```

[Complete commands for all nine models](docs/COMMANDS.md): single GPU, eight GPUs and inference.

## Inference and evaluation

Use trusted project checkpoints: original conventional-baseline bundles include optimizer metadata and native paths.

```bash
python infer.py --model agfr_dino --checkpoint runs/dino_guided_adapter_a_all_dual_r32/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/agfr_dino
python infer.py --model segformer --checkpoint runs/segformer_mit_b2/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/segformer
python infer.py --model mask2former --checkpoint checkpoints/mask2former/best.pt --input data/test/img --output outputs/mask2former
```


All nine IDs are supported. Omit `--masks` for unlabeled inference; `--no-save-images` computes metrics only.
Outputs: `mask_id/`, `mask_color/`, `overlay/`, `confusion_matrix.csv`, `metrics.json`.
Recorded inference precision is preserved: AMP/TF32 for six conventional baselines; FP32 task modules/BF16 DINO for advanced models.
Batch size 1, no TTA. Input must be 512×512; no silent large-image resizing.
`Road` merges classes 3/4/6 before IoU; this differs from off-road class IoU and mean road-type IoU.

## Reproduce backbone selection

```bash
python dino_prototype_eval_10class.py --models dinov2_vitb14_reg dinov3_vitl16 dinov3_vitl16_sat493m --data-root data --weight-root Pweight --source-root upstream_sources --output backbone_runs/val_seed1024 --device cuda:0 --batch-size 1 --precision fp32 --support-mode all
```


Use a single GPU and a single process, with no training or optimizer; do not use torchrun. See [selection details](docs/BACKBONE_SELECTION.md).

## License and attribution

Project-owned code is MIT. Third-party code retains its own terms, including UNetFormer GPL-3.0,
NVIDIA SegFormer research terms and DINO licenses. See [notices](THIRD_PARTY_NOTICES.md).
SAM2MS/SFFNet upstream license metadata still needs confirmation before public distribution.
LapDINO is this project's paper-based L/16 implementation without adapters, rather than a reproduction of the official code.
SAM2MSNet is the ten-class benchmark adaptation. Formal paper citation/download URLs will follow acceptance.
