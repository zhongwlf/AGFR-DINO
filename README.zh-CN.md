# AGFR-DINO：面向UGV的UAV视角地表语义理解

[English](README.md) | [简体中文](README.zh-CN.md)

对应论文 **Fine-Grained Aerial Terrain Understanding for UGVs: A Semantic Segmentation Dataset and Benchmark**。
AGFR-DINO全称为**Adaptive Guided Feature Reconstruction with DINO**。
数据集区分UGV城市与越野行驶的典型道路：柏油、水泥及非铺装越野道路，覆盖多地区、四季和昼夜；
规划仅作为应用背景。

[GitHub 项目主页](https://github.com/zhongwlf/AGFR-DINO)

## 发布状态

提供表Ⅱ九个模型代码和部分论文图表、汇总实验结果。
**数据集和训练后权重将在论文接收后公开。**
当前不包含原始图像、标签掩码、预训练权重或训练后权重，用`.gitkeep`保留目录。
正式链接待补入[下载说明](docs/DOWNLOADS.md)；论文可视化图仅用于结果展示，并非数据集发布。

## 方法与论文结果

![架构](assets/architecture.png)

冻结DINOv3-L/16，全部24层的Attention和FFN残差后插入宽度32的Adapter；
聚合零基4、11、17、23层，通过RGB–小波引导重建恢复空间细节。
架构图、发布代码和配置均使用**r=32**。

表Ⅱ使用2,782张测试裁块和seed 1024，指标单位%。mIoU/mF1/mAcc为九类前景宏平均，
OA包含背景；背景混淆仍计入前景误差。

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


[逐类CSV](results/benchmark_expanded.csv)；[Adapter消融表](results/peft_rows.tex)。
结果来自单次训练、按验证集选择的checkpoint，不是多seed均值；所有模型全局batch均为80；学习率、损失和精度设置见[复现说明](docs/REPRODUCIBILITY.md)。

![预测对比](assets/qualitative_comparison.png)

![Adapter特征](assets/adapter_feature_affinity_case1704.png)

热力图为单个水泥道路测试样例，GT仅选择诊断参考patch，余弦参考位置和色标一致。
它不是注意力图，也不代表整个测试集的遮挡性能统计。

## 为什么选择DINOv3-L/16

整理的是**已完成的冻结骨干选型实验**：仅训练集标签用于类别原型拟合，全部**2,956张验证裁块**用于评估。
这与表Ⅱ训练后模型的测试集结果是不同实验。

| Frozen backbone | Full-val mIoU | Full-val off-road IoU | Full-val OA | Sampled kNN mIoU | Sampled kNN off-road IoU |
|---|---:|---:|---:|---:|---:|
| DINOv2-B/14 + registers | 39.64 | 21.56 | 61.04 | 49.10 | 39.89 |
| **DINOv3-L/16 LVD-1689M** | 47.38 | 23.66 | 67.66 | 53.54 | 37.27 |
| DINOv3-L/16 SAT-493M | 31.99 | 16.20 | 54.05 | 49.51 | 36.71 |


通用LVD-1689M版完整验证集mIoU为47.38%，高于DINOv2-B/14+registers的39.64%及SAT-493M的31.99%，
支持在这三种实际评估候选中选择通用L/16。比较同时改变规模与预训练来源，不是单一规模消融，
也不意味着优于所有DINO型号。4,000个查询点kNN口径不同，其中DINOv2的采样越野道路IoU更高。
详见[选型实验协议](docs/BACKBONE_SELECTION.md)。

## 安装

建议Python 3.10/3.11与NVIDIA CUDA GPU；多卡NCCL在Linux运行。
训练记录：PyTorch 2.7.0/CUDA 11.8、8×RTX4090；本地验证：PyTorch 2.1.1/CUDA 12.1。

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


PowerShell激活：`.venv\Scripts\Activate.ps1`。
Mask2Former固定transformers4.44.2；DINO要求BF16 CUDA。
保留必要DINO源码快照、兼容补丁及原许可证；训练推理不自动下载权重。

## 数据及权重

接收后按照[下载说明](docs/DOWNLOADS.md)放置资源。自有数据按相同结构准备：

```text
data/
  train/img/       train/mask10/
  val/img/         val/mask10/
  test/img/        test/mask10/
Pweight/           # official pretrained weights
checkpoints/       # future trained checkpoints
```


图像与同名单通道ID掩码均为512×512；0–9为有效类别，255忽略。
`__`前原图标识必须跨划分互斥。[类别配色](configs/classes.json)。
数据集含2,036张原图、18,358张裁块：训练12,620／验证2,956／测试2,782。

## 单卡／多卡训练

| CLI ID | Table-II model | Internal checkpoint ID | Global batch | 8-GPU micro batch |
|---|---|---|---:|---:|
| `deeplabv3plus` | DeepLabv3+ | `deeplabv3plus_r50` | 80 | 10 |
| `segformer` | SegFormer | `segformer_mit_b2` | 80 | 10 |
| `upernet` | UPerNet | `upernet_swin_b` | 80 | 10 |
| `unetformer` | UNetFormer | `unetformer_r18` | 80 | 10 |
| `sam2msnet` | SAM2MSNet | `sam2msnet` | 80 | 10 |
| `sffnet` | SFFNet | `sffnet` | 80 | 10 |
| `mask2former` | Mask2Former, native set loss | `mask2former_swin_b_native_loss` | 80 | 10 |
| `lapdino` | LapDINO, no adapters | `lapdino_l16_no_adapter_ce_dice` | 80 | 10 |
| `agfr_dino` | AGFR-DINO (Ours), dual r32 | `dino_guided_adapter_a_all_dual_r32` | 80 | 10 |


九个模型均采用全局 batch **80**，共用入口，只需替换`--model`。CE+Dice模型按需使用梯度累积；原生Mask2Former要求accumulation=1，见下方单卡示例。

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


`--dry-run`仅打印配置、不访问数据或GPU；`--check-only`要求准备好训练数据与预训练权重。
使用`CUDA_VISIBLE_DEVICES`选择显卡；PowerShell：`$env:CUDA_VISIBLE_DEVICES="0"`。
默认100epoch、seed 1024，读取last.pt续训；`--resume none`应配新输出目录。
权重输出`runs/<internal_id>/seed_1024/checkpoints/best.pt`。
单卡累积保持名义全局batch，但不等于多卡SyncBN统计，不承诺训练逐位一致。
根据显存调整micro，卡数×micro必须整除global batch。


原生Mask2Former的集合损失尚未实现微批累积归一化，因此要求accumulation=1。其单卡命令使用 **micro=80、global=80**，需要足够显存，不作为24GB单卡的实用推荐；建议采用 **8卡×micro=10**。代码不会自动降低batch。可通过`--weight-root`、`--source-root`指定资源路径。

```bash
python train.py --model mask2former --gpus 1 --micro-batch 80 --global-batch 80
```

[九个模型完整命令](docs/COMMANDS.md)：逐一列出单卡、八卡训练与推理命令。

## 推理与评价

请使用可信的项目checkpoint，常规基线原文件含优化器元数据及跨平台路径。

```bash
python infer.py --model agfr_dino --checkpoint runs/dino_guided_adapter_a_all_dual_r32/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/agfr_dino
python infer.py --model segformer --checkpoint runs/segformer_mit_b2/seed_1024/checkpoints/best.pt --input data/test/img --masks data/test/mask10 --output outputs/segformer
python infer.py --model mask2former --checkpoint checkpoints/mask2former/best.pt --input data/test/img --output outputs/mask2former
```


所有九个ID均支持；无标签省略`--masks`；仅计算指标使用`--no-save-images`。
输出ID图、彩色图、叠加图、混淆矩阵和metrics.json。
保留原推理精度：六个常规基线AMP/TF32，高级模型任务模块FP32、DINO BF16。
batch1、无TTA；只接收512×512裁块，不隐式缩放大图。
`Road`将3/4/6三类合并后计算，不等于off-road单类IoU或三类平均。

## 重现骨干选型

```bash
python dino_prototype_eval_10class.py --models dinov2_vitb14_reg dinov3_vitl16 dinov3_vitl16_sat493m --data-root data --weight-root Pweight --source-root upstream_sources --output backbone_runs/val_seed 1024 --device cuda:0 --batch-size 1 --precision fp32 --support-mode all
```


单卡单进程，不训练、不使用优化器，不要torchrun；详见[实验说明](docs/BACKBONE_SELECTION.md)。

## 许可与引用

自有代码MIT；第三方保留原许可，包括UNetFormer GPL-3.0、SegFormer NVIDIA研究许可及DINO条款，
详见[第三方说明](THIRD_PARTY_NOTICES.md)。SAM2MS/SFFNet上游许可元数据需在公开发布前确认。
LapDINO为按论文实现的L/16无Adapter版本，并非官方代码复现；SAM2MSNet为本benchmark的十类适配。
接收后补充正式论文引用及数据／权重地址。
