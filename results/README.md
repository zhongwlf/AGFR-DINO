# Reported results / 论文结果

- benchmark_expanded.csv: Table II, nine models, pooled 2,782 ten-class test tiles, one seed (1024). Metrics in percent; class order is configs/classes.json. mIoU9/mF1_9/mAcc9 exclude background from the macro average; OA includes it.
- benchmark_rows.tex: exact formatted Table-II rows. Column order: model; Forest, Grassland, Asphalt, Concrete, Building, Off-road, Water, Sand, Ice/snow IoU; mIoU, mF1, OA, mAcc.
- peft_rows.tex: Table-III rows. Column order: variant, blocks, position/target, bottleneck width or LoRA rank, trainable parameters (M), mIoU, mF1, OA, mAcc, merged Road IoU. A–G are adapters; H is Q/K/V/O LoRA rank16; Ours uses 24 blocks, both positions, width32. Labels follow the final paper, not historical experiment letters.
- backbone_selection/: frozen-feature TRAIN-prototype / full-VAL and sampled kNN results; see ../docs/BACKBONE_SELECTION.md. These are not trained-model test scores.
- release_validation.json: packaging checks only; not a new training experiment.

表Ⅱ采用当前十类测试结果；历史十一类实验未混入。表Ⅲ最后一列是合并三个道路类别后计算的 Road IoU，不是三个道路子类 IoU 的平均值。特征选型使用验证集，与表Ⅱ测试集结果分别展示。
