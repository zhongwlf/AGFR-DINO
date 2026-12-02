# Reported results

- [benchmark_expanded.csv](benchmark_expanded.csv): per-class Table II results for nine models evaluated on 2,782 test tiles with seed 1024. Metrics are percentages. mIoU, mF1 and mAcc are macro averages over nine foreground classes; OA includes background. Background confusions still count as foreground errors.
- [benchmark_rows.tex](benchmark_rows.tex): formatted Table II results. All nine models use global batch 80; see the [reproduction details](../docs/REPRODUCIBILITY.md) for learning rates, losses and precision settings.
- [peft_rows.tex](peft_rows.tex): adapter ablation table. The released AGFR-DINO architecture, code and configurations use width-32 adapters after attention and FFN residuals in all 24 DINOv3-L/16 blocks. `Road` IoU merges classes 3/4/6 before evaluation; it is neither the off-road class IoU nor the mean IoU of the three road classes.
- [backbone_selection/](backbone_selection/): completed frozen-backbone selection experiments. Only training labels are used to fit class prototypes, and all 2,956 validation tiles are evaluated. These are separate from the trained-model test results in Table II. The 4,000-query sampled kNN results use a different evaluation protocol; see the [selection protocol](../docs/BACKBONE_SELECTION.md).

The dataset and trained weights will be released after paper acceptance. Paper visualizations are for presenting results and do not constitute a dataset release. See the [main README](../README.md#method-and-reported-results) for the reported tables and figures.
