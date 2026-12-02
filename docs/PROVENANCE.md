# Provenance

The release was assembled from the ten-class project and the current manuscript on 2026-11-29.
Table-II aggregates come from the manuscript data_snapshot/benchmark_expanded.csv;
table rows are copied from its tables/benchmark_rows.tex and tables/peft_rows.tex.
Paper figures come from its figures directory; architecture.png is rendered from Fig.4
of main_new1_frontmatter.pdf, preserving the width32 correction.
Backbone-selection aggregates come from dino_d0b_results_10class/val_seed1024.
The historical external-drive inference directory used eleven classes and was excluded.

The public CLI wraps the recorded model/training implementations. Packaging changes:
relative resource paths, a common nine-model launcher/inference interface, public runs/ output,
removal of unpublished model-specific branches, and portable loading of trusted historical checkpoints.
Numerical kernels and model shapes are retained. The release source hashes therefore differ
from original run receipts. Third-party revisions/licenses are retained in their source folders.

The original experiments and manuscript have not been modified. The release package excludes training data, test tiles, labels, weights, private download tokens and feature caches. The `assets/` directory contains only figures illustrating the paper results.
