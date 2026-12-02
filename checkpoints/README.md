# Trained checkpoints

Trained benchmark weights will be released after paper acceptance. No trained weights are bundled; `.gitkeep` files retain the directory layout.
See the [download instructions](../docs/DOWNLOADS.md) for release links when available.

Training writes checkpoints to `runs/<internal_id>/seed_1024/checkpoints/best.pt` relative to the repository root. Inference accepts a trusted project checkpoint through `--checkpoint`.
For example, the [main README](../README.md#inference-and-evaluation) uses `checkpoints/mask2former/best.pt` for Mask2Former inference.
