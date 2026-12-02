# Dataset and annotations

The dataset and annotations will be released after paper acceptance. No original images or label masks are bundled; `.gitkeep` files retain the directory layout.
See the [download instructions](../docs/DOWNLOADS.md) for release links when available.

Prepare custom data using the same layout:

```text
train/img/       train/mask10/
val/img/         val/mask10/
test/img/        test/mask10/
```

Images and same-name single-channel ID masks must be 512×512. Class IDs 0–9 are valid; 255 is ignored. Source image identifiers preceding `__` must be disjoint across splits.
See the [class schema and colors](../configs/classes.json).

The dataset contains 2,036 source images and 18,358 tiles: 12,620 training, 2,956 validation and 2,782 test tiles.
