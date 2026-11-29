"""Reusable training utilities for the terrain segmentation experiments.

The package intentionally has no dependency on torchvision, OpenCV, SciPy, or
the model implementations.  This keeps the data/evaluation protocol identical
for every baseline.
"""

from .dataset import InferenceImageDataset, SegmentationDataset
from .losses import CombinedSegmentationLoss, CrossEntropyDiceLoss, SoftDiceLoss
from .metrics import SegmentationMetrics
from .utils import (
    AverageMeter,
    CSVLogger,
    DEFAULT_PALETTE,
    JSONLLogger,
    atomic_torch_save,
    colorize_mask,
    load_checkpoint,
    make_dataloader_generator,
    overlay_mask,
    save_colorized_mask,
    save_json,
    seed_everything,
    seed_worker,
)

__all__ = [
    "SegmentationDataset",
    "InferenceImageDataset",
    "SoftDiceLoss",
    "CombinedSegmentationLoss",
    "CrossEntropyDiceLoss",
    "SegmentationMetrics",
    "AverageMeter",
    "CSVLogger",
    "JSONLLogger",
    "DEFAULT_PALETTE",
    "seed_everything",
    "seed_worker",
    "make_dataloader_generator",
    "atomic_torch_save",
    "load_checkpoint",
    "save_json",
    "colorize_mask",
    "save_colorized_mask",
    "overlay_mask",
]
