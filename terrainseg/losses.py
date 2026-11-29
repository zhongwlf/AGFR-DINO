"""Losses shared by all semantic segmentation baselines."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def _as_weight_tensor(values: Sequence[float] | torch.Tensor | None) -> torch.Tensor | None:
    if values is None:
        return None
    tensor = torch.as_tensor(values, dtype=torch.float32)
    if tensor.ndim != 1 or tensor.numel() == 0:
        raise ValueError("class weights must be a non-empty one-dimensional sequence")
    if bool((tensor < 0).any()) or float(tensor.sum()) <= 0:
        raise ValueError("class weights must be non-negative and have a positive sum")
    return tensor


class SoftDiceLoss(nn.Module):
    """Per-image macro soft Dice loss over mutually exclusive classes.

    Class 0 (background) is included by default and therefore behaves exactly
    like every other semantic class.  Ignored target pixels contribute neither
    probabilities nor one-hot targets to the Dice calculation.  Computing each
    image separately makes the objective invariant to per-device micro-batch
    size and gradient accumulation, which is important for a fair benchmark.
    """

    def __init__(
        self,
        num_classes: int,
        *,
        ignore_index: int | None = 255,
        smooth: float = 1.0,
        eps: float = 1e-7,
        class_weights: Sequence[float] | torch.Tensor | None = None,
        include_background: bool = True,
        present_classes_only: bool = False,
    ) -> None:
        super().__init__()
        if num_classes <= 1:
            raise ValueError("num_classes must be greater than one")
        if smooth < 0 or eps <= 0:
            raise ValueError("smooth must be non-negative and eps must be positive")
        weights = _as_weight_tensor(class_weights)
        if weights is not None and weights.numel() != num_classes:
            raise ValueError(f"Expected {num_classes} Dice class weights, got {weights.numel()}")
        self.num_classes = int(num_classes)
        self.ignore_index = None if ignore_index is None else int(ignore_index)
        self.smooth = float(smooth)
        self.eps = float(eps)
        self.include_background = bool(include_background)
        self.present_classes_only = bool(present_classes_only)
        self.register_buffer("class_weights", weights)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4:
            raise ValueError(f"logits must have shape [B,C,H,W], got {tuple(logits.shape)}")
        if target.ndim == 4 and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim != 3:
            raise ValueError(f"target must have shape [B,H,W], got {tuple(target.shape)}")
        if logits.shape[0] != target.shape[0] or logits.shape[-2:] != target.shape[-2:]:
            raise ValueError("logits and target batch/spatial shapes do not match")
        if logits.shape[1] != self.num_classes:
            raise ValueError(f"Expected {self.num_classes} logit channels, got {logits.shape[1]}")

        target = target.long()
        valid = (target >= 0) & (target < self.num_classes)
        if self.ignore_index is not None:
            invalid_not_ignored = ~valid & (target != self.ignore_index)
            if bool(invalid_not_ignored.any()):
                values = torch.unique(target[invalid_not_ignored]).detach().cpu().tolist()
                raise ValueError(f"Target contains invalid class IDs: {values}")
        elif not bool(valid.all()):
            values = torch.unique(target[~valid]).detach().cpu().tolist()
            raise ValueError(f"Target contains invalid class IDs: {values}")
        if not bool(valid.any()):
            return logits.sum() * 0.0

        safe_target = target.masked_fill(~valid, 0)
        target_one_hot = F.one_hot(safe_target, self.num_classes).permute(0, 3, 1, 2)
        target_one_hot = target_one_hot.to(dtype=logits.dtype)
        valid_float = valid.unsqueeze(1).to(dtype=logits.dtype)
        probabilities = torch.softmax(logits, dim=1) * valid_float
        target_one_hot = target_one_hot * valid_float

        reduce_dims = (2, 3)
        intersection = (probabilities * target_one_hot).sum(reduce_dims)
        denominator = probabilities.sum(reduce_dims) + target_one_hot.sum(reduce_dims)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth + self.eps)

        selected = torch.ones_like(dice, dtype=torch.bool)
        selected &= valid.flatten(1).any(dim=1, keepdim=True)
        if not self.include_background:
            selected[:, 0] = False
        if self.present_classes_only:
            selected &= target_one_hot.sum(reduce_dims) > 0
        if not bool(selected.any()):
            return logits.sum() * 0.0

        losses = 1.0 - dice
        if self.class_weights is None:
            return losses[selected].mean()
        weights = self.class_weights.to(
            device=logits.device, dtype=logits.dtype
        ).view(1, -1).expand_as(losses)
        weights = weights * selected.to(dtype=weights.dtype)
        return (losses * weights).sum() / weights.sum().clamp_min(self.eps)


class CombinedSegmentationLoss(nn.Module):
    """Weighted sum of multi-class cross entropy and macro soft Dice."""

    def __init__(
        self,
        num_classes: int,
        *,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        ignore_index: int | None = 255,
        class_weights: Sequence[float] | torch.Tensor | None = None,
        dice_class_weights: Sequence[float] | torch.Tensor | None = None,
        dice_smooth: float = 1.0,
        dice_present_classes_only: bool = False,
    ) -> None:
        super().__init__()
        if ce_weight < 0 or dice_weight < 0 or ce_weight + dice_weight <= 0:
            raise ValueError("loss coefficients must be non-negative with a positive sum")
        ce_weights = _as_weight_tensor(class_weights)
        if ce_weights is not None and ce_weights.numel() != num_classes:
            raise ValueError(f"Expected {num_classes} CE class weights, got {ce_weights.numel()}")
        self.num_classes = int(num_classes)
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.ignore_index = None if ignore_index is None else int(ignore_index)
        self.register_buffer("ce_class_weights", ce_weights)
        self.dice = SoftDiceLoss(
            num_classes,
            ignore_index=ignore_index,
            smooth=dice_smooth,
            class_weights=dice_class_weights,
            include_background=True,
            present_classes_only=dice_present_classes_only,
        )

    def compute_components(self, logits: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        if target.ndim == 4 and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim != 3:
            raise ValueError(f"target must have shape [B,H,W], got {tuple(target.shape)}")
        target = target.long()
        valid = (target >= 0) & (target < self.num_classes)
        if self.ignore_index is not None:
            invalid_not_ignored = ~valid & (target != self.ignore_index)
            if bool(invalid_not_ignored.any()):
                values = torch.unique(target[invalid_not_ignored]).detach().cpu().tolist()
                raise ValueError(f"Target contains invalid class IDs: {values}")
        elif not bool(valid.all()):
            values = torch.unique(target[~valid]).detach().cpu().tolist()
            raise ValueError(f"Target contains invalid class IDs: {values}")

        if bool(valid.any()):
            kwargs = {}
            if self.ignore_index is not None:
                kwargs["ignore_index"] = self.ignore_index
            ce = F.cross_entropy(
                logits,
                target,
                weight=None if self.ce_class_weights is None else self.ce_class_weights.to(logits.device),
                **kwargs,
            )
        else:
            ce = logits.sum() * 0.0
        dice = self.dice(logits, target)
        total = self.ce_weight * ce + self.dice_weight * dice
        return {"loss": total, "ce": ce, "dice": dice}

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.compute_components(logits, target)["loss"]


# Descriptive alias used by some training scripts.
CrossEntropyDiceLoss = CombinedSegmentationLoss
