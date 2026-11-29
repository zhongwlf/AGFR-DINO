"""Shared epoch loops and learning-rate schedule for all five models."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Callable, Iterable

import torch
from torch import Tensor, nn
from tqdm.auto import tqdm

from .distributed import reduce_sum
from .metrics import SegmentationMetrics


class WarmupCosineScheduler:
    """Linear warmup from ``start_lr`` followed by cosine decay to ``min_lr``.

    One scheduler step corresponds to one optimizer update (after gradient
    accumulation), not one input micro-batch.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        base_lr: float,
        total_steps: int,
        warmup_steps: int = 1500,
        start_lr: float = 1e-6,
        min_lr: float = 1e-6,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if not 0 <= warmup_steps < total_steps:
            raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.start_lr = float(start_lr)
        self.min_lr = float(min_lr)
        self.step_count = 0
        self._set_lr(self.lr_at(0))

    def lr_at(self, step: int) -> float:
        step = max(0, min(int(step), self.total_steps))
        if self.warmup_steps and step < self.warmup_steps:
            fraction = step / self.warmup_steps
            return self.start_lr + fraction * (self.base_lr - self.start_lr)
        decay_steps = max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, (step - self.warmup_steps) / decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def _set_lr(self, learning_rate: float) -> None:
        for group in self.optimizer.param_groups:
            scale = float(group.get("lr_scale", 1.0))
            group["lr"] = learning_rate * scale

    def step(self) -> None:
        self.step_count += 1
        self._set_lr(self.lr_at(self.step_count))

    def state_dict(self) -> dict[str, Any]:
        return {
            "step_count": self.step_count,
            "base_lr": self.base_lr,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "start_lr": self.start_lr,
            "min_lr": self.min_lr,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for key in ("base_lr", "total_steps", "warmup_steps", "start_lr", "min_lr"):
            expected = getattr(self, key)
            found = type(expected)(state[key])
            if found != expected:
                raise ValueError(
                    f"Scheduler setting mismatch for {key}: checkpoint={found}, current={expected}"
                )
        self.step_count = int(state["step_count"])
        self._set_lr(self.lr_at(self.step_count))

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _loss_totals(
    totals: Tensor,
    components: dict[str, Tensor],
    batch_size: int,
) -> None:
    totals[0] += components["loss"].detach().double() * batch_size
    totals[1] += components["ce"].detach().double() * batch_size
    totals[2] += components["dice"].detach().double() * batch_size
    totals[3] += batch_size


def _finish_losses(totals: Tensor) -> dict[str, float]:
    reduce_sum(totals)
    count = max(1.0, float(totals[3]))
    return {
        "loss": float(totals[0] / count),
        "ce": float(totals[1] / count),
        "dice": float(totals[2] / count),
    }


def train_one_epoch(
    model: nn.Module,
    loader: Iterable,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    scaler: torch.cuda.amp.GradScaler,
    *,
    device: torch.device,
    accumulation_steps: int,
    amp: bool,
    gradient_clip_norm: float | None,
    epoch: int,
    is_main: bool,
) -> dict[str, float]:
    """Train one epoch with mathematically correct final accumulation group."""

    if accumulation_steps <= 0:
        raise ValueError("accumulation_steps must be positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    number_of_batches = len(loader)  # DataLoader and its samplers are sized.
    progress = tqdm(
        loader,
        total=number_of_batches,
        desc=f"train {epoch:03d}",
        dynamic_ncols=True,
        disable=not is_main,
    )
    for batch_index, (images, targets) in enumerate(progress):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        group_start = (batch_index // accumulation_steps) * accumulation_steps
        group_size = min(accumulation_steps, number_of_batches - group_start)
        is_update = (batch_index - group_start + 1) == group_size
        sync_context = (
            model.no_sync()
            if hasattr(model, "no_sync") and not is_update
            else nullcontext()
        )
        with sync_context:
            with _autocast(device, amp):
                logits = model(images)
                components = criterion.compute_components(logits, targets)
                scaled_loss = components["loss"] / group_size
            scaler.scale(scaled_loss).backward()

        _loss_totals(totals, components, images.shape[0])
        if is_update:
            if gradient_clip_norm is not None and gradient_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scale_before_update = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            # GradScaler skips optimizer.step() when gradients overflow. Keep
            # warmup/cosine indexed by real updates, including after resume.
            if scaler.get_scale() >= scale_before_update:
                scheduler.step()
        if is_main:
            progress.set_postfix(
                loss=f"{float(components['loss'].detach()):.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )
    return _finish_losses(totals)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: Iterable,
    criterion: nn.Module,
    *,
    device: torch.device,
    num_classes: int,
    class_names: list[str] | tuple[str, ...],
    ignore_index: int | None,
    amp: bool,
    compute_boundary: bool = False,
    boundary_tolerance: int = 3,
    description: str = "val",
    is_main: bool = True,
    prediction_callback: Callable[[Tensor, Tensor, Any], None] | None = None,
) -> dict[str, Any]:
    model.eval()
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    metrics = SegmentationMetrics(
        num_classes,
        class_names=class_names,
        ignore_index=ignore_index,
        compute_boundary=compute_boundary,
        boundary_tolerance=boundary_tolerance,
    )
    progress = tqdm(loader, desc=description, dynamic_ncols=True, disable=not is_main)
    for batch in progress:
        if isinstance(batch, dict):
            images, targets = batch["image"], batch["mask"]
        else:
            images, targets = batch
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(images)
            components = criterion.compute_components(logits, targets)
        _loss_totals(totals, components, images.shape[0])
        predictions = logits.argmax(dim=1)
        metrics.update(predictions, targets)
        if prediction_callback is not None:
            prediction_callback(predictions, targets, batch)
    losses = _finish_losses(totals)
    metrics.synchronize_between_processes()
    result = metrics.compute()
    result.update(losses)
    return result
