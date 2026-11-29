"""Streaming semantic-segmentation metrics with optional boundary F1."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _safe_ratio(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    result = torch.full_like(numerator, float("nan"), dtype=torch.float64)
    valid = denominator > 0
    result[valid] = numerator[valid].double() / denominator[valid].double()
    return result


def _optional_float(value: torch.Tensor | float) -> float | None:
    number = float(value)
    return number if number == number else None  # NaN-safe and JSON-friendly.


def _nanmean(values: torch.Tensor) -> float | None:
    valid = ~torch.isnan(values)
    if not bool(valid.any()):
        return None
    return float(values[valid].mean())


class SegmentationMetrics:
    """Accumulate a target-row/prediction-column confusion matrix.

    ``update`` accepts either raw logits/probabilities or integer predictions.
    Metrics use dataset-level accumulated counts rather than averaging batches.
    Boundary F1 is opt-in because it requires additional per-class morphology.
    Tolerance is measured with an Euclidean disk of the requested pixel radius.
    """

    def __init__(
        self,
        num_classes: int,
        *,
        class_names: Sequence[str] | None = None,
        ignore_index: int | None = 255,
        compute_boundary: bool = False,
        boundary_tolerance: int = 3,
    ) -> None:
        if num_classes <= 1:
            raise ValueError("num_classes must be greater than one")
        if class_names is not None and len(class_names) != num_classes:
            raise ValueError(f"Expected {num_classes} class names, got {len(class_names)}")
        if boundary_tolerance < 0:
            raise ValueError("boundary_tolerance must be non-negative")
        self.num_classes = int(num_classes)
        self.class_names = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]
        self.ignore_index = None if ignore_index is None else int(ignore_index)
        self.compute_boundary = bool(compute_boundary)
        self.boundary_tolerance = int(boundary_tolerance)
        self.reset()

    def reset(self) -> None:
        self.confusion_matrix = torch.zeros((self.num_classes, self.num_classes), dtype=torch.int64)
        self.boundary_pred_matched = torch.zeros(self.num_classes, dtype=torch.int64)
        self.boundary_target_matched = torch.zeros(self.num_classes, dtype=torch.int64)
        self.boundary_pred_total = torch.zeros(self.num_classes, dtype=torch.int64)
        self.boundary_target_total = torch.zeros(self.num_classes, dtype=torch.int64)

    def _maps(self, prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prediction = torch.as_tensor(prediction).detach()
        target = torch.as_tensor(target).detach()
        if target.ndim == 4 and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim == 2:
            target = target.unsqueeze(0)

        if prediction.ndim == 4:
            if prediction.shape[1] != self.num_classes:
                raise ValueError(f"Expected {self.num_classes} prediction channels")
            prediction = prediction.argmax(dim=1)
        elif prediction.ndim == 3 and target.ndim == 3:
            if prediction.shape != target.shape:
                if target.shape[0] == 1 and prediction.shape[0] == self.num_classes:
                    prediction = prediction.argmax(dim=0, keepdim=True)
                else:
                    raise ValueError("Prediction and target shapes do not match")
        elif prediction.ndim == 2:
            prediction = prediction.unsqueeze(0)
        else:
            raise ValueError("prediction must be [B,C,H,W], [C,H,W], [B,H,W], or [H,W]")

        if target.ndim != 3 or prediction.ndim != 3 or prediction.shape != target.shape:
            raise ValueError(
                f"Prediction/target maps must match, got {tuple(prediction.shape)} and {tuple(target.shape)}"
            )
        return prediction.long(), target.long()

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        prediction, target = self._maps(prediction, target)
        valid_target = (target >= 0) & (target < self.num_classes)
        if self.ignore_index is not None:
            unexpected = ~valid_target & (target != self.ignore_index)
        else:
            unexpected = ~valid_target
        if bool(unexpected.any()):
            values = torch.unique(target[unexpected]).cpu().tolist()
            raise ValueError(f"Target contains invalid class IDs: {values}")
        invalid_prediction = valid_target & ((prediction < 0) | (prediction >= self.num_classes))
        if bool(invalid_prediction.any()):
            values = torch.unique(prediction[invalid_prediction]).cpu().tolist()
            raise ValueError(f"Prediction contains invalid class IDs: {values}")

        flat_target = target[valid_target].to(device="cpu")
        flat_prediction = prediction[valid_target].to(device="cpu")
        if flat_target.numel():
            encoded = flat_target * self.num_classes + flat_prediction
            counts = torch.bincount(encoded, minlength=self.num_classes ** 2)
            self.confusion_matrix += counts.reshape(self.num_classes, self.num_classes)
        if self.compute_boundary:
            # Keep morphology on the prediction device (normally CUDA); only
            # the tiny per-class counts are transferred back to CPU.
            self._update_boundary(prediction, target, valid_target)

    @staticmethod
    def _boundary_pixels(labels: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        boundary = torch.zeros_like(valid)
        horizontal = valid[:, :, :-1] & valid[:, :, 1:]
        horizontal &= labels[:, :, :-1] != labels[:, :, 1:]
        boundary[:, :, :-1] |= horizontal
        boundary[:, :, 1:] |= horizontal
        vertical = valid[:, :-1, :] & valid[:, 1:, :]
        vertical &= labels[:, :-1, :] != labels[:, 1:, :]
        boundary[:, :-1, :] |= vertical
        boundary[:, 1:, :] |= vertical
        return boundary

    def _dilate(self, boundaries: torch.Tensor) -> torch.Tensor:
        if self.boundary_tolerance == 0:
            return boundaries
        radius = self.boundary_tolerance
        coordinates = torch.arange(
            -radius,
            radius + 1,
            dtype=torch.float32,
            device=boundaries.device,
        )
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        disk = ((xx.square() + yy.square()) <= radius ** 2).float()
        kernels = disk.view(1, 1, *disk.shape).repeat(self.num_classes, 1, 1, 1)
        dilated = F.conv2d(
            boundaries.float(),
            kernels,
            padding=radius,
            groups=self.num_classes,
        )
        return dilated > 0

    def _update_boundary(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
    ) -> None:
        prediction_boundary = self._boundary_pixels(prediction, valid)
        target_boundary = self._boundary_pixels(target, valid)
        classes = torch.arange(
            self.num_classes, device=prediction.device
        ).view(1, self.num_classes, 1, 1)
        pred_by_class = prediction.unsqueeze(1) == classes
        target_by_class = target.unsqueeze(1) == classes
        pred_by_class &= prediction_boundary.unsqueeze(1)
        target_by_class &= target_boundary.unsqueeze(1)
        dilated_prediction = self._dilate(pred_by_class)
        dilated_target = self._dilate(target_by_class)
        dims = (0, 2, 3)
        self.boundary_pred_matched += (
            (pred_by_class & dilated_target).sum(dims).long().cpu()
        )
        self.boundary_target_matched += (
            (target_by_class & dilated_prediction).sum(dims).long().cpu()
        )
        self.boundary_pred_total += pred_by_class.sum(dims).long().cpu()
        self.boundary_target_total += target_by_class.sum(dims).long().cpu()

    def synchronize_between_processes(self) -> None:
        """All-reduce counts when torch.distributed is initialized."""
        if not dist.is_available() or not dist.is_initialized():
            return
        backend = dist.get_backend()
        device = torch.device("cuda", torch.cuda.current_device()) if backend == "nccl" else torch.device("cpu")
        names = ["confusion_matrix"]
        if self.compute_boundary:
            names.extend(
                [
                    "boundary_pred_matched",
                    "boundary_target_matched",
                    "boundary_pred_total",
                    "boundary_target_total",
                ]
            )
        for name in names:
            reduced = getattr(self, name).to(device)
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            setattr(self, name, reduced.cpu())

    def state_dict(self) -> dict[str, torch.Tensor]:
        state = {"confusion_matrix": self.confusion_matrix.clone()}
        if self.compute_boundary:
            state.update(
                boundary_pred_matched=self.boundary_pred_matched.clone(),
                boundary_target_matched=self.boundary_target_matched.clone(),
                boundary_pred_total=self.boundary_pred_total.clone(),
                boundary_target_total=self.boundary_target_total.clone(),
            )
        return state

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        for name in self.state_dict():
            if name not in state:
                raise KeyError(f"Metric state is missing {name!r}")
            expected = getattr(self, name)
            value = torch.as_tensor(state[name], dtype=torch.int64, device="cpu")
            if value.shape != expected.shape:
                raise ValueError(f"Invalid shape for {name}: {tuple(value.shape)}")
            setattr(self, name, value.clone())

    def compute(self) -> dict[str, Any]:
        matrix = self.confusion_matrix.double()
        true_positive = matrix.diag()
        target_total = matrix.sum(dim=1)
        prediction_total = matrix.sum(dim=0)
        union = target_total + prediction_total - true_positive
        iou = _safe_ratio(true_positive, union)
        f1 = _safe_ratio(2.0 * true_positive, target_total + prediction_total)
        accuracy = _safe_ratio(true_positive, target_total)
        precision = _safe_ratio(true_positive, prediction_total)
        total = matrix.sum()
        overall_accuracy = None if total == 0 else float(true_positive.sum() / total)

        boundary_precision = boundary_recall = boundary_f1 = None
        if self.compute_boundary:
            boundary_precision = _safe_ratio(self.boundary_pred_matched, self.boundary_pred_total)
            boundary_recall = _safe_ratio(self.boundary_target_matched, self.boundary_target_total)
            boundary_f1 = torch.full((self.num_classes,), float("nan"), dtype=torch.float64)
            for class_id in range(self.num_classes):
                pred_count = int(self.boundary_pred_total[class_id])
                target_count = int(self.boundary_target_total[class_id])
                if pred_count == 0 and target_count == 0:
                    continue
                p = 0.0 if pred_count == 0 else float(boundary_precision[class_id])
                r = 0.0 if target_count == 0 else float(boundary_recall[class_id])
                boundary_f1[class_id] = 0.0 if p + r == 0 else 2.0 * p * r / (p + r)

        per_class = []
        for class_id, class_name in enumerate(self.class_names):
            values: dict[str, Any] = {
                "id": class_id,
                "name": class_name,
                "support": int(target_total[class_id]),
                "IoU": _optional_float(iou[class_id]),
                "F1": _optional_float(f1[class_id]),
                "Acc": _optional_float(accuracy[class_id]),
                "Precision": _optional_float(precision[class_id]),
            }
            if self.compute_boundary:
                assert boundary_precision is not None and boundary_recall is not None and boundary_f1 is not None
                values.update(
                    BoundaryPrecision=_optional_float(boundary_precision[class_id]),
                    BoundaryRecall=_optional_float(boundary_recall[class_id]),
                    BoundaryF1=_optional_float(boundary_f1[class_id]),
                )
            per_class.append(values)

        result: dict[str, Any] = {
            "mIoU": _nanmean(iou),
            "mF1": _nanmean(f1),
            "mAcc": _nanmean(accuracy),
            "OA": overall_accuracy,
            "valid_pixels": int(total),
            "per_class": per_class,
            "confusion_matrix": self.confusion_matrix.tolist(),
        }
        if self.compute_boundary:
            assert boundary_f1 is not None
            result["mBoundaryF1"] = _nanmean(boundary_f1)
            result["boundary_tolerance"] = self.boundary_tolerance
        return result
