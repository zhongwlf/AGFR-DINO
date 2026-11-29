"""Small, dependency-light utilities shared by train, test, and inference."""

from __future__ import annotations

import csv
import json
import os
import pickle
import random
import types
import uuid
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image


DEFAULT_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),        # background
    (0, 100, 0),      # forest
    (124, 252, 0),    # grass
    (70, 70, 70),     # asphalt road
    (190, 190, 190),  # concrete road
    (220, 20, 60),    # building
    (139, 69, 19),    # dirt road
    (205, 133, 63),   # gravel road
    (0, 120, 255),    # water
    (255, 215, 0),    # sand
    (230, 250, 255),  # ice/snow
)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch without assuming CUDA is available."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn`` compatible with spawn-based Windows workers."""
    del worker_id  # the unique seed is already incorporated by DataLoader
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_dataloader_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def _temporary_sibling(path: Path) -> Path:
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def atomic_torch_save(value: Any, path: str | Path) -> Path:
    """Save a checkpoint then atomically replace the destination on success."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_sibling(destination)
    try:
        # Own the file handle in Python so it is closed even if the native
        # PyTorch ZIP writer fails. On Windows an outstanding native handle
        # otherwise prevents both cleanup and the atomic replacement.
        with temporary.open("wb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


class _PortableCheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        # Checkpoint configs contain native Path objects. Keep foreign paths
        # as pure paths so Linux checkpoints can be restored on Windows too.
        if module == "pathlib":
            if name == "PosixPath" and os.name == "nt":
                return PurePosixPath
            if name == "WindowsPath" and os.name != "nt":
                return PureWindowsPath
        return super().find_class(module, name)


_CHECKPOINT_PICKLE = types.ModuleType("portable_checkpoint_pickle")
_CHECKPOINT_PICKLE.Unpickler = _PortableCheckpointUnpickler
_CHECKPOINT_PICKLE.load = lambda file, **kwargs: _PortableCheckpointUnpickler(file, **kwargs).load()


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    """Restore a trusted project checkpoint, including cross-platform configs."""
    return torch.load(
        Path(path), map_location=map_location,
        pickle_module=_CHECKPOINT_PICKLE, weights_only=False,
    )


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist() if value.ndim else value.detach().cpu().item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def save_json(value: Any, path: str | Path, *, indent: int = 2) -> Path:
    """Atomically write UTF-8 JSON with NumPy/Torch/Path conversion."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_sibling(destination)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(_json_value(value), handle, ensure_ascii=False, indent=indent, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


class CSVLogger:
    """Append dictionaries to a CSV file while enforcing a stable schema."""

    def __init__(self, path: str | Path, fieldnames: Sequence[str] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames) if fieldnames is not None else None
        if self.path.exists() and self.path.stat().st_size:
            with self.path.open("r", encoding="utf-8-sig", newline="") as handle:
                existing = next(csv.reader(handle), None)
            if existing:
                if self.fieldnames is not None and existing != self.fieldnames:
                    raise ValueError(f"Existing CSV header does not match requested schema: {self.path}")
                self.fieldnames = existing

    def log(self, row: Mapping[str, Any]) -> None:
        serialized = {str(key): _json_value(value) for key, value in row.items()}
        if self.fieldnames is None:
            self.fieldnames = list(serialized)
        if set(serialized) != set(self.fieldnames):
            missing = sorted(set(self.fieldnames) - set(serialized))
            extra = sorted(set(serialized) - set(self.fieldnames))
            raise ValueError(f"CSV row schema mismatch; missing={missing}, extra={extra}")
        write_header = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(serialized)
            handle.flush()

    __call__ = log


class JSONLLogger:
    """Append one JSON object per line for structured event logging."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, row: Mapping[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(_json_value(row), ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()

    __call__ = log


class AverageMeter:
    """Sample-weighted scalar average."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float | torch.Tensor, n: int = 1) -> None:
        number = float(value.detach()) if torch.is_tensor(value) else float(value)
        self.total += number * int(n)
        self.count += int(n)

    @property
    def average(self) -> float:
        return self.total / self.count if self.count else 0.0

    @property
    def avg(self) -> float:
        return self.average


def _mask_array(mask: Image.Image | np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(mask, Image.Image):
        array = np.asarray(mask)
    elif torch.is_tensor(mask):
        array = mask.detach().cpu().numpy()
    else:
        array = np.asarray(mask)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(f"mask must be two-dimensional, got shape {array.shape}")
    return array.astype(np.int64, copy=False)


def colorize_mask(
    mask: Image.Image | np.ndarray | torch.Tensor,
    palette: Sequence[Sequence[int]] = DEFAULT_PALETTE,
    *,
    ignore_index: int | None = 255,
    ignore_color: Sequence[int] = (255, 0, 255),
    unknown_color: Sequence[int] = (255, 0, 255),
) -> Image.Image:
    """Convert an integer class map into an RGB Pillow image."""
    labels = _mask_array(mask)
    colors = np.asarray(palette, dtype=np.uint8)
    if colors.ndim != 2 or colors.shape[1] != 3:
        raise ValueError("palette must have shape [classes, 3]")
    output = np.empty((*labels.shape, 3), dtype=np.uint8)
    output[...] = np.asarray(unknown_color, dtype=np.uint8)
    valid = (labels >= 0) & (labels < len(colors))
    output[valid] = colors[labels[valid]]
    if ignore_index is not None:
        output[labels == int(ignore_index)] = np.asarray(ignore_color, dtype=np.uint8)
    return Image.fromarray(output, mode="RGB")


def save_colorized_mask(
    mask: Image.Image | np.ndarray | torch.Tensor,
    path: str | Path,
    palette: Sequence[Sequence[int]] = DEFAULT_PALETTE,
    **kwargs: Any,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    colorize_mask(mask, palette, **kwargs).save(destination)
    return destination


def overlay_mask(
    image: Image.Image | np.ndarray,
    mask: Image.Image | np.ndarray | torch.Tensor,
    palette: Sequence[Sequence[int]] = DEFAULT_PALETTE,
    *,
    alpha: float = 0.5,
    ignore_index: int | None = 255,
) -> Image.Image:
    """Blend a colorized prediction over an RGB image."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    rgb = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"image must have shape [H,W,3], got {rgb.shape}")
    labels = _mask_array(mask)
    if labels.shape != rgb.shape[:2]:
        raise ValueError(f"image and mask sizes differ: {rgb.shape[:2]} vs {labels.shape}")
    colored = np.asarray(colorize_mask(labels, palette, ignore_index=ignore_index), dtype=np.uint8)
    blended = np.round((1.0 - alpha) * rgb.astype(np.float32) + alpha * colored.astype(np.float32))
    if ignore_index is not None:
        blended[labels == int(ignore_index)] = rgb[labels == int(ignore_index)]
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
