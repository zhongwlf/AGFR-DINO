"""Parallel ten-class datasets pairing existing img/ with merged mask10/."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

try:  # Pillow >= 9.1
    _BILINEAR = Image.Resampling.BILINEAR
    _NEAREST = Image.Resampling.NEAREST
    _FLIP_LEFT_RIGHT = Image.Transpose.FLIP_LEFT_RIGHT
    _FLIP_TOP_BOTTOM = Image.Transpose.FLIP_TOP_BOTTOM
    _ROTATE_90 = Image.Transpose.ROTATE_90
except AttributeError:  # pragma: no cover - compatibility with older Pillow
    _BILINEAR = Image.BILINEAR
    _NEAREST = Image.NEAREST
    _FLIP_LEFT_RIGHT = Image.FLIP_LEFT_RIGHT
    _FLIP_TOP_BOTTOM = Image.FLIP_TOP_BOTTOM
    _ROTATE_90 = Image.ROTATE_90


@dataclass(frozen=True)
class SegmentationSample:
    """One strictly paired image/mask sample."""

    key: str
    image_path: Path
    mask_path: Path


def _normalise_size(size: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(size, int):
        if size <= 0:
            raise ValueError("crop_size must be positive")
        return size, size
    if len(size) != 2:
        raise ValueError("crop_size must be an int or (height, width)")
    height, width = int(size[0]), int(size[1])
    if height <= 0 or width <= 0:
        raise ValueError("crop_size values must be positive")
    return height, width


def _index_images(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    indexed: dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative = path.relative_to(directory)
        key = relative.with_suffix("").as_posix()
        if key in indexed:
            raise ValueError(
                f"Duplicate sample key {key!r} in {directory}: "
                f"{indexed[key].name!r} and {path.name!r}"
            )
        indexed[key] = path
    if not indexed:
        raise RuntimeError(f"No supported image files found in {directory}")
    return indexed


def _strict_pairs(image_dir: Path, mask_dir: Path) -> list[SegmentationSample]:
    images = _index_images(image_dir)
    masks = _index_images(mask_dir)
    image_keys, mask_keys = set(images), set(masks)
    image_only = sorted(image_keys - mask_keys)
    mask_only = sorted(mask_keys - image_keys)
    if image_only or mask_only:
        def preview(values: list[str]) -> str:
            head = ", ".join(values[:8])
            return head + (f", ... ({len(values)} total)" if len(values) > 8 else "")

        details = []
        if image_only:
            details.append(f"without masks: {preview(image_only)}")
        if mask_only:
            details.append(f"without images: {preview(mask_only)}")
        raise RuntimeError("Image/mask pairing is not one-to-one; " + "; ".join(details))
    return [SegmentationSample(key, images[key], masks[key]) for key in sorted(image_keys)]


def _rgb_to_normalized_tensor(
    image: Image.Image,
    mean: Sequence[float],
    std: Sequence[float],
) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected an RGB image, got array shape {array.shape}")
    tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
    mean_tensor = tensor.new_tensor(mean).view(3, 1, 1)
    std_tensor = tensor.new_tensor(std).view(3, 1, 1)
    return (tensor - mean_tensor) / std_tensor


def _mask_to_long(mask: Image.Image) -> torch.Tensor:
    if mask.mode not in {"P", "L", "I", "I;16", "I;16L", "I;16B"}:
        raise ValueError(
            f"Mask must store class indices (P/L/I mode), got mode {mask.mode!r}. "
            "Do not pass an RGB visualization mask to the training dataset."
        )
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2-D class-index mask, got shape {array.shape}")
    return torch.from_numpy(np.array(array, dtype=np.int64, copy=True))


def _jitter_rgb(
    image: Image.Image,
    brightness: float,
    contrast: float,
    saturation: float,
    hue: float,
) -> Image.Image:
    operations: list[tuple[str, float]] = []
    if brightness > 0:
        operations.append(("brightness", random.uniform(max(0.0, 1.0 - brightness), 1.0 + brightness)))
    if contrast > 0:
        operations.append(("contrast", random.uniform(max(0.0, 1.0 - contrast), 1.0 + contrast)))
    if saturation > 0:
        operations.append(("saturation", random.uniform(max(0.0, 1.0 - saturation), 1.0 + saturation)))
    if hue > 0:
        operations.append(("hue", random.uniform(-hue, hue)))
    random.shuffle(operations)

    for operation, factor in operations:
        if operation == "brightness":
            image = ImageEnhance.Brightness(image).enhance(factor)
        elif operation == "contrast":
            image = ImageEnhance.Contrast(image).enhance(factor)
        elif operation == "saturation":
            image = ImageEnhance.Color(image).enhance(factor)
        else:
            hsv = np.array(image.convert("HSV"), dtype=np.uint8, copy=True)
            shift = int(round(factor * 255.0))
            hsv[..., 0] = (hsv[..., 0].astype(np.int16) + shift) % 256
            image = Image.fromarray(hsv, mode="HSV").convert("RGB")
    return image


class SegmentationDataset(Dataset):
    """Strictly paired semantic segmentation dataset.

    Expected layout is ``root/{train,val,test}/{img,mask10}``.  Training applies
    the shared geometric protocol requested by the experiment: random scale,
    crop/pad, horizontal/vertical flips, and a probabilistic multiple-of-90-
    degree rotation.  Probabilistic color jitter is applied to the image only.
    Validation and test samples are not resized or randomly transformed.

    By default ``__getitem__`` returns ``(image, mask)``.  With
    ``return_meta=True`` it returns a dictionary containing tensors plus stable
    sample metadata, which is useful during test-time export.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        training: bool | None = None,
        crop_size: int | Sequence[int] = 512,
        scale_range: Sequence[float] = (0.75, 1.5),
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.5,
        rotate90: bool = True,
        rotate90_probability: float = 0.5,
        color_jitter: Sequence[float] = (0.2, 0.2, 0.2, 0.05),
        color_jitter_probability: float = 0.5,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
        num_classes: int = 10,
        ignore_index: int | None = 255,
        image_pad_value: int | Sequence[int] = 0,
        validate_labels: bool = True,
        return_meta: bool = False,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.split = str(split)
        split_dir = self.root / self.split
        self.samples = _strict_pairs(split_dir / "img", split_dir / "mask10")
        self.training = self.split.lower() == "train" if training is None else bool(training)
        self.crop_size = _normalise_size(crop_size)

        if len(scale_range) != 2:
            raise ValueError("scale_range must contain (minimum, maximum)")
        self.scale_range = float(scale_range[0]), float(scale_range[1])
        if self.scale_range[0] <= 0 or self.scale_range[0] > self.scale_range[1]:
            raise ValueError("scale_range must satisfy 0 < minimum <= maximum")
        for name, probability in (
            ("horizontal_flip_prob", horizontal_flip_prob),
            ("vertical_flip_prob", vertical_flip_prob),
        ):
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        self.horizontal_flip_prob = float(horizontal_flip_prob)
        self.vertical_flip_prob = float(vertical_flip_prob)
        self.rotate90 = bool(rotate90)
        if not 0.0 <= rotate90_probability <= 1.0:
            raise ValueError("rotate90_probability must be in [0, 1]")
        self.rotate90_probability = float(rotate90_probability)
        if self.rotate90 and self.crop_size[0] != self.crop_size[1]:
            raise ValueError("90-degree augmentation requires a square crop_size")

        if len(color_jitter) != 4:
            raise ValueError("color_jitter must be (brightness, contrast, saturation, hue)")
        self.color_jitter = tuple(float(value) for value in color_jitter)
        if any(value < 0 for value in self.color_jitter[:3]):
            raise ValueError("brightness, contrast, and saturation jitter must be non-negative")
        if not 0.0 <= self.color_jitter[3] <= 0.5:
            raise ValueError("hue jitter must be in [0, 0.5]")
        if not 0.0 <= color_jitter_probability <= 1.0:
            raise ValueError("color_jitter_probability must be in [0, 1]")
        self.color_jitter_probability = float(color_jitter_probability)

        if len(mean) != 3 or len(std) != 3 or any(float(value) <= 0 for value in std):
            raise ValueError("mean/std must each have three values and std must be positive")
        self.mean = tuple(float(value) for value in mean)
        self.std = tuple(float(value) for value in std)
        self.num_classes = int(num_classes)
        if self.num_classes <= 1:
            raise ValueError("num_classes must be greater than one")
        self.ignore_index = None if ignore_index is None else int(ignore_index)
        self.mask_pad_value = 0 if self.ignore_index is None else self.ignore_index
        self.image_pad_value = image_pad_value
        self.validate_labels = bool(validate_labels)
        self.return_meta = bool(return_meta)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        scale = random.uniform(*self.scale_range)
        width, height = image.size
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        image = image.resize((resized_width, resized_height), resample=_BILINEAR)
        mask = mask.resize((resized_width, resized_height), resample=_NEAREST)

        crop_height, crop_width = self.crop_size
        pad_width = max(0, crop_width - resized_width)
        pad_height = max(0, crop_height - resized_height)
        if pad_width or pad_height:
            left = random.randint(0, pad_width) if pad_width else 0
            top = random.randint(0, pad_height) if pad_height else 0
            border = (left, top, pad_width - left, pad_height - top)
            image = ImageOps.expand(image, border=border, fill=self.image_pad_value)
            mask = ImageOps.expand(mask, border=border, fill=self.mask_pad_value)

        max_x = image.width - crop_width
        max_y = image.height - crop_height
        x = random.randint(0, max_x) if max_x else 0
        y = random.randint(0, max_y) if max_y else 0
        box = (x, y, x + crop_width, y + crop_height)
        image, mask = image.crop(box), mask.crop(box)

        if random.random() < self.horizontal_flip_prob:
            image, mask = image.transpose(_FLIP_LEFT_RIGHT), mask.transpose(_FLIP_LEFT_RIGHT)
        if random.random() < self.vertical_flip_prob:
            image, mask = image.transpose(_FLIP_TOP_BOTTOM), mask.transpose(_FLIP_TOP_BOTTOM)
        if self.rotate90 and random.random() < self.rotate90_probability:
            for _ in range(random.randrange(4)):
                image, mask = image.transpose(_ROTATE_90), mask.transpose(_ROTATE_90)

        if random.random() < self.color_jitter_probability:
            image = _jitter_rgb(image, *self.color_jitter)
        return image, mask

    def _validate_mask(self, mask: torch.Tensor, sample: SegmentationSample) -> None:
        valid = (mask >= 0) & (mask < self.num_classes)
        if self.ignore_index is not None:
            valid |= mask == self.ignore_index
        if not bool(valid.all()):
            invalid_values = torch.unique(mask[~valid]).tolist()
            raise ValueError(
                f"Mask {sample.mask_path} contains invalid class IDs {invalid_values}; "
                f"expected 0..{self.num_classes - 1}"
                + (f" or {self.ignore_index}" if self.ignore_index is not None else "")
            )

    def __getitem__(self, index: int) -> Any:
        sample = self.samples[index]
        with Image.open(sample.image_path) as opened_image:
            image = ImageOps.exif_transpose(opened_image).convert("RGB")
        with Image.open(sample.mask_path) as opened_mask:
            mask = opened_mask.copy()

        if image.size != mask.size:
            raise ValueError(
                f"Image/mask size mismatch for {sample.key}: image={image.size}, mask={mask.size}"
            )
        original_size = (image.height, image.width)
        if self.training:
            image, mask = self._augment(image, mask)

        image_tensor = _rgb_to_normalized_tensor(image, self.mean, self.std)
        mask_tensor = _mask_to_long(mask)
        if self.validate_labels:
            self._validate_mask(mask_tensor, sample)

        if not self.return_meta:
            return image_tensor, mask_tensor
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "name": Path(sample.key).name,
            "key": sample.key,
            "original_size": original_size,
            "image_path": str(sample.image_path),
            "mask_path": str(sample.mask_path),
        }


class InferenceImageDataset(Dataset):
    """Deterministic RGB loader for an image file or directory.

    Images are kept at their native size.  Use a batch size of one when input
    sizes differ, or perform sliding-window inference in the caller.
    """

    def __init__(
        self,
        source: str | Path,
        *,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        self.source = Path(source).expanduser().resolve()
        if self.source.is_file():
            if self.source.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported image extension: {self.source.suffix}")
            self.paths = [self.source]
            self.base = self.source.parent
        elif self.source.is_dir():
            self.paths = sorted(
                path
                for path in self.source.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            self.base = self.source
        else:
            raise FileNotFoundError(f"Inference source does not exist: {self.source}")
        if not self.paths:
            raise RuntimeError(f"No supported images found in {self.source}")
        seen_keys: dict[str, Path] = {}
        for path in self.paths:
            key = path.relative_to(self.base).with_suffix("").as_posix()
            if key in seen_keys:
                raise ValueError(
                    f"Inference files map to the same output key {key!r}: "
                    f"{seen_keys[key]} and {path}"
                )
            seen_keys[key] = path
        self.mean = tuple(float(value) for value in mean)
        self.std = tuple(float(value) for value in std)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.paths[index]
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        return {
            "image": _rgb_to_normalized_tensor(image, self.mean, self.std),
            "name": path.stem,
            "key": path.relative_to(self.base).with_suffix("").as_posix(),
            "original_size": (image.height, image.width),
            "image_path": str(path),
        }
