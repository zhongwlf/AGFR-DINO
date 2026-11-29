"""Offline D0-A definitions and dense feature extraction helpers.

Deliberately independent of the existing model factory, training and inference.
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SPECS = {
    "dinov2_vitb14": dict(family="dinov2", entry="dinov2_vitb14", filename="dinov2_vitb14_pretrain.pth", patch=14, channels=768, subdir="dinov2_vitb14"),
    "dinov2_vitb14_reg": dict(family="dinov2", entry="dinov2_vitb14_reg", filename="dinov2_vitb14_reg4_pretrain.pth", patch=14, channels=768, subdir="dinov2_vitb14"),
    "dinov2_vitl14_reg": dict(family="dinov2", entry="dinov2_vitl14_reg", filename="dinov2_vitl14_reg4_pretrain.pth", patch=14, channels=1024, subdir="dinov2_vitl14"),
    "dinov3_vitb16": dict(family="dinov3", entry="dinov3_vitb16", filename="dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth", patch=16, channels=768, subdir="dinov3_vitb16"),
    "dinov3_vitl16": dict(family="dinov3", entry="dinov3_vitl16", filename="dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", patch=16, channels=1024, subdir="dinov3_vitl16"),
    "dinov3_vitl16_sat493m": dict(family="dinov3", entry="dinov3_vitl16", filename="dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth", patch=16, channels=1024, subdir="dinov3_vitl16", mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143)),
    "dinov3_convnext_tiny": dict(family="dinov3", entry="dinov3_convnext_tiny", filename="dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth", patch=32, channels=768, subdir="dinov3_convnext_tiny"),
}
BASELINES = ("deeplabv3plus_r50", "segformer_mit_b2", "upernet_swin_b", "unetformer_r18", "sam2msnet", "sffnet")
CLASSES = ("background", "forest", "grassland", "asphalt_road", "concrete_road", "building", "offroad_road", "water", "sand", "ice_snow")


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def public_url(spec):
    return f"https://dl.fbaipublicfiles.com/{spec['family']}/{spec['subdir']}/{spec['filename']}"


def construct_model(name, source_root):
    """Official architecture only; used by build_model and synthetic smoke tests."""
    import importlib
    import torch
    spec = SPECS[name]
    directory = Path(source_root) / spec["family"]
    if not (directory / spec["family"] / "hub" / "backbones.py").is_file():
        raise FileNotFoundError(f"Missing local source for {name}; run prepare_dino_weights.py first")
    # The official inference submodules do not need the training dependencies.
    sys.path.insert(0, str(directory.resolve()))
    # Torch 2.1's optional ONNX import discovers an incompatible globally
    # installed Transformers. It is not used by these official backbones.
    absent = object()
    previous = sys.modules.get("transformers", absent)
    sys.modules["transformers"] = None
    try:
        module = importlib.import_module(spec["family"] + ".hub.backbones")
        kwargs = {"pretrained": False}
        if name == "dinov3_vitl16_sat493m":
            kwargs["weights"] = module.Weights.SAT493M
        model = getattr(module, spec["entry"])(**kwargs)
    finally:
        if previous is absent:
            sys.modules.pop("transformers", None)
        else:
            sys.modules["transformers"] = previous
    return model.eval().requires_grad_(False)


def build_model(name, weight_root, source_root):
    """Offline strict loading. Extraction NEVER uses a randomly initialized model."""
    import torch
    path = Path(weight_root) / SPECS[name]["filename"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing local weights for {name}: {path}")
    model = construct_model(name, source_root)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    return model


def dense_features(model, images):
    """Last normalized spatial layer/stage, excluding CLS and registers."""
    features = model.get_intermediate_layers(images, n=1, reshape=True, norm=True)[0]
    if features.ndim != 4:
        raise ValueError("Expected normalized NCHW patch/stage features")
    return features


def prepare_image(path, spec):
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB")).copy()
    image = torch.from_numpy(array).permute(2, 0, 1).float().div_(255)
    height, width = image.shape[-2:]
    stride = spec["patch"]
    bottom, right = (-height) % stride, (-width) % stride
    # Pad RGB before normalization. Original image coordinates are unchanged.
    image = F.pad(image, (0, right, 0, bottom), mode="replicate")
    mean = torch.tensor(spec.get("mean", MEAN)).view(3, 1, 1)
    std = torch.tensor(spec.get("std", STD)).view(3, 1, 1)
    return (image - mean) / std, (height, width)


def sample_vectors(features, points, padded_hw):
    import torch
    import torch.nn.functional as F
    height, width = padded_hw
    grid = [[2 * (p["x"] + .5) / width - 1, 2 * (p["y"] + .5) / height - 1] for p in points]
    grid = torch.tensor(grid, dtype=torch.float32, device=features.device).view(1, -1, 1, 2)
    return F.grid_sample(features.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, :, 0].T.cpu().numpy()
