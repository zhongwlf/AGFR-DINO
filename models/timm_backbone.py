"""Local-only timm weights for SFFNet."""
from pathlib import Path


PRETRAINED_ROOT = Path(__file__).resolve().parents[1] / "Pweight"
TIMM_CHECKPOINTS = {
    "convnext_tiny.in12k_ft_in1k_384": "convnext_tiny.in12k_ft_in1k_384.safetensors",
}


def create_local_timm_backbone(model_name, *, pretrained=True, **kwargs):
    """Use timm's architecture-specific checkpoint filter, without downloads."""
    overlay = None
    checkpoint = None
    if pretrained:
        if model_name not in TIMM_CHECKPOINTS:
            raise ValueError(f"No local pretrained checkpoint configured for {model_name}")
        checkpoint = PRETRAINED_ROOT / TIMM_CHECKPOINTS[model_name]
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing local backbone checkpoint: {checkpoint}. "
                "Place the matching official timm model.safetensors file at this path. "
                "Automatic downloads are disabled."
            )
        overlay = {"file": str(checkpoint), "hf_hub_id": None, "url": ""}
    import timm

    backbone = timm.create_model(
        model_name, pretrained=pretrained, pretrained_cfg_overlay=overlay, **kwargs
    )
    backbone.pretrained_source = str(checkpoint) if checkpoint else None
    return backbone
