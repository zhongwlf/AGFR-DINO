"""Unified model entry points for the segmentation benchmark."""

from .factory import MODEL_NAMES, MODEL_SPECS, build_model, canonical_model_name

__all__ = ["MODEL_NAMES", "MODEL_SPECS", "build_model", "canonical_model_name"]
