"""U-Net segmentation integration package for the material estimation prototype."""

from .correction import (
    apply_brush_stroke,
    apply_correction_mask,
    apply_morphological_cleanup,
    apply_region_correction,
    export_inspection_bundle,
    load_corrected_mask,
    rethreshold_probability,
    validate_binary_mask,
)
from .exceptions import (
    CheckpointNotFoundError,
    InvalidCheckpointError,
    InvalidFloorplanImageError,
    InvalidModelOutputError,
    ModelArchitectureUnavailableError,
    SegmentationIntegrationError,
)
from .integrator import (
    ACCURACY_DISCLAIMER,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_IMAGE_SIZE,
    GEOMETRY_WARNING,
    FloorplanSegmenter,
    clear_model_cache,
    create_segmentation_visualization,
    load_segmentation_model,
    predict_floorplan,
)
from .validation import (
    ImageInput,
    preprocess_for_unet,
    validate_and_load_rgb,
    validate_inference_params,
)

__all__ = [
    "ACCURACY_DISCLAIMER",
    "CheckpointNotFoundError",
    "DEFAULT_CHECKPOINT_PATH",
    "DEFAULT_IMAGE_SIZE",
    "FloorplanSegmenter",
    "GEOMETRY_WARNING",
    "ImageInput",
    "InvalidCheckpointError",
    "InvalidFloorplanImageError",
    "InvalidModelOutputError",
    "ModelArchitectureUnavailableError",
    "SegmentationIntegrationError",
    "apply_brush_stroke",
    "apply_correction_mask",
    "apply_morphological_cleanup",
    "apply_region_correction",
    "clear_model_cache",
    "create_segmentation_visualization",
    "export_inspection_bundle",
    "load_corrected_mask",
    "load_segmentation_model",
    "predict_floorplan",
    "preprocess_for_unet",
    "rethreshold_probability",
    "validate_and_load_rgb",
    "validate_binary_mask",
    "validate_inference_params",
]
