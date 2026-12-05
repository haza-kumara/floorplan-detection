"""Custom exceptions for U-Net segmentation integration."""

from __future__ import annotations


class SegmentationIntegrationError(Exception):
    """Base exception for segmentation integration errors."""


class InvalidFloorplanImageError(SegmentationIntegrationError, ValueError):
    """Raised when an input floorplan image is missing, corrupted, or invalid."""


class CheckpointNotFoundError(SegmentationIntegrationError, FileNotFoundError):
    """Raised when the specified U-Net checkpoint file cannot be found."""


class ModelArchitectureUnavailableError(SegmentationIntegrationError, ImportError):
    """Raised when ``src.models.unet.UNet`` is unavailable and no model was provided."""


class InvalidCheckpointError(SegmentationIntegrationError, ValueError):
    """Raised when a checkpoint file is corrupted or incompatible with the model."""


class InvalidModelOutputError(SegmentationIntegrationError, ValueError):
    """Raised when U-Net inference produces invalid shapes, channels, or NaN/Inf logits."""
