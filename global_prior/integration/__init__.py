"""Renderer-facing adapters for exporting and correcting GeoSVR states."""

from .correction import (
    CorrectionStats,
    apply_global_correction,
    confidence_fusion,
    prepare_grid_correction,
)
from .adapter import GeoSVRPriorAdapter, scene_to_inference_batch
from .evidence import EvidenceBuffer
from .exporter import VoxelStateExporter

__all__ = [
    "CorrectionStats",
    "EvidenceBuffer",
    "GeoSVRPriorAdapter",
    "VoxelStateExporter",
    "apply_global_correction",
    "confidence_fusion",
    "prepare_grid_correction",
    "scene_to_inference_batch",
]
