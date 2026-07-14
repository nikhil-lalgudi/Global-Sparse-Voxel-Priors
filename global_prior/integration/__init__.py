"""Renderer-facing adapters for exporting and correcting GeoSVR states."""

from .correction import (
    CorrectionStats,
    apply_global_correction,
    confidence_fusion,
    prepare_grid_correction,
)
from .evidence import EvidenceBuffer
from .exporter import VoxelStateExporter

__all__ = [
    "CorrectionStats",
    "EvidenceBuffer",
    "VoxelStateExporter",
    "apply_global_correction",
    "confidence_fusion",
    "prepare_grid_correction",
]
