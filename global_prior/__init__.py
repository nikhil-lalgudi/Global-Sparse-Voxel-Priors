"""Learning global sparse-voxel priors.

The package is deliberately renderer-agnostic.  GeoSVR-specific access is
isolated in :mod:`global_prior.integration`, while data, graphs, models, and
losses can be tested with ordinary CPU PyTorch.
"""

from .config import ExperimentConfig, load_config

__all__ = ["ExperimentConfig", "load_config"]
__version__ = "0.1.0"
