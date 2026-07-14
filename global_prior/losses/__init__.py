"""Training objectives for the global sparse-voxel prior."""

from .correction_loss import (
    CorrectionLoss,
    CorrectionRegularizationLoss,
    correction_regularization_loss,
)
from .gate_loss import (
    GateLoss,
    GateSupervisionLoss,
    correction_necessity_target,
    gate_supervision_loss,
    gather_grid_corners,
)
from .grid_loss import (
    GridDensityLoss,
    SharedGridDensityLoss,
    SurfaceWeightedGridLoss,
    aggregate_corner_predictions,
    grid_prediction_from_voxels,
    robust_density_error,
    shared_grid_density_loss,
    surface_importance_weights,
)
from .invariance_loss import (
    AppearanceInvarianceLoss,
    InvarianceLoss,
    appearance_invariance_loss,
    invariance_loss_from_outputs,
)
from .normal_loss import NormalLoss, normal_cosine_loss
from .prior_loss import ComposedPriorLoss, PriorLoss, PriorLossWeights
from .uncertainty_loss import (
    HeteroscedasticUncertaintyLoss,
    UncertaintyLoss,
    heteroscedastic_uncertainty_loss,
)

__all__ = [
    "AppearanceInvarianceLoss",
    "ComposedPriorLoss",
    "CorrectionLoss",
    "CorrectionRegularizationLoss",
    "GateLoss",
    "GateSupervisionLoss",
    "GridDensityLoss",
    "HeteroscedasticUncertaintyLoss",
    "InvarianceLoss",
    "NormalLoss",
    "PriorLoss",
    "PriorLossWeights",
    "SharedGridDensityLoss",
    "SurfaceWeightedGridLoss",
    "UncertaintyLoss",
    "aggregate_corner_predictions",
    "appearance_invariance_loss",
    "correction_necessity_target",
    "correction_regularization_loss",
    "gate_supervision_loss",
    "gather_grid_corners",
    "grid_prediction_from_voxels",
    "heteroscedastic_uncertainty_loss",
    "invariance_loss_from_outputs",
    "normal_cosine_loss",
    "robust_density_error",
    "shared_grid_density_loss",
    "surface_importance_weights",
]

