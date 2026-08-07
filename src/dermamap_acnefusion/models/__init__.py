"""Clean-room untrained hybrid model components."""

from dermamap_acnefusion.models.contracts import (
    ACTIVE_TYPE_ORDER,
    HARD_NEGATIVE_TYPE_ORDER,
    POST_INFLAMMATORY_TYPE_ORDER,
    REGION_ORDER,
    SCAR_TYPE_ORDER,
    STATE_ORDER,
    UNCERTAINTY_REASON_ORDER,
    CandidateSites,
    GatedSubtypeLogits,
    HybridInputBatch,
    HybridRawOutput,
    TensorContractError,
    gate_subtype_logits,
)
from dermamap_acnefusion.models.encoders import (
    ConvGlobalContextEncoder,
    GlobalContextEncoder,
    NativeTileEncoder,
)
from dermamap_acnefusion.models.hybrid import HybridAcneFusion, HybridModelConfig

__all__ = [
    "ACTIVE_TYPE_ORDER",
    "HARD_NEGATIVE_TYPE_ORDER",
    "POST_INFLAMMATORY_TYPE_ORDER",
    "REGION_ORDER",
    "SCAR_TYPE_ORDER",
    "STATE_ORDER",
    "UNCERTAINTY_REASON_ORDER",
    "CandidateSites",
    "ConvGlobalContextEncoder",
    "GatedSubtypeLogits",
    "GlobalContextEncoder",
    "HybridAcneFusion",
    "HybridInputBatch",
    "HybridModelConfig",
    "HybridRawOutput",
    "NativeTileEncoder",
    "TensorContractError",
    "gate_subtype_logits",
]
