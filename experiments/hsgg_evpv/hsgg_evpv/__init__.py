"""Training-free local spatial relation verification & active correction (HSGG + EVPV)."""

from .schemas import (
    ClaimVerification,
    ContrastiveRelationScore,
    EntityNode,
    InitialReasoningOutput,
    PairGeometryEvidence,
    PipelineConfig,
    PipelineTrace,
    ReasoningStep,
    RelationEvidence,
    ReobservationResult,
    SpatialQuestion,
    VisualDependencyClaim,
)

__all__ = [
    "ClaimVerification",
    "ContrastiveRelationScore",
    "EntityNode",
    "InitialReasoningOutput",
    "PairGeometryEvidence",
    "PipelineConfig",
    "PipelineTrace",
    "ReasoningStep",
    "RelationEvidence",
    "ReobservationResult",
    "SpatialQuestion",
    "VisualDependencyClaim",
]
