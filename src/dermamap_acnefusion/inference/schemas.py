"""Versioned public response contracts for preflight and future inference.

These objects describe visible photographic evidence, not a diagnosis.  Metric
physical depth is intentionally impossible to populate from an ordinary RGB
photograph.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dermamap_acnefusion.contracts.ontology import (
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
    ActiveLesionType,
    DeepLesionSuspicion,
    FindingState,
    HardNegativeType,
    PIHBurden,
    PostInflammatoryType,
    PredominantMorphology,
    ScarType,
    SeverityGrade,
    UncertaintyReason,
    pih_burden_index,
    severity_grade_index,
)

PREFLIGHT_SCHEMA_VERSION = "dermamap-image-preflight.1"
ANALYSIS_SCHEMA_VERSION = "dermamap-visible-evidence-response.2"
ERROR_SCHEMA_VERSION = "dermamap-api-error.1"

NormalisedCoordinate = Annotated[float, Field(ge=0.0, le=1.0)]
ModelScore = Annotated[
    float,
    Field(
        ge=0.0,
        le=1.0,
        description="Bounded model score; not a probability or clinical confidence.",
    ),
]


class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AnalysisStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    ABSTAINED = "abstained"


class ResolutionBand(StrEnum):
    LIMITED = "limited"
    STANDARD = "standard"
    HIGH = "high"


class ImageMetadata(ResponseModel):
    encoded_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    encoded_bytes: int = Field(ge=1)
    detected_format: Literal["jpeg", "png", "webp"]
    detected_media_type: Literal["image/jpeg", "image/png", "image/webp"]
    original_width_px: int = Field(ge=1)
    original_height_px: int = Field(ge=1)
    oriented_width_px: int = Field(ge=1)
    oriented_height_px: int = Field(ge=1)
    exif_orientation_applied: bool
    metadata_retained_for_analysis: Literal[False] = False


class ImagePreflightResponse(ResponseModel):
    schema_version: Literal["dermamap-image-preflight.1"] = PREFLIGHT_SCHEMA_VERSION
    accepted: Literal[True] = True
    image: ImageMetadata
    resolution_band: ResolutionBand
    warnings: tuple[str, ...] = ()
    diagnostic_result_produced: Literal[False] = False
    physical_depth_mm: Literal[None] = None


class NormalisedBox(ResponseModel):
    x_min: NormalisedCoordinate
    y_min: NormalisedCoordinate
    x_max: NormalisedCoordinate
    y_max: NormalisedCoordinate

    @model_validator(mode="after")
    def require_positive_area(self) -> NormalisedBox:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("normalised box must have positive width and height")
        return self


class FindingEvidence(ResponseModel):
    finding_id: str = Field(min_length=1, max_length=128)
    state: FindingState
    box: NormalisedBox
    model_score: ModelScore
    active_type: ActiveLesionType | None = None
    post_inflammatory_type: PostInflammatoryType | None = None
    scar_type: ScarType | None = None
    hard_negative_type: HardNegativeType | None = None
    deep_lesion_suspicion: DeepLesionSuspicion = DeepLesionSuspicion.UNCERTAIN
    uncertainty_reasons: tuple[UncertaintyReason, ...] = ()
    physical_depth_mm: Literal[None] = None

    @model_validator(mode="after")
    def enforce_state_specific_subtype(self) -> FindingEvidence:
        populated = {
            "active_type": self.active_type,
            "post_inflammatory_type": self.post_inflammatory_type,
            "scar_type": self.scar_type,
            "hard_negative_type": self.hard_negative_type,
        }
        allowed = {
            FindingState.ACTIVE_ACNE: "active_type",
            FindingState.POST_INFLAMMATORY_CHANGE: "post_inflammatory_type",
            FindingState.SCAR: "scar_type",
            FindingState.MIMIC_OR_NONACNE: "hard_negative_type",
        }.get(self.state)
        wrong = [name for name, value in populated.items() if value is not None and name != allowed]
        if wrong:
            raise ValueError(f"subtype fields do not match state: {', '.join(sorted(wrong))}")
        return self


class FindingSummary(ResponseModel):
    visible_candidate_count: int = Field(ge=0)
    active_acne_candidate_count: int = Field(ge=0)
    resolving_lesion_candidate_count: int = Field(ge=0)
    post_inflammatory_candidate_count: int = Field(ge=0)
    scar_candidate_count: int = Field(ge=0)
    mimic_or_nonacne_candidate_count: int = Field(ge=0)
    uncertain_candidate_count: int = Field(ge=0)


class RegionFinding(ResponseModel):
    """Findings grouped by approximate face region.

    The region is derived geometrically from where a finding sits in the
    frame, not from a supervised anatomical head, which is why the field is
    named ``approximate_region``. It orients the reader; it is not a
    localisation claim.
    """

    approximate_region: Literal[
        "forehead",
        "left_cheek",
        "right_cheek",
        "nose_perioral",
        "chin",
    ]
    finding_count: int = Field(ge=0)
    active_acne_count: int = Field(ge=0)
    post_inflammatory_count: int = Field(ge=0)


class LesionTypeCount(ResponseModel):
    """One morphology class with its count and estimated size distribution."""

    lesion_class: str = Field(min_length=1, max_length=64)
    display_name: str = Field(min_length=1, max_length=128)
    count: int = Field(ge=0)
    small_count: int = Field(ge=0)
    medium_count: int = Field(ge=0)
    large_count: int = Field(ge=0)


class RegionInvolvement(ResponseModel):
    """Area involvement and field erythema for one facial region.

    Complements the lesion count: counting saturates in confluent disease,
    whereas affected area keeps rising. ``assessable`` is false when too little
    skin was visible to judge, which must not be read as "clear".
    """

    region: str = Field(min_length=1, max_length=32)
    display_name: str = Field(min_length=1, max_length=64)
    assessable: bool
    assessable_fraction: float = Field(ge=0.0, le=1.0)
    affected_area_percent: float = Field(ge=0.0, le=100.0)
    erythema_index: float = Field(ge=0.0)
    erythema_band: Literal["none", "mild", "moderate", "marked"]


class GradingBreakdown(ResponseModel):
    """Transparent, count-derived grading.

    Both scales are computed from the detected counts by a written rule, not by
    a learned model, so a clinician can audit exactly why a grade came out.
    """

    iga_grade: int = Field(ge=0, le=4)
    iga_label: str = Field(min_length=1, max_length=32)
    gags_score: int = Field(ge=0, le=44)
    gags_band: str = Field(min_length=1, max_length=32)
    rationale: str = Field(min_length=1, max_length=500)
    inflammatory_count: int = Field(ge=0)
    comedonal_count: int = Field(ge=0)
    nodule_count: int = Field(ge=0)
    derivation: Literal["rule_based_from_counts"] = "rule_based_from_counts"


class SeverityAssessment(ResponseModel):
    """Case-level ordinal severity evidence from an approved grading release.

    This block appears only when a grading-capable release with a frozen
    evaluation backs it.  It reports photographic evidence on ordinal scales;
    it is not a diagnosis and carries no treatment implication.
    """

    iga_grade: SeverityGrade
    iga_grade_index: int = Field(ge=0, le=4)
    grade_model_score: ModelScore
    pih_burden: PIHBurden
    pih_burden_index: int = Field(ge=0, le=3)
    predominant_morphology: PredominantMorphology
    uncertainty_reasons: tuple[UncertaintyReason, ...] = ()

    @model_validator(mode="after")
    def require_consistent_ordinals(self) -> SeverityAssessment:
        if self.iga_grade_index != severity_grade_index(self.iga_grade):
            raise ValueError("iga_grade_index must equal the ordinal position of iga_grade")
        if self.pih_burden_index != pih_burden_index(self.pih_burden):
            raise ValueError("pih_burden_index must equal the ordinal position of pih_burden")
        return self


class AnalysisResponse(ResponseModel):
    """Future release-bound result contract; not emitted by the null runtime."""

    schema_version: Literal["dermamap-visible-evidence-response.2"] = ANALYSIS_SCHEMA_VERSION
    analysis_id: str = Field(min_length=1, max_length=128)
    model_release_id: str = Field(min_length=1, max_length=128)
    ontology_version: Literal["dermamap-indian-acne-visible-evidence.1"] = ONTOLOGY_VERSION
    ontology_fingerprint: str = Field(
        default=ONTOLOGY_FINGERPRINT,
        pattern=r"^[0-9a-f]{64}$",
    )
    status: AnalysisStatus
    image: ImageMetadata
    findings: tuple[FindingEvidence, ...]
    summary: FindingSummary
    severity: SeverityAssessment | None = None
    regions: tuple[RegionFinding, ...] = ()
    lesion_types: tuple[LesionTypeCount, ...] = ()
    region_involvement: tuple[RegionInvolvement, ...] = ()
    grading: GradingBreakdown | None = None
    # The operating point this result was produced at. Recorded so a clinician
    # review can be interpreted later: "12 false positives" means nothing
    # without knowing how sensitive the detector was set.
    detection_sensitivity: float = Field(default=1.0, ge=0.1, le=5.0)
    clinical_accuracy_established: Literal[False] = False
    treatment_recommendation_produced: Literal[False] = False
    physical_depth_mm: Literal[None] = None
    limitations: tuple[str, ...] = ()

    @model_validator(mode="after")
    def require_internally_consistent_summary(self) -> AnalysisResponse:
        finding_ids = [finding.finding_id for finding in self.findings]
        if len(finding_ids) != len(set(finding_ids)):
            raise ValueError("finding_id values must be unique within an analysis")
        expected = {
            "visible_candidate_count": len(self.findings),
            "active_acne_candidate_count": sum(
                finding.state is FindingState.ACTIVE_ACNE for finding in self.findings
            ),
            "resolving_lesion_candidate_count": sum(
                finding.state is FindingState.RESOLVING_LESION for finding in self.findings
            ),
            "post_inflammatory_candidate_count": sum(
                finding.state is FindingState.POST_INFLAMMATORY_CHANGE for finding in self.findings
            ),
            "scar_candidate_count": sum(
                finding.state is FindingState.SCAR for finding in self.findings
            ),
            "mimic_or_nonacne_candidate_count": sum(
                finding.state is FindingState.MIMIC_OR_NONACNE for finding in self.findings
            ),
            "uncertain_candidate_count": sum(
                finding.state is FindingState.UNCERTAIN for finding in self.findings
            ),
        }
        actual = self.summary.model_dump()
        if actual != expected:
            raise ValueError("finding summary must be derived exactly from findings")
        if self.status is AnalysisStatus.ABSTAINED and self.findings:
            raise ValueError("an abstained analysis cannot contain findings")
        if self.status is AnalysisStatus.ABSTAINED and self.severity is not None:
            raise ValueError("an abstained analysis cannot carry a severity assessment")
        return self


class ApiErrorDetail(ResponseModel):
    schema_version: Literal["dermamap-api-error.1"] = ERROR_SCHEMA_VERSION
    code: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=1000)
    retryable: bool = False
    findings: tuple[FindingEvidence, ...] = ()
    physical_depth_mm: Literal[None] = None
