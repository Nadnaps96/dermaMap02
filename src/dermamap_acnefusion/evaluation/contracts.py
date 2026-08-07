"""Frozen, image-free contracts for model evaluation.

The objects in this module contain identifiers, labels, normalised geometry,
and scalar model outputs only. They intentionally cannot carry pixels,
treatment advice, or a physical-depth value.
"""

from __future__ import annotations

import math
import re
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dermamap_acnefusion.contracts.ontology import (
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
    STATE_SUBTYPE_FIELD,
    ActiveLesionType,
    AnnotationScope,
    FindingState,
    HardNegativeType,
    PostInflammatoryType,
    ScarType,
)
from dermamap_acnefusion.inference.schemas import NormalisedBox

EVALUATION_CASE_SCHEMA_VERSION = "dermamap.evaluation-case.v1"
EVALUATION_REPORT_SCHEMA_VERSION = "dermamap.evaluation-report.v1"
_SUBGROUP_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SUBGROUP_VALUE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._:+-]{0,127}$")


class EvaluationContractError(ValueError):
    """Raised when metric inputs cannot support the requested endpoint."""


class EvaluationStatus(StrEnum):
    NOT_READY = "not_ready"
    FROZEN = "frozen"


class EvaluationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class ReferenceFinding(EvaluationModel):
    """One adjudicated visible-evidence reference used by evaluation."""

    finding_id: str = Field(min_length=1, max_length=128)
    box: NormalisedBox
    state: FindingState
    active_type: ActiveLesionType | None = None
    post_inflammatory_type: PostInflammatoryType | None = None
    scar_type: ScarType | None = None
    hard_negative_type: HardNegativeType | None = None
    state_assessable: bool = True
    subtype_assessable: bool = True
    count_minimum: int = Field(default=1, ge=1)
    count_maximum: int = Field(default=1, ge=1)
    physical_depth_mm: Literal[None] = None

    @model_validator(mode="after")
    def validate_reference(self) -> ReferenceFinding:
        subtype_fields = {
            "active_type": self.active_type,
            "post_inflammatory_type": self.post_inflammatory_type,
            "scar_type": self.scar_type,
            "hard_negative_type": self.hard_negative_type,
        }
        expected = STATE_SUBTYPE_FIELD[self.state]
        populated = {name for name, value in subtype_fields.items() if value is not None}
        if expected is None and populated:
            raise ValueError(f"{self.state.value} cannot carry a subtype")
        if expected is not None and populated != {expected}:
            raise ValueError(f"{self.state.value} requires only {expected}")
        if self.count_maximum < self.count_minimum:
            raise ValueError("count_maximum cannot be less than count_minimum")
        if not self.state_assessable and self.subtype_assessable:
            raise ValueError("subtype cannot be assessable when finding state is not assessable")
        if self.subtype_assessable and expected is None:
            raise ValueError("subtype_assessable must be false for states without a subtype")
        return self

    @property
    def subtype(self) -> str | None:
        field_name = STATE_SUBTYPE_FIELD[self.state]
        if field_name is None:
            return None
        value = getattr(self, field_name)
        return None if value is None else value.value


class PredictedFinding(EvaluationModel):
    """One release-bound model prediction, represented without image data."""

    finding_id: str = Field(min_length=1, max_length=128)
    box: NormalisedBox
    model_score: float = Field(ge=0.0, le=1.0)
    state_score: float | None = Field(default=None, ge=0.0, le=1.0)
    subtype_score: float | None = Field(default=None, ge=0.0, le=1.0)
    state: FindingState
    active_type: ActiveLesionType | None = None
    post_inflammatory_type: PostInflammatoryType | None = None
    scar_type: ScarType | None = None
    hard_negative_type: HardNegativeType | None = None
    ignored_by_frozen_mask: bool = False
    physical_depth_mm: Literal[None] = None

    @field_validator("model_score", "state_score", "subtype_score")
    @classmethod
    def finite_score(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("prediction scores must be finite")
        return value

    @model_validator(mode="after")
    def validate_prediction(self) -> PredictedFinding:
        subtype_fields = {
            "active_type": self.active_type,
            "post_inflammatory_type": self.post_inflammatory_type,
            "scar_type": self.scar_type,
            "hard_negative_type": self.hard_negative_type,
        }
        expected = STATE_SUBTYPE_FIELD[self.state]
        populated = {name for name, value in subtype_fields.items() if value is not None}
        if expected is None and populated:
            raise ValueError(f"{self.state.value} cannot carry a subtype")
        if expected is not None and populated not in (set(), {expected}):
            raise ValueError(f"{self.state.value} can carry only {expected}")
        if self.subtype_score is not None and not populated:
            raise ValueError("subtype_score requires an emitted conditional subtype")
        return self

    @property
    def subtype(self) -> str | None:
        field_name = STATE_SUBTYPE_FIELD[self.state]
        if field_name is None:
            return None
        value = getattr(self, field_name)
        return None if value is None else value.value


class SubgroupAttribute(EvaluationModel):
    """One governed, non-identifying evaluation slice attribute."""

    name: str
    value: str

    @field_validator("name")
    @classmethod
    def valid_name(cls, value: str) -> str:
        if _SUBGROUP_NAME.fullmatch(value) is None:
            raise ValueError("subgroup name must be a canonical snake-case identifier")
        return value

    @field_validator("value")
    @classmethod
    def valid_value(cls, value: str) -> str:
        if _SUBGROUP_VALUE.fullmatch(value) is None:
            raise ValueError("subgroup value contains unsupported characters")
        return value


class EvaluationCase(EvaluationModel):
    """Patient-bound references and predictions for one image.

    FROC and count metrics consume only ``EXHAUSTIVE`` cases. ``PARTIAL`` cases
    may contribute matched classification labels, while ``NOT_ASSESSABLE``
    cases contribute only to abstention reporting.
    """

    schema_version: Literal["dermamap.evaluation-case.v1"] = EVALUATION_CASE_SCHEMA_VERSION
    image_id: str = Field(min_length=1, max_length=256)
    patient_group_id: str = Field(min_length=1, max_length=256)
    annotation_scope: AnnotationScope
    references: tuple[ReferenceFinding, ...] = ()
    predictions: tuple[PredictedFinding, ...] = ()
    abstained: bool = False
    case_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    case_loss: float | None = Field(default=None, ge=0.0, le=1.0)
    subgroups: tuple[SubgroupAttribute, ...] = ()
    physical_depth_mm: Literal[None] = None

    @field_validator("case_confidence", "case_loss")
    @classmethod
    def finite_optional_scalar(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("case confidence and loss must be finite")
        return value

    @model_validator(mode="after")
    def validate_case(self) -> EvaluationCase:
        reference_ids = [item.finding_id for item in self.references]
        prediction_ids = [item.finding_id for item in self.predictions]
        if len(reference_ids) != len(set(reference_ids)):
            raise ValueError("reference finding identifiers must be unique within an image")
        if len(prediction_ids) != len(set(prediction_ids)):
            raise ValueError("prediction finding identifiers must be unique within an image")
        if self.annotation_scope is AnnotationScope.NOT_ASSESSABLE and self.references:
            raise ValueError("not-assessable cases cannot carry supported reference findings")
        if self.abstained and self.predictions:
            raise ValueError("an abstained case cannot carry predictions")
        if (self.case_confidence is None) != (self.case_loss is None):
            raise ValueError("case_confidence and case_loss must be supplied together")
        subgroup_names = [item.name for item in self.subgroups]
        if len(subgroup_names) != len(set(subgroup_names)):
            raise ValueError("subgroup names must be unique within an evaluation case")
        canonical_subgroups = tuple(sorted(self.subgroups, key=lambda item: item.name))
        if self.subgroups != canonical_subgroups:
            raise ValueError("subgroups must be sorted by name")
        return self

    def subgroup_value(self, name: str) -> str | None:
        return next((item.value for item in self.subgroups if item.name == name), None)


class MatchRecord(EvaluationModel):
    image_id: str
    patient_group_id: str
    prediction_id: str
    prediction_score: float
    reference_id: str | None
    intersection_over_union: float = Field(ge=0.0, le=1.0)
    duplicate: bool = False


class LocalizationSummary(EvaluationModel):
    score_threshold: float | None
    intersection_over_union_threshold: float
    assessable_image_count: int = Field(ge=0)
    reference_count: int = Field(ge=0)
    prediction_count: int = Field(ge=0)
    true_positive_count: int = Field(ge=0)
    false_positive_count: int = Field(ge=0)
    false_negative_count: int = Field(ge=0)
    duplicate_count: int = Field(ge=0)
    sensitivity: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    false_positives_per_image: float = Field(ge=0.0)
    matches: tuple[MatchRecord, ...] = ()


class FrocPoint(EvaluationModel):
    target_false_positives_per_image: float = Field(gt=0.0)
    achieved_false_positives_per_image: float = Field(ge=0.0)
    sensitivity: float = Field(ge=0.0, le=1.0)
    score_threshold: float | None


class CountErrorSummary(EvaluationModel):
    case_count: int = Field(ge=0)
    mean_absolute_error: float = Field(ge=0.0)
    root_mean_squared_error: float = Field(ge=0.0)
    mean_signed_error: float
    within_reference_interval_rate: float = Field(ge=0.0, le=1.0)


class PerClassMetrics(EvaluationModel):
    label: str
    support: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)


class ConfusionSummary(EvaluationModel):
    labels: tuple[str, ...]
    matrix: tuple[tuple[int, ...], ...]
    assessable_count: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    per_class: tuple[PerClassMetrics, ...]


class ReliabilityBin(EvaluationModel):
    lower: float = Field(ge=0.0, le=1.0)
    upper: float = Field(ge=0.0, le=1.0)
    count: int = Field(ge=0)
    mean_score: float | None = Field(default=None, ge=0.0, le=1.0)
    observed_frequency: float | None = Field(default=None, ge=0.0, le=1.0)
    absolute_gap: float | None = Field(default=None, ge=0.0, le=1.0)


class CalibrationSummary(EvaluationModel):
    sample_count: int = Field(ge=0)
    brier_score: float = Field(ge=0.0, le=1.0)
    expected_calibration_error: float = Field(ge=0.0, le=1.0)
    maximum_calibration_error: float = Field(ge=0.0, le=1.0)
    bins: tuple[ReliabilityBin, ...]


class RiskCoveragePoint(EvaluationModel):
    requested_coverage: float = Field(gt=0.0, le=1.0)
    achieved_coverage: float = Field(gt=0.0, le=1.0)
    retained_count: int = Field(ge=1)
    selective_risk: float = Field(ge=0.0, le=1.0)
    minimum_retained_confidence: float = Field(ge=0.0, le=1.0)


class AbstentionSummary(EvaluationModel):
    case_count: int = Field(ge=0)
    abstained_count: int = Field(ge=0)
    assessed_count: int = Field(ge=0)
    abstention_rate: float = Field(ge=0.0, le=1.0)
    assessed_risk: float | None = Field(default=None, ge=0.0, le=1.0)


class BootstrapInterval(EvaluationModel):
    point_estimate: float
    lower: float
    upper: float
    confidence_level: float = Field(gt=0.0, lt=1.0)
    resamples: int = Field(ge=1)
    patient_count: int = Field(ge=1)

    @field_validator("point_estimate", "lower", "upper")
    @classmethod
    def finite_interval_values(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("bootstrap interval values must be finite")
        return value


def subtype_labels_for_state(state: FindingState) -> tuple[str, ...]:
    """Return the frozen ontology labels for a conditional subtype head."""

    enum_type: type[StrEnum] | None = {
        FindingState.ACTIVE_ACNE: ActiveLesionType,
        FindingState.POST_INFLAMMATORY_CHANGE: PostInflammatoryType,
        FindingState.SCAR: ScarType,
        FindingState.MIMIC_OR_NONACNE: HardNegativeType,
    }.get(state)
    if enum_type is None:
        return ()
    return tuple(item.value for item in enum_type)


def report_header() -> dict[str, Any]:
    """Return immutable ontology bindings shared by every report."""

    return {
        "schema_version": EVALUATION_REPORT_SCHEMA_VERSION,
        "ontology_version": ONTOLOGY_VERSION,
        "ontology_fingerprint": ONTOLOGY_FINGERPRINT,
        "physical_depth_mm": None,
    }
