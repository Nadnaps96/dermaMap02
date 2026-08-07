"""Validation and fingerprinting for the frozen evaluation policy."""

from __future__ import annotations

import hashlib
import json
import math
import re
import stat
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dermamap_acnefusion.contracts.ontology import (
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
    FindingState,
)

from .contracts import EvaluationContractError, EvaluationStatus

EVALUATION_CONFIG_SCHEMA_VERSION: Final = "dermamap.frozen-evaluation-config.v1"
MAX_EVALUATION_CONFIG_BYTES: Final = 256 * 1024
REQUIRED_FROZEN_COMPONENTS: Final = (
    "weights",
    "preprocessing",
    "postprocessing",
    "thresholds",
    "calibration",
    "prompts",
    "ontology",
    "source_manifests",
)
_SUBGROUP_FIELD = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


class BootstrapPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    unit: Literal["patient"] = "patient"
    resamples: int = Field(default=2000, ge=200, le=100_000)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)
    seed: int = Field(default=20260724, ge=0, le=2**63 - 1)

    @field_validator("confidence_level")
    @classmethod
    def finite_confidence(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("bootstrap confidence_level must be finite")
        return value


class GradingEvaluationPolicy(BaseModel):
    """Preregistered acceptance criteria for the case-level IGA grading claim.

    The primary measure is fixed before the locked test is opened: patient-level
    within-one-grade agreement against the adjudicated clinician grade, with a
    patient-bootstrapped confidence interval, reported alongside quadratic
    weighted kappa and exact agreement.  Tone-band slices below the minimum
    case count are suppressed rather than reported.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    primary_measure: Literal["within_one_iga_agreement_patient_level"] = (
        "within_one_iga_agreement_patient_level"
    )
    acceptance_within_one_agreement_minimum: float = Field(default=0.85, gt=0.0, le=1.0)
    acceptance_applies_to: Literal["bootstrap_point_estimate"] = "bootstrap_point_estimate"
    grade_count: Literal[5] = 5
    report_quadratic_weighted_kappa: Literal[True] = True
    report_exact_agreement: Literal[True] = True
    report_confusion_matrix: Literal[True] = True
    report_inter_rater_kappa_ceiling: Literal[True] = True
    tone_band_field: Literal["skin_tone_bin"] = "skin_tone_bin"
    minimum_subgroup_cases: int = Field(default=10, ge=1, le=1_000_000)

    @field_validator("acceptance_within_one_agreement_minimum")
    @classmethod
    def finite_acceptance(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("acceptance threshold must be finite")
        return value


class FrozenEvaluationConfig(BaseModel):
    """Complete metric policy.

    A syntactically valid ``not_ready`` document can be checked into source
    control. Report generation is blocked until status is ``frozen``, every
    dependency receipt is present, and the operating threshold is explicit.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["dermamap.frozen-evaluation-config.v1"] = (
        EVALUATION_CONFIG_SCHEMA_VERSION
    )
    status: EvaluationStatus
    requires_frozen: tuple[str, ...]
    dependency_receipts: dict[str, str] = Field(default_factory=dict)
    ontology_version: Literal["dermamap-indian-acne-visible-evidence.1"] = ONTOLOGY_VERSION
    ontology_fingerprint: str = Field(
        default=ONTOLOGY_FINGERPRINT,
        pattern=r"^[0-9a-f]{64}$",
    )
    primary_localization_measure: Literal["froc_sensitivity_at_fixed_fp_per_image"]
    froc_selection_rule: Literal["maximum_observed_sensitivity_under_fp_cap"] = (
        "maximum_observed_sensitivity_under_fp_cap"
    )
    fp_per_image_operating_points: tuple[float, ...]
    localization_iou_threshold: float = Field(default=0.3, gt=0.0, le=1.0)
    operating_score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    localization_target_states: tuple[FindingState, ...] = (
        FindingState.ACTIVE_ACNE,
        FindingState.RESOLVING_LESION,
    )
    count_target_states: tuple[FindingState, ...] = (FindingState.ACTIVE_ACNE,)
    calibration_bin_edges: tuple[float, ...] = (
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
    )
    risk_coverage_points: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    subgroup_fields: tuple[str, ...] = (
        "device_group",
        "lighting",
        "skin_tone_bin",
        "view",
    )
    minimum_subgroup_images: int = Field(default=30, ge=1, le=1_000_000)
    bootstrap: BootstrapPolicy = Field(default_factory=BootstrapPolicy)
    grading: GradingEvaluationPolicy = Field(default_factory=GradingEvaluationPolicy)
    physical_depth_mm: Literal[None] = None

    @field_validator(
        "fp_per_image_operating_points",
        "calibration_bin_edges",
        "risk_coverage_points",
    )
    @classmethod
    def finite_tuple(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if any(not math.isfinite(value) for value in values):
            raise ValueError("evaluation operating points must be finite")
        return values

    @field_validator("localization_iou_threshold", "operating_score_threshold")
    @classmethod
    def finite_optional_threshold(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("evaluation thresholds must be finite")
        return value

    @model_validator(mode="after")
    def validate_policy(self) -> FrozenEvaluationConfig:
        if self.ontology_fingerprint != ONTOLOGY_FINGERPRINT:
            raise ValueError("evaluation ontology fingerprint does not match the runtime ontology")
        if self.requires_frozen != REQUIRED_FROZEN_COMPONENTS:
            raise ValueError(
                "requires_frozen must exactly match the ordered frozen-component contract"
            )
        if (
            not self.fp_per_image_operating_points
            or any(value <= 0.0 for value in self.fp_per_image_operating_points)
            or tuple(sorted(set(self.fp_per_image_operating_points)))
            != self.fp_per_image_operating_points
        ):
            raise ValueError("FP/image operating points must be unique, positive, and increasing")
        if (
            len(self.calibration_bin_edges) < 2
            or self.calibration_bin_edges[0] != 0.0
            or self.calibration_bin_edges[-1] != 1.0
            or tuple(sorted(set(self.calibration_bin_edges))) != self.calibration_bin_edges
        ):
            raise ValueError("calibration bin edges must increase uniquely from 0 to 1")
        if (
            not self.risk_coverage_points
            or any(value <= 0.0 or value > 1.0 for value in self.risk_coverage_points)
            or tuple(sorted(set(self.risk_coverage_points))) != self.risk_coverage_points
        ):
            raise ValueError("risk coverage points must be unique, increasing, and in (0, 1]")
        if (
            not self.localization_target_states
            or len(self.localization_target_states) != len(set(self.localization_target_states))
            or FindingState.UNCERTAIN in self.localization_target_states
            or FindingState.MIMIC_OR_NONACNE in self.localization_target_states
        ):
            raise ValueError("localization target states must be unique supported findings")
        if (
            not self.count_target_states
            or len(self.count_target_states) != len(set(self.count_target_states))
            or not set(self.count_target_states).issubset(self.localization_target_states)
        ):
            raise ValueError("count target states must be a non-empty localization-target subset")
        if (
            len(self.subgroup_fields) != len(set(self.subgroup_fields))
            or tuple(sorted(self.subgroup_fields)) != self.subgroup_fields
            or any(_SUBGROUP_FIELD.fullmatch(value) is None for value in self.subgroup_fields)
        ):
            raise ValueError("subgroup fields must be unique, sorted snake-case identifiers")

        receipt_keys = set(self.dependency_receipts)
        expected_keys = set(REQUIRED_FROZEN_COMPONENTS)
        if any(
            len(value) != 64 or any(character not in "0123456789abcdef" for character in value)
            for value in self.dependency_receipts.values()
        ):
            raise ValueError("dependency receipts must be lowercase SHA-256 values")
        if self.status is EvaluationStatus.FROZEN:
            if receipt_keys != expected_keys:
                raise ValueError("frozen evaluation requires one receipt for every dependency")
            if self.operating_score_threshold is None:
                raise ValueError("frozen evaluation requires an explicit operating threshold")
        elif self.dependency_receipts:
            raise ValueError("not-ready evaluation cannot carry frozen dependency receipts")
        return self

    def require_frozen(self) -> None:
        if self.status is not EvaluationStatus.FROZEN:
            raise EvaluationContractError(
                "evaluation policy is not frozen; performance report generation is disabled"
            )

    def canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def load_evaluation_config(path: str | Path) -> FrozenEvaluationConfig:
    """Read a bounded regular JSON file and validate the complete policy."""

    config_path = Path(path)
    if config_path.is_symlink():
        raise EvaluationContractError("evaluation config cannot be a symlink")
    try:
        file_stat = config_path.stat(follow_symlinks=False)
    except OSError as exc:
        raise EvaluationContractError("evaluation config is unavailable") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise EvaluationContractError("evaluation config must be a regular file")
    if file_stat.st_size > MAX_EVALUATION_CONFIG_BYTES:
        raise EvaluationContractError("evaluation config exceeds the size limit")
    try:
        payload = config_path.read_text(encoding="utf-8")
        return FrozenEvaluationConfig.model_validate_json(payload)
    except (OSError, UnicodeError, ValueError) as exc:
        raise EvaluationContractError("evaluation config is invalid") from exc
