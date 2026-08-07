"""Deterministic evaluation report and in-memory artifact generation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from dermamap_acnefusion.contracts.ontology import (
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
    AnnotationScope,
    FindingState,
)

from .bootstrap import patient_bootstrap
from .config import FrozenEvaluationConfig
from .contracts import (
    EVALUATION_REPORT_SCHEMA_VERSION,
    AbstentionSummary,
    BootstrapInterval,
    CalibrationSummary,
    ConfusionSummary,
    CountErrorSummary,
    EvaluationCase,
    FrocPoint,
    LocalizationSummary,
    RiskCoveragePoint,
    subtype_labels_for_state,
)
from .metrics import (
    abstention_metrics,
    calibration_metrics,
    conditional_subtype_calibration,
    confusion_f1,
    count_error_from_cases,
    froc_at_fixed_fp_per_image,
    match_localizations,
    matched_finding_pairs,
    matched_state_calibration,
    risk_coverage_curve,
)


class EvaluationRunKind(StrEnum):
    SYNTHETIC_SOFTWARE_CHECK = "synthetic_software_check"
    ADMITTED_VALIDATION = "admitted_validation"
    ADMITTED_LOCKED_TEST = "admitted_locked_test"


class ReportingModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class EvaluationCohortSummary(ReportingModel):
    patient_count: int = Field(ge=1)
    image_count: int = Field(ge=1)
    exhaustive_image_count: int = Field(ge=0)
    partial_image_count: int = Field(ge=0)
    not_assessable_image_count: int = Field(ge=0)
    reference_finding_count: int = Field(ge=0)
    prediction_finding_count: int = Field(ge=0)


class SubgroupSlice(ReportingModel):
    dimension: str
    value: str
    patient_count: int = Field(ge=1)
    image_count: int = Field(ge=1)
    operating_localization: LocalizationSummary | None
    froc: tuple[FrocPoint, ...]
    matched_state_classification: ConfusionSummary
    matched_state_score_calibration: CalibrationSummary
    conditional_subtype_classification: dict[str, ConfusionSummary]
    conditional_subtype_score_calibration: dict[str, CalibrationSummary]
    abstention: AbstentionSummary


class EvaluationReport(ReportingModel):
    schema_version: Literal["dermamap.evaluation-report.v1"] = EVALUATION_REPORT_SCHEMA_VERSION
    run_id: str = Field(min_length=1, max_length=128)
    generated_at_utc: datetime
    run_kind: EvaluationRunKind
    model_release_id: str = Field(min_length=1, max_length=128)
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evaluation_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ontology_version: Literal["dermamap-indian-acne-visible-evidence.1"] = ONTOLOGY_VERSION
    ontology_fingerprint: str = Field(
        default=ONTOLOGY_FINGERPRINT,
        pattern=r"^[0-9a-f]{64}$",
    )
    cohort: EvaluationCohortSummary
    froc: tuple[FrocPoint, ...]
    froc_patient_bootstrap: dict[str, BootstrapInterval]
    operating_localization: LocalizationSummary
    count_error: CountErrorSummary
    matched_state_classification: ConfusionSummary
    matched_state_score_calibration: CalibrationSummary
    conditional_subtype_classification: dict[str, ConfusionSummary]
    conditional_subtype_score_calibration: dict[str, CalibrationSummary]
    localization_score_calibration: CalibrationSummary
    risk_coverage: tuple[RiskCoveragePoint, ...]
    abstention: AbstentionSummary
    subgroup_slices: tuple[SubgroupSlice, ...]
    approval_artifact: Literal[False] = False
    release_authorization_produced: Literal[False] = False
    protected_challenge_images_used: Literal[False] = False
    clinical_accuracy_established: Literal[False] = False
    physical_depth_mm: Literal[None] = None
    limitations: tuple[str, ...]

    @field_validator("generated_at_utc")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("generated_at_utc must be timezone-aware")
        if value.utcoffset().total_seconds() != 0:
            raise ValueError("generated_at_utc must use UTC")
        return value

    def to_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    def to_markdown(self) -> str:
        run_label = self.run_kind.value.replace("_", " ")
        lines = [
            "# Acne visible-evidence evaluation report",
            "",
            f"- Run: `{self.run_id}`",
            f"- Run kind: {run_label}",
            f"- Model release: `{self.model_release_id}`",
            f"- Patients: {self.cohort.patient_count}",
            f"- Images: {self.cohort.image_count}",
            "- Clinical accuracy established: no",
            "- Approval artifact: no",
            "- Release authorization produced: no",
            "- Physical depth from RGB: not produced",
            "",
            "## Primary localization endpoint",
            "",
            "| FP per image cap | Achieved FP per image | Sensitivity | Score threshold |",
            "|---:|---:|---:|---:|",
        ]
        for point in self.froc:
            threshold = (
                "above maximum" if point.score_threshold is None else f"{point.score_threshold:.4f}"
            )
            lines.append(
                f"| {point.target_false_positives_per_image:.3f} "
                f"| {point.achieved_false_positives_per_image:.3f} "
                f"| {point.sensitivity:.4f} | {threshold} |"
            )
        lines.extend(
            [
                "",
                "## Frozen operating point",
                "",
                f"- Sensitivity: {self.operating_localization.sensitivity:.4f}",
                f"- Precision: {self.operating_localization.precision:.4f}",
                (
                    "- False positives per image: "
                    f"{self.operating_localization.false_positives_per_image:.4f}"
                ),
                f"- Count interval MAE: {self.count_error.mean_absolute_error:.4f}",
                f"- Matched state macro F1: {self.matched_state_classification.macro_f1:.4f}",
                (
                    "- Matched state-score ECE: "
                    f"{self.matched_state_score_calibration.expected_calibration_error:.4f}"
                ),
                (
                    "- Localization-score ECE: "
                    f"{self.localization_score_calibration.expected_calibration_error:.4f}"
                ),
                f"- Abstention rate: {self.abstention.abstention_rate:.4f}",
                f"- Reported subgroup slices: {len(self.subgroup_slices)}",
                "",
                "## Limitations",
                "",
            ]
        )
        lines.extend(f"- {item}" for item in self.limitations)
        return "\n".join(lines) + "\n"


class ArtifactDigest(ReportingModel):
    name: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    encoded_bytes: int = Field(ge=1)


class EvaluationArtifactBundle(ReportingModel):
    report_json: str
    report_markdown: str
    manifest_json: str


def _cohort_summary(cases: tuple[EvaluationCase, ...]) -> EvaluationCohortSummary:
    return EvaluationCohortSummary(
        patient_count=len({case.patient_group_id for case in cases}),
        image_count=len(cases),
        exhaustive_image_count=sum(
            case.annotation_scope is AnnotationScope.EXHAUSTIVE for case in cases
        ),
        partial_image_count=sum(case.annotation_scope is AnnotationScope.PARTIAL for case in cases),
        not_assessable_image_count=sum(
            case.annotation_scope is AnnotationScope.NOT_ASSESSABLE for case in cases
        ),
        reference_finding_count=sum(len(case.references) for case in cases),
        prediction_finding_count=sum(len(case.predictions) for case in cases),
    )


def _classification_reports(
    cases: tuple[EvaluationCase, ...],
    config: FrozenEvaluationConfig,
) -> tuple[
    ConfusionSummary,
    dict[str, ConfusionSummary],
    CalibrationSummary,
    dict[str, CalibrationSummary],
]:
    assert config.operating_score_threshold is not None
    pairs = matched_finding_pairs(
        cases,
        score_threshold=config.operating_score_threshold,
        iou_threshold=config.localization_iou_threshold,
        include_partial=True,
    )
    state_labels = tuple(state.value for state in FindingState)
    state_report = confusion_f1(
        [pair.reference.state.value for pair in pairs],
        [pair.prediction.state.value for pair in pairs],
        labels=state_labels,
        assessable=[pair.reference.state_assessable for pair in pairs],
    )

    subtype_reports: dict[str, ConfusionSummary] = {}
    for state in FindingState:
        labels = subtype_labels_for_state(state)
        if not labels:
            continue
        eligible = tuple(
            pair
            for pair in pairs
            if pair.reference.state is state
            and pair.reference.subtype_assessable
            and pair.prediction.state is state
        )
        predicted = tuple(pair.prediction.subtype or "__missing__" for pair in eligible)
        frozen_labels = labels + (("__missing__",) if "__missing__" in predicted else ())
        subtype_reports[state.value] = confusion_f1(
            [pair.reference.subtype or "__missing__" for pair in eligible],
            predicted,
            labels=frozen_labels,
        )
    return (
        state_report,
        subtype_reports,
        matched_state_calibration(pairs, bin_edges=config.calibration_bin_edges),
        conditional_subtype_calibration(pairs, bin_edges=config.calibration_bin_edges),
    )


def _subgroup_reports(
    cases: tuple[EvaluationCase, ...],
    config: FrozenEvaluationConfig,
) -> tuple[SubgroupSlice, ...]:
    assert config.operating_score_threshold is not None
    slices: list[SubgroupSlice] = []
    for dimension in config.subgroup_fields:
        values = sorted({case.subgroup_value(dimension) or "__missing__" for case in cases})
        for value in values:
            selected = tuple(
                case for case in cases if (case.subgroup_value(dimension) or "__missing__") == value
            )
            if len(selected) < config.minimum_subgroup_images:
                continue
            exhaustive = tuple(
                case for case in selected if case.annotation_scope is AnnotationScope.EXHAUSTIVE
            )
            localization = (
                match_localizations(
                    selected,
                    score_threshold=config.operating_score_threshold,
                    iou_threshold=config.localization_iou_threshold,
                    target_states=config.localization_target_states,
                )
                if exhaustive
                else None
            )
            froc = (
                froc_at_fixed_fp_per_image(
                    selected,
                    fp_per_image_operating_points=config.fp_per_image_operating_points,
                    iou_threshold=config.localization_iou_threshold,
                    target_states=config.localization_target_states,
                )
                if exhaustive
                else ()
            )
            state_report, subtype_reports, state_calibration, subtype_calibration = (
                _classification_reports(selected, config)
            )
            slices.append(
                SubgroupSlice(
                    dimension=dimension,
                    value=value,
                    patient_count=len({case.patient_group_id for case in selected}),
                    image_count=len(selected),
                    operating_localization=localization,
                    froc=froc,
                    matched_state_classification=state_report,
                    matched_state_score_calibration=state_calibration,
                    conditional_subtype_classification=subtype_reports,
                    conditional_subtype_score_calibration=subtype_calibration,
                    abstention=abstention_metrics(selected),
                )
            )
    return tuple(slices)


def build_evaluation_report(
    cases: tuple[EvaluationCase, ...],
    *,
    config: FrozenEvaluationConfig,
    run_id: str,
    generated_at_utc: datetime,
    run_kind: EvaluationRunKind,
    model_release_id: str,
    dataset_manifest_sha256: str,
) -> EvaluationReport:
    """Build a complete report without reading images or writing files."""

    config.require_frozen()
    if not cases:
        raise ValueError("evaluation report requires at least one case")
    assert config.operating_score_threshold is not None

    froc = froc_at_fixed_fp_per_image(
        cases,
        fp_per_image_operating_points=config.fp_per_image_operating_points,
        iou_threshold=config.localization_iou_threshold,
        target_states=config.localization_target_states,
    )
    operating = match_localizations(
        cases,
        score_threshold=config.operating_score_threshold,
        iou_threshold=config.localization_iou_threshold,
        target_states=config.localization_target_states,
    )
    count_summary = count_error_from_cases(
        cases,
        score_threshold=config.operating_score_threshold,
        target_states=config.count_target_states,
    )
    state_report, subtype_reports, state_calibration, subtype_calibration = _classification_reports(
        cases, config
    )

    all_localization_predictions = match_localizations(
        cases,
        score_threshold=0.0,
        iou_threshold=config.localization_iou_threshold,
        target_states=config.localization_target_states,
    ).matches
    calibration = calibration_metrics(
        [match.prediction_score for match in all_localization_predictions],
        [match.reference_id is not None for match in all_localization_predictions],
        bin_edges=config.calibration_bin_edges,
    )
    selective_cases = tuple(
        case
        for case in cases
        if not case.abstained and case.case_confidence is not None and case.case_loss is not None
    )
    risk_coverage = risk_coverage_curve(
        [case.case_confidence for case in selective_cases if case.case_confidence is not None],
        [case.case_loss for case in selective_cases if case.case_loss is not None],
        coverage_points=config.risk_coverage_points,
    )

    exhaustive_cases = tuple(
        case for case in cases if case.annotation_scope is AnnotationScope.EXHAUSTIVE
    )
    bootstrap_intervals: dict[str, BootstrapInterval] = {}
    for index, target in enumerate(config.fp_per_image_operating_points):
        interval = patient_bootstrap(
            exhaustive_cases,
            patient_id=lambda case: case.patient_group_id,
            statistic=lambda sampled, fixed_target=target: (
                froc_at_fixed_fp_per_image(
                    sampled,
                    fp_per_image_operating_points=(fixed_target,),
                    iou_threshold=config.localization_iou_threshold,
                    target_states=config.localization_target_states,
                )[0].sensitivity
            ),
            resamples=config.bootstrap.resamples,
            confidence_level=config.bootstrap.confidence_level,
            seed=config.bootstrap.seed + index,
        )
        bootstrap_intervals[f"{target:g}"] = interval

    limitations = (
        "Metrics describe visible photographic evidence under this exact frozen policy.",
        "Matched state and subtype scores are conditional on successful localization.",
        "Partial annotations do not contribute to FROC, count error, or false-positive scoring.",
        "Model scores are not clinical probabilities or treatment recommendations.",
        (
            "Synthetic software-check results validate metric plumbing only."
            if run_kind is EvaluationRunKind.SYNTHETIC_SOFTWARE_CHECK
            else "Clinical usefulness requires an independently governed validation decision."
        ),
    )
    return EvaluationReport(
        run_id=run_id,
        generated_at_utc=generated_at_utc,
        run_kind=run_kind,
        model_release_id=model_release_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        evaluation_config_sha256=config.fingerprint,
        cohort=_cohort_summary(cases),
        froc=froc,
        froc_patient_bootstrap=bootstrap_intervals,
        operating_localization=operating,
        count_error=count_summary,
        matched_state_classification=state_report,
        matched_state_score_calibration=state_calibration,
        conditional_subtype_classification=subtype_reports,
        conditional_subtype_score_calibration=subtype_calibration,
        localization_score_calibration=calibration,
        risk_coverage=risk_coverage,
        abstention=abstention_metrics(cases),
        subgroup_slices=_subgroup_reports(cases, config),
        limitations=limitations,
    )


def build_artifact_bundle(report: EvaluationReport) -> EvaluationArtifactBundle:
    """Return deterministic JSON, Markdown, and digest manifest in memory."""

    report_json = report.to_json()
    report_markdown = report.to_markdown()
    artifacts = []
    for name, content in (
        ("evaluation_report.json", report_json),
        ("evaluation_report.md", report_markdown),
    ):
        encoded = content.encode("utf-8")
        artifacts.append(
            ArtifactDigest(
                name=name,
                sha256=hashlib.sha256(encoded).hexdigest(),
                encoded_bytes=len(encoded),
            )
        )
    manifest_json = json.dumps(
        {
            "schema_version": "dermamap.evaluation-artifact-manifest.v1",
            "artifacts": [artifact.model_dump(mode="json") for artifact in artifacts],
            "approval_artifact": False,
            "release_authorization_produced": False,
            "physical_depth_mm": None,
        },
        allow_nan=False,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    return EvaluationArtifactBundle(
        report_json=report_json,
        report_markdown=report_markdown,
        manifest_json=manifest_json,
    )
