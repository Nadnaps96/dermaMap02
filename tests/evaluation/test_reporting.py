from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

from dermamap_acnefusion.contracts.ontology import (
    ActiveLesionType,
    AnnotationScope,
    FindingState,
    PostInflammatoryType,
)
from dermamap_acnefusion.evaluation import (
    EvaluationCase,
    EvaluationRunKind,
    FrozenEvaluationConfig,
    PredictedFinding,
    ReferenceFinding,
    SubgroupAttribute,
    build_artifact_bundle,
    build_evaluation_report,
)
from dermamap_acnefusion.evaluation.config import REQUIRED_FROZEN_COMPONENTS
from dermamap_acnefusion.inference.schemas import NormalisedBox


def _box(x: float, y: float) -> NormalisedBox:
    return NormalisedBox(x_min=x, y_min=y, x_max=x + 0.1, y_max=y + 0.1)


def _config() -> FrozenEvaluationConfig:
    return FrozenEvaluationConfig.model_validate(
        {
            "status": "frozen",
            "requires_frozen": list(REQUIRED_FROZEN_COMPONENTS),
            "dependency_receipts": {
                name: f"{index + 10:064x}" for index, name in enumerate(REQUIRED_FROZEN_COMPONENTS)
            },
            "primary_localization_measure": "froc_sensitivity_at_fixed_fp_per_image",
            "fp_per_image_operating_points": [0.5, 1.0],
            "localization_iou_threshold": 0.3,
            "operating_score_threshold": 0.5,
            "calibration_bin_edges": [0.0, 0.5, 1.0],
            "risk_coverage_points": [0.5, 1.0],
            "subgroup_fields": ["view"],
            "minimum_subgroup_images": 1,
            "bootstrap": {
                "unit": "patient",
                "resamples": 200,
                "confidence_level": 0.9,
                "seed": 11,
            },
        }
    )


def _cases() -> tuple[EvaluationCase, ...]:
    active_reference = ReferenceFinding(
        finding_id="active-reference",
        box=_box(0.1, 0.1),
        state=FindingState.ACTIVE_ACNE,
        active_type=ActiveLesionType.PAPULE,
    )
    mark_reference = ReferenceFinding(
        finding_id="mark-reference",
        box=_box(0.6, 0.6),
        state=FindingState.POST_INFLAMMATORY_CHANGE,
        post_inflammatory_type=PostInflammatoryType.HYPERPIGMENTED_MACULE,
    )
    return (
        EvaluationCase(
            image_id="synthetic-contract-image-1",
            patient_group_id="synthetic-patient-1",
            annotation_scope=AnnotationScope.EXHAUSTIVE,
            references=(active_reference, mark_reference),
            predictions=(
                PredictedFinding(
                    finding_id="active-prediction",
                    box=_box(0.1, 0.1),
                    model_score=0.9,
                    state_score=0.95,
                    subtype_score=0.9,
                    state=FindingState.ACTIVE_ACNE,
                    active_type=ActiveLesionType.PAPULE,
                ),
                PredictedFinding(
                    finding_id="mark-prediction",
                    box=_box(0.6, 0.6),
                    model_score=0.8,
                    state_score=0.9,
                    subtype_score=0.8,
                    state=FindingState.POST_INFLAMMATORY_CHANGE,
                    post_inflammatory_type=PostInflammatoryType.HYPERPIGMENTED_MACULE,
                ),
            ),
            case_confidence=0.9,
            case_loss=0.0,
            subgroups=(SubgroupAttribute(name="view", value="front"),),
        ),
        EvaluationCase(
            image_id="synthetic-contract-image-2",
            patient_group_id="synthetic-patient-2",
            annotation_scope=AnnotationScope.EXHAUSTIVE,
            references=(
                ReferenceFinding(
                    finding_id="active-reference-2",
                    box=_box(0.2, 0.2),
                    state=FindingState.ACTIVE_ACNE,
                    active_type=ActiveLesionType.PUSTULE,
                ),
            ),
            predictions=(
                PredictedFinding(
                    finding_id="active-prediction-2",
                    box=_box(0.2, 0.2),
                    model_score=0.7,
                    state_score=0.8,
                    subtype_score=0.6,
                    state=FindingState.ACTIVE_ACNE,
                    active_type=ActiveLesionType.PAPULE,
                ),
            ),
            case_confidence=0.7,
            case_loss=1.0,
            subgroups=(SubgroupAttribute(name="view", value="profile"),),
        ),
        EvaluationCase(
            image_id="synthetic-contract-image-abstained",
            patient_group_id="synthetic-patient-3",
            annotation_scope=AnnotationScope.NOT_ASSESSABLE,
            abstained=True,
            subgroups=(SubgroupAttribute(name="view", value="front"),),
        ),
    )


def test_synthetic_in_memory_report_is_safe_and_artifacts_are_reproducible() -> None:
    dataset_receipt = hashlib.sha256(b"synthetic-in-memory-contract-fixture").hexdigest()
    report = build_evaluation_report(
        _cases(),
        config=_config(),
        run_id="synthetic-metric-software-check",
        generated_at_utc=datetime(2026, 7, 24, 0, 0, tzinfo=UTC),
        run_kind=EvaluationRunKind.SYNTHETIC_SOFTWARE_CHECK,
        model_release_id="synthetic-release-contract",
        dataset_manifest_sha256=dataset_receipt,
    )

    assert report.cohort.patient_count == 3
    assert report.protected_challenge_images_used is False
    assert report.clinical_accuracy_established is False
    assert report.approval_artifact is False
    assert report.release_authorization_produced is False
    assert report.physical_depth_mm is None
    assert report.matched_state_classification.accuracy == 1.0
    assert report.conditional_subtype_classification["active_acne"].accuracy == 0.5
    assert report.froc_patient_bootstrap["0.5"].resamples == 200
    assert report.matched_state_score_calibration.sample_count == 3
    assert report.conditional_subtype_score_calibration["active_acne"].sample_count == 2
    assert [(item.dimension, item.value) for item in report.subgroup_slices] == [
        ("view", "front"),
        ("view", "profile"),
    ]

    left = build_artifact_bundle(report)
    right = build_artifact_bundle(report)
    assert left == right
    assert "Synthetic software-check results" in left.report_markdown
    assert json.loads(left.report_json)["clinical_accuracy_established"] is False
    manifest = json.loads(left.manifest_json)
    assert manifest["approval_artifact"] is False
    assert manifest["release_authorization_produced"] is False
    assert len(manifest["artifacts"]) == 2
    assert all(len(item["sha256"]) == 64 for item in manifest["artifacts"])
