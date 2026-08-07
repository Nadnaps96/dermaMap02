from __future__ import annotations

import pytest

from dermamap_acnefusion.contracts.ontology import (
    ActiveLesionType,
    AnnotationScope,
    FindingState,
)
from dermamap_acnefusion.evaluation import (
    EvaluationCase,
    PredictedFinding,
    ReferenceFinding,
    abstention_metrics,
    calibration_metrics,
    conditional_subtype_calibration,
    confusion_f1,
    count_error,
    froc_at_fixed_fp_per_image,
    match_localizations,
    matched_finding_pairs,
    matched_state_calibration,
    risk_coverage_curve,
)
from dermamap_acnefusion.inference.schemas import NormalisedBox


def _box(x: float, y: float, size: float = 0.1) -> NormalisedBox:
    return NormalisedBox(x_min=x, y_min=y, x_max=x + size, y_max=y + size)


def _reference(identifier: str, x: float, y: float) -> ReferenceFinding:
    return ReferenceFinding(
        finding_id=identifier,
        box=_box(x, y),
        state=FindingState.ACTIVE_ACNE,
        active_type=ActiveLesionType.PAPULE,
    )


def _prediction(
    identifier: str,
    x: float,
    y: float,
    score: float,
) -> PredictedFinding:
    return PredictedFinding(
        finding_id=identifier,
        box=_box(x, y),
        model_score=score,
        state=FindingState.ACTIVE_ACNE,
        active_type=ActiveLesionType.PAPULE,
    )


def _localization_case() -> EvaluationCase:
    return EvaluationCase(
        image_id="image-1",
        patient_group_id="patient-1",
        annotation_scope=AnnotationScope.EXHAUSTIVE,
        references=(
            _reference("r1", 0.1, 0.1),
            _reference("r2", 0.6, 0.6),
        ),
        predictions=(
            _prediction("p1", 0.1, 0.1, 0.9),
            _prediction("p1-duplicate", 0.11, 0.11, 0.8),
            _prediction("p2", 0.6, 0.6, 0.7),
            _prediction("p-fp", 0.35, 0.35, 0.6),
        ),
        case_confidence=0.9,
        case_loss=0.0,
    )


def test_localization_matching_counts_duplicates_and_excludes_partial_cases() -> None:
    partial = EvaluationCase(
        image_id="partial",
        patient_group_id="patient-2",
        annotation_scope=AnnotationScope.PARTIAL,
        references=(_reference("partial-r", 0.2, 0.2),),
        predictions=(_prediction("partial-p", 0.2, 0.2, 0.99),),
    )
    result = match_localizations(
        (_localization_case(), partial),
        score_threshold=0.5,
        iou_threshold=0.3,
        target_states=(FindingState.ACTIVE_ACNE,),
    )

    assert result.assessable_image_count == 1
    assert result.true_positive_count == 2
    assert result.false_positive_count == 2
    assert result.false_negative_count == 0
    assert result.duplicate_count == 1
    assert result.sensitivity == 1.0
    assert result.precision == 0.5
    assert result.false_positives_per_image == 2.0


def test_froc_uses_best_observed_sensitivity_below_each_fp_cap() -> None:
    points = froc_at_fixed_fp_per_image(
        (_localization_case(),),
        fp_per_image_operating_points=(0.5, 1.0, 2.0),
        iou_threshold=0.3,
        target_states=(FindingState.ACTIVE_ACNE,),
    )

    assert [point.sensitivity for point in points] == [0.5, 1.0, 1.0]
    assert [point.achieved_false_positives_per_image for point in points] == [
        0.0,
        1.0,
        1.0,
    ]
    assert points[1].score_threshold == 0.7


def test_interval_count_error_does_not_penalize_an_adjudicated_range() -> None:
    result = count_error(
        ((2, 4), (0, 0), (3, 3)),
        (3, 2, 1),
    )

    assert result.case_count == 3
    assert result.within_reference_interval_rate == pytest.approx(1 / 3)
    assert result.mean_absolute_error == pytest.approx(4 / 3)
    assert result.mean_signed_error == 0.0


def test_confusion_f1_filters_unassessable_items_and_retains_fixed_labels() -> None:
    result = confusion_f1(
        ("active", "mark", "active"),
        ("active", "active", "mark"),
        labels=("active", "mark", "scar"),
        assessable=(True, True, False),
    )

    assert result.assessable_count == 2
    assert result.matrix == ((1, 0, 0), (1, 0, 0), (0, 0, 0))
    assert result.accuracy == 0.5
    assert result.macro_f1 == pytest.approx(1 / 3)
    assert result.per_class[2].support == 0


def test_calibration_risk_coverage_and_abstention_are_bounded() -> None:
    calibration = calibration_metrics(
        (0.9, 0.8, 0.2, 0.1),
        (1, 1, 0, 1),
        bin_edges=(0.0, 0.5, 1.0),
    )
    assert calibration.sample_count == 4
    assert calibration.brier_score == pytest.approx(0.225)
    assert calibration.expected_calibration_error == pytest.approx(0.25)

    risk = risk_coverage_curve(
        (0.9, 0.8, 0.2, 0.1),
        (0.0, 1.0, 1.0, 1.0),
        coverage_points=(0.25, 0.5, 1.0),
    )
    assert [point.retained_count for point in risk] == [1, 2, 4]
    assert [point.selective_risk for point in risk] == [0.0, 0.5, 0.75]

    abstained_case = EvaluationCase(
        image_id="abstained",
        patient_group_id="patient-3",
        annotation_scope=AnnotationScope.NOT_ASSESSABLE,
        abstained=True,
    )
    summary = abstention_metrics((_localization_case(), abstained_case))
    assert summary.abstention_rate == 0.5
    assert summary.assessed_risk == 0.0


def test_state_and_conditional_subtype_calibration_use_separate_scores() -> None:
    case = EvaluationCase(
        image_id="calibration",
        patient_group_id="patient-calibration",
        annotation_scope=AnnotationScope.EXHAUSTIVE,
        references=(_reference("r", 0.1, 0.1),),
        predictions=(
            PredictedFinding(
                finding_id="p",
                box=_box(0.1, 0.1),
                model_score=0.9,
                state_score=0.8,
                subtype_score=0.7,
                state=FindingState.ACTIVE_ACNE,
                active_type=ActiveLesionType.PUSTULE,
            ),
        ),
    )
    pairs = matched_finding_pairs(
        (case,),
        score_threshold=0.5,
        iou_threshold=0.3,
    )

    state = matched_state_calibration(pairs, bin_edges=(0.0, 0.5, 1.0))
    subtype = conditional_subtype_calibration(
        pairs,
        bin_edges=(0.0, 0.5, 1.0),
    )

    assert state.sample_count == 1
    assert state.brier_score == pytest.approx(0.04)
    assert subtype["active_acne"].sample_count == 1
    assert subtype["active_acne"].brier_score == pytest.approx(0.49)
