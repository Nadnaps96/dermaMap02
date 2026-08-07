"""Pure deterministic metrics for visible-evidence evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

from dermamap_acnefusion.contracts.ontology import AnnotationScope, FindingState
from dermamap_acnefusion.evaluation.bootstrap import patient_bootstrap
from dermamap_acnefusion.inference.schemas import NormalisedBox

from .contracts import (
    AbstentionSummary,
    BootstrapInterval,
    CalibrationSummary,
    ConfusionSummary,
    CountErrorSummary,
    EvaluationCase,
    EvaluationContractError,
    FrocPoint,
    LocalizationSummary,
    MatchRecord,
    PerClassMetrics,
    PredictedFinding,
    ReferenceFinding,
    ReliabilityBin,
    RiskCoveragePoint,
)


@dataclass(frozen=True, slots=True)
class MatchedFindingPair:
    """A geometry-matched reference and prediction."""

    image_id: str
    patient_group_id: str
    reference: ReferenceFinding
    prediction: PredictedFinding
    intersection_over_union: float


def box_iou(left: NormalisedBox, right: NormalisedBox) -> float:
    """Return intersection over union for two positive-area normalised boxes."""

    intersection_width = max(0.0, min(left.x_max, right.x_max) - max(left.x_min, right.x_min))
    intersection_height = max(
        0.0,
        min(left.y_max, right.y_max) - max(left.y_min, right.y_min),
    )
    intersection = intersection_width * intersection_height
    left_area = (left.x_max - left.x_min) * (left.y_max - left.y_min)
    right_area = (right.x_max - right.x_min) * (right.y_max - right.y_min)
    union = left_area + right_area - intersection
    return 0.0 if union <= 0.0 else intersection / union


def _selected_cases(
    cases: Sequence[EvaluationCase],
    *,
    exhaustive_only: bool,
) -> tuple[EvaluationCase, ...]:
    if exhaustive_only:
        return tuple(case for case in cases if case.annotation_scope is AnnotationScope.EXHAUSTIVE)
    return tuple(
        case for case in cases if case.annotation_scope is not AnnotationScope.NOT_ASSESSABLE
    )


def _greedy_case_match(
    case: EvaluationCase,
    *,
    score_threshold: float | None,
    iou_threshold: float,
    target_states: frozenset[FindingState] | None,
) -> tuple[
    tuple[MatchRecord, ...],
    tuple[MatchedFindingPair, ...],
    int,
    int,
]:
    references = tuple(
        reference
        for reference in case.references
        if target_states is None or reference.state in target_states
    )
    predictions = tuple(
        sorted(
            (
                prediction
                for prediction in case.predictions
                if not prediction.ignored_by_frozen_mask
                and score_threshold is not None
                and prediction.model_score >= score_threshold
            ),
            key=lambda prediction: (-prediction.model_score, prediction.finding_id),
        )
    )
    unmatched_reference_indices = set(range(len(references)))
    matched_reference_indices: set[int] = set()
    records: list[MatchRecord] = []
    pairs: list[MatchedFindingPair] = []
    duplicate_count = 0

    for prediction in predictions:
        overlaps = tuple(box_iou(prediction.box, reference.box) for reference in references)
        eligible = tuple(
            index for index in unmatched_reference_indices if overlaps[index] >= iou_threshold
        )
        matched_index = (
            min(eligible, key=lambda index: (-overlaps[index], references[index].finding_id))
            if eligible
            else None
        )
        if matched_index is not None:
            reference = references[matched_index]
            unmatched_reference_indices.remove(matched_index)
            matched_reference_indices.add(matched_index)
            overlap = overlaps[matched_index]
            records.append(
                MatchRecord(
                    image_id=case.image_id,
                    patient_group_id=case.patient_group_id,
                    prediction_id=prediction.finding_id,
                    prediction_score=prediction.model_score,
                    reference_id=reference.finding_id,
                    intersection_over_union=overlap,
                )
            )
            pairs.append(
                MatchedFindingPair(
                    image_id=case.image_id,
                    patient_group_id=case.patient_group_id,
                    reference=reference,
                    prediction=prediction,
                    intersection_over_union=overlap,
                )
            )
            continue

        best_overlap = max(overlaps, default=0.0)
        duplicate = any(overlaps[index] >= iou_threshold for index in matched_reference_indices)
        duplicate_count += int(duplicate)
        records.append(
            MatchRecord(
                image_id=case.image_id,
                patient_group_id=case.patient_group_id,
                prediction_id=prediction.finding_id,
                prediction_score=prediction.model_score,
                reference_id=None,
                intersection_over_union=best_overlap,
                duplicate=duplicate,
            )
        )

    return tuple(records), tuple(pairs), len(references), duplicate_count


def match_localizations(
    cases: Sequence[EvaluationCase],
    *,
    score_threshold: float | None,
    iou_threshold: float,
    target_states: Iterable[FindingState] | None = None,
    exhaustive_only: bool = True,
) -> LocalizationSummary:
    """Greedily match predictions to references in descending score order.

    ``score_threshold=None`` represents an operating point above the maximum
    score and therefore emits no predictions. FROC and lesion-count evaluation
    must use exhaustive cases; partial cases are supported only for conditional
    matched-label analysis.
    """

    if not math.isfinite(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
        raise EvaluationContractError("iou_threshold must be finite and in (0, 1]")
    if score_threshold is not None and (
        not math.isfinite(score_threshold) or not 0.0 <= score_threshold <= 1.0
    ):
        raise EvaluationContractError("score_threshold must be finite and in [0, 1]")
    target_set = None if target_states is None else frozenset(target_states)
    if target_set is not None and not target_set:
        raise EvaluationContractError("target_states cannot be empty")

    selected = _selected_cases(cases, exhaustive_only=exhaustive_only)
    records: list[MatchRecord] = []
    reference_count = 0
    duplicate_count = 0
    for case in selected:
        case_records, _, case_reference_count, case_duplicates = _greedy_case_match(
            case,
            score_threshold=score_threshold,
            iou_threshold=iou_threshold,
            target_states=target_set,
        )
        records.extend(case_records)
        reference_count += case_reference_count
        duplicate_count += case_duplicates

    true_positives = sum(record.reference_id is not None for record in records)
    false_positives = len(records) - true_positives
    false_negatives = reference_count - true_positives
    image_count = len(selected)
    sensitivity = true_positives / reference_count if reference_count else 0.0
    precision = true_positives / len(records) if records else 0.0
    fp_per_image = false_positives / image_count if image_count else 0.0
    return LocalizationSummary(
        score_threshold=score_threshold,
        intersection_over_union_threshold=iou_threshold,
        assessable_image_count=image_count,
        reference_count=reference_count,
        prediction_count=len(records),
        true_positive_count=true_positives,
        false_positive_count=false_positives,
        false_negative_count=false_negatives,
        duplicate_count=duplicate_count,
        sensitivity=sensitivity,
        precision=precision,
        false_positives_per_image=fp_per_image,
        matches=tuple(records),
    )


def matched_finding_pairs(
    cases: Sequence[EvaluationCase],
    *,
    score_threshold: float,
    iou_threshold: float,
    target_states: Iterable[FindingState] | None = None,
    include_partial: bool = True,
) -> tuple[MatchedFindingPair, ...]:
    """Return deterministic matched pairs for assessable classification."""

    if not 0.0 <= score_threshold <= 1.0 or not math.isfinite(score_threshold):
        raise EvaluationContractError("score_threshold must be finite and in [0, 1]")
    if not 0.0 < iou_threshold <= 1.0 or not math.isfinite(iou_threshold):
        raise EvaluationContractError("iou_threshold must be finite and in (0, 1]")
    target_set = None if target_states is None else frozenset(target_states)
    selected = _selected_cases(cases, exhaustive_only=not include_partial)
    pairs: list[MatchedFindingPair] = []
    for case in selected:
        _, case_pairs, _, _ = _greedy_case_match(
            case,
            score_threshold=score_threshold,
            iou_threshold=iou_threshold,
            target_states=target_set,
        )
        pairs.extend(case_pairs)
    return tuple(pairs)


def froc_at_fixed_fp_per_image(
    cases: Sequence[EvaluationCase],
    *,
    fp_per_image_operating_points: Sequence[float],
    iou_threshold: float,
    target_states: Iterable[FindingState] | None = None,
) -> tuple[FrocPoint, ...]:
    """Compute empirical FROC under a fixed, non-interpolated selection rule."""

    targets = tuple(fp_per_image_operating_points)
    if (
        not targets
        or any(not math.isfinite(value) or value <= 0.0 for value in targets)
        or tuple(sorted(set(targets))) != targets
    ):
        raise EvaluationContractError(
            "FP/image operating points must be finite, positive, unique, and increasing"
        )
    exhaustive_cases = _selected_cases(cases, exhaustive_only=True)
    if not exhaustive_cases:
        raise EvaluationContractError("FROC requires at least one exhaustively annotated image")
    score_thresholds: tuple[float | None, ...] = (
        None,
        *sorted(
            {
                prediction.model_score
                for case in exhaustive_cases
                for prediction in case.predictions
                if not prediction.ignored_by_frozen_mask
            },
            reverse=True,
        ),
    )
    sweep = tuple(
        match_localizations(
            exhaustive_cases,
            score_threshold=threshold,
            iou_threshold=iou_threshold,
            target_states=target_states,
        )
        for threshold in score_thresholds
    )
    output: list[FrocPoint] = []
    for target in targets:
        eligible = tuple(
            point for point in sweep if point.false_positives_per_image <= target + 1e-12
        )
        selected = max(
            eligible,
            key=lambda point: (
                point.sensitivity,
                -point.false_positives_per_image,
                1.0 if point.score_threshold is None else point.score_threshold,
            ),
        )
        output.append(
            FrocPoint(
                target_false_positives_per_image=target,
                achieved_false_positives_per_image=selected.false_positives_per_image,
                sensitivity=selected.sensitivity,
                score_threshold=selected.score_threshold,
            )
        )
    return tuple(output)


def count_error(
    reference_intervals: Sequence[tuple[int, int]],
    predicted_counts: Sequence[int],
) -> CountErrorSummary:
    """Return interval-aware count errors.

    Error is zero when a prediction lies inside an adjudicated count interval;
    otherwise it is the signed distance to the nearest interval boundary.
    """

    if len(reference_intervals) != len(predicted_counts):
        raise EvaluationContractError("reference and predicted count lengths must match")
    errors: list[float] = []
    within = 0
    for (minimum, maximum), predicted in zip(
        reference_intervals,
        predicted_counts,
        strict=True,
    ):
        if minimum < 0 or maximum < minimum:
            raise EvaluationContractError(
                "reference count intervals must be ordered and nonnegative"
            )
        if not isinstance(predicted, int) or isinstance(predicted, bool) or predicted < 0:
            raise EvaluationContractError("predicted counts must be nonnegative integers")
        if predicted < minimum:
            error = float(predicted - minimum)
        elif predicted > maximum:
            error = float(predicted - maximum)
        else:
            error = 0.0
            within += 1
        errors.append(error)
    if not errors:
        return CountErrorSummary(
            case_count=0,
            mean_absolute_error=0.0,
            root_mean_squared_error=0.0,
            mean_signed_error=0.0,
            within_reference_interval_rate=0.0,
        )
    count = len(errors)
    return CountErrorSummary(
        case_count=count,
        mean_absolute_error=sum(abs(error) for error in errors) / count,
        root_mean_squared_error=math.sqrt(sum(error * error for error in errors) / count),
        mean_signed_error=sum(errors) / count,
        within_reference_interval_rate=within / count,
    )


def count_error_from_cases(
    cases: Sequence[EvaluationCase],
    *,
    score_threshold: float,
    target_states: Iterable[FindingState],
) -> CountErrorSummary:
    """Evaluate predicted finding counts on exhaustive cases only."""

    if not math.isfinite(score_threshold) or not 0.0 <= score_threshold <= 1.0:
        raise EvaluationContractError("score_threshold must be finite and in [0, 1]")
    target_set = frozenset(target_states)
    if not target_set:
        raise EvaluationContractError("target_states cannot be empty")
    intervals: list[tuple[int, int]] = []
    predictions: list[int] = []
    for case in _selected_cases(cases, exhaustive_only=True):
        references = tuple(
            reference for reference in case.references if reference.state in target_set
        )
        intervals.append(
            (
                sum(reference.count_minimum for reference in references),
                sum(reference.count_maximum for reference in references),
            )
        )
        predictions.append(
            sum(
                prediction.state in target_set
                and not prediction.ignored_by_frozen_mask
                and prediction.model_score >= score_threshold
                for prediction in case.predictions
            )
        )
    return count_error(intervals, predictions)


def confusion_f1(
    expected: Sequence[str],
    predicted: Sequence[str],
    *,
    labels: Sequence[str],
    assessable: Sequence[bool] | None = None,
) -> ConfusionSummary:
    """Compute a fixed-label confusion matrix and macro F1.

    Macro F1 averages labels with non-zero reference support. Labels absent
    from the reference set remain in the matrix and per-class table.
    """

    if len(expected) != len(predicted):
        raise EvaluationContractError("expected and predicted lengths must match")
    if assessable is not None and len(assessable) != len(expected):
        raise EvaluationContractError("assessability mask length must match labels")
    canonical_labels = tuple(labels)
    if not canonical_labels or len(canonical_labels) != len(set(canonical_labels)):
        raise EvaluationContractError("classification labels must be non-empty and unique")
    label_to_index = {label: index for index, label in enumerate(canonical_labels)}
    matrix = [[0 for _ in canonical_labels] for _ in canonical_labels]
    mask = tuple(True for _ in expected) if assessable is None else tuple(assessable)
    for truth, estimate, is_assessable in zip(expected, predicted, mask, strict=True):
        if not is_assessable:
            continue
        if truth not in label_to_index or estimate not in label_to_index:
            raise EvaluationContractError("classification value is outside the frozen label set")
        matrix[label_to_index[truth]][label_to_index[estimate]] += 1

    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[index][index] for index in range(len(canonical_labels)))
    per_class: list[PerClassMetrics] = []
    supported_f1: list[float] = []
    for index, label in enumerate(canonical_labels):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = sum(row[index] for row in matrix)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        if support:
            supported_f1.append(f1)
        per_class.append(
            PerClassMetrics(
                label=label,
                support=support,
                precision=precision,
                recall=recall,
                f1=f1,
            )
        )
    return ConfusionSummary(
        labels=canonical_labels,
        matrix=tuple(tuple(row) for row in matrix),
        assessable_count=total,
        accuracy=correct / total if total else 0.0,
        macro_f1=sum(supported_f1) / len(supported_f1) if supported_f1 else 0.0,
        per_class=tuple(per_class),
    )


def calibration_metrics(
    scores: Sequence[float],
    outcomes: Sequence[bool | int],
    *,
    bin_edges: Sequence[float],
) -> CalibrationSummary:
    """Compute Brier score and fixed-bin ECE/MCE for binary outcomes."""

    if len(scores) != len(outcomes):
        raise EvaluationContractError("calibration score and outcome lengths must match")
    edges = tuple(bin_edges)
    if (
        len(edges) < 2
        or edges[0] != 0.0
        or edges[-1] != 1.0
        or tuple(sorted(set(edges))) != edges
        or any(not math.isfinite(value) for value in edges)
    ):
        raise EvaluationContractError("calibration edges must increase uniquely from 0 to 1")
    checked_scores: list[float] = []
    checked_outcomes: list[int] = []
    for score, outcome in zip(scores, outcomes, strict=True):
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise EvaluationContractError("calibration scores must be finite and in [0, 1]")
        if outcome not in (False, True, 0, 1):
            raise EvaluationContractError("calibration outcomes must be binary")
        checked_scores.append(float(score))
        checked_outcomes.append(int(outcome))

    bins: list[ReliabilityBin] = []
    weighted_gap = 0.0
    maximum_gap = 0.0
    total = len(checked_scores)
    for index, (lower, upper) in enumerate(pairwise(edges)):
        members = [
            member_index
            for member_index, score in enumerate(checked_scores)
            if lower <= score <= upper
            if index == len(edges) - 2 or score < upper
        ]
        if not members:
            bins.append(ReliabilityBin(lower=lower, upper=upper, count=0))
            continue
        mean_score = sum(checked_scores[item] for item in members) / len(members)
        observed = sum(checked_outcomes[item] for item in members) / len(members)
        gap = abs(mean_score - observed)
        weighted_gap += len(members) * gap
        maximum_gap = max(maximum_gap, gap)
        bins.append(
            ReliabilityBin(
                lower=lower,
                upper=upper,
                count=len(members),
                mean_score=mean_score,
                observed_frequency=observed,
                absolute_gap=gap,
            )
        )
    brier = (
        sum(
            (score - outcome) ** 2
            for score, outcome in zip(checked_scores, checked_outcomes, strict=True)
        )
        / total
        if total
        else 0.0
    )
    return CalibrationSummary(
        sample_count=total,
        brier_score=brier,
        expected_calibration_error=weighted_gap / total if total else 0.0,
        maximum_calibration_error=maximum_gap,
        bins=tuple(bins),
    )


def matched_state_calibration(
    pairs: Sequence[MatchedFindingPair],
    *,
    bin_edges: Sequence[float],
) -> CalibrationSummary:
    """Calibrate state-head confidence on matched, state-assessable findings."""

    eligible = tuple(
        pair
        for pair in pairs
        if pair.reference.state_assessable and pair.prediction.state_score is not None
    )
    return calibration_metrics(
        [
            pair.prediction.state_score
            for pair in eligible
            if pair.prediction.state_score is not None
        ],
        [pair.prediction.state is pair.reference.state for pair in eligible],
        bin_edges=bin_edges,
    )


def conditional_subtype_calibration(
    pairs: Sequence[MatchedFindingPair],
    *,
    bin_edges: Sequence[float],
) -> dict[str, CalibrationSummary]:
    """Calibrate each subtype head only when its parent state was selected."""

    output: dict[str, CalibrationSummary] = {}
    for state in FindingState:
        eligible = tuple(
            pair
            for pair in pairs
            if pair.reference.state is state
            and pair.reference.subtype_assessable
            and pair.prediction.state is state
            and pair.prediction.subtype_score is not None
        )
        if not eligible:
            continue
        output[state.value] = calibration_metrics(
            [
                pair.prediction.subtype_score
                for pair in eligible
                if pair.prediction.subtype_score is not None
            ],
            [pair.prediction.subtype == pair.reference.subtype for pair in eligible],
            bin_edges=bin_edges,
        )
    return output


def risk_coverage_curve(
    confidence: Sequence[float],
    losses: Sequence[float],
    *,
    coverage_points: Sequence[float],
) -> tuple[RiskCoveragePoint, ...]:
    """Compute selective risk after retaining the most confident cases."""

    if len(confidence) != len(losses):
        raise EvaluationContractError("confidence and loss lengths must match")
    coverages = tuple(coverage_points)
    if (
        not coverages
        or any(not math.isfinite(value) or not 0.0 < value <= 1.0 for value in coverages)
        or tuple(sorted(set(coverages))) != coverages
    ):
        raise EvaluationContractError(
            "coverage points must be finite, unique, increasing, and in (0, 1]"
        )
    if not confidence:
        return ()
    checked: list[tuple[float, float, int]] = []
    for index, (score, loss) in enumerate(zip(confidence, losses, strict=True)):
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise EvaluationContractError("confidence must be finite and in [0, 1]")
        if not math.isfinite(loss) or not 0.0 <= loss <= 1.0:
            raise EvaluationContractError("loss must be finite and in [0, 1]")
        checked.append((score, loss, index))
    ranked = sorted(checked, key=lambda item: (-item[0], item[2]))
    total = len(ranked)
    points: list[RiskCoveragePoint] = []
    for requested in coverages:
        retained_count = max(1, math.ceil(total * requested))
        retained = ranked[:retained_count]
        points.append(
            RiskCoveragePoint(
                requested_coverage=requested,
                achieved_coverage=retained_count / total,
                retained_count=retained_count,
                selective_risk=sum(item[1] for item in retained) / retained_count,
                minimum_retained_confidence=retained[-1][0],
            )
        )
    return tuple(points)


def abstention_metrics(cases: Sequence[EvaluationCase]) -> AbstentionSummary:
    """Report abstention and risk on non-abstained cases with assessable loss."""

    total = len(cases)
    abstained = sum(case.abstained for case in cases)
    assessed_losses = [
        case.case_loss for case in cases if not case.abstained and case.case_loss is not None
    ]
    return AbstentionSummary(
        case_count=total,
        abstained_count=abstained,
        assessed_count=len(assessed_losses),
        abstention_rate=abstained / total if total else 0.0,
        assessed_risk=(sum(assessed_losses) / len(assessed_losses) if assessed_losses else None),
    )


# --------------------------------------------------------------------------
# Case-level ordinal severity grading (Track A)
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GradedCase:
    """One patient-level grade comparison with optional subgroup keys."""

    patient_group_id: str
    expected_grade: int
    predicted_grade: int
    subgroups: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GradeAgreementSummary:
    """Deterministic ordinal-agreement summary over one graded cohort."""

    case_count: int
    grade_count: int
    exact_agreement: float
    within_one_agreement: float
    mean_absolute_error: float
    quadratic_weighted_kappa: float
    confusion_matrix: tuple[tuple[int, ...], ...]


def _checked_grades(
    expected: Sequence[int],
    predicted: Sequence[int],
    *,
    grade_count: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not isinstance(grade_count, int) or isinstance(grade_count, bool) or grade_count < 2:
        raise EvaluationContractError("grade_count must be an integer of at least 2")
    if len(expected) != len(predicted):
        raise EvaluationContractError("expected and predicted grade lengths must match")
    for sequence_name, sequence in (("expected", expected), ("predicted", predicted)):
        for value in sequence:
            if not isinstance(value, int) or isinstance(value, bool):
                raise EvaluationContractError(f"{sequence_name} grades must be integers")
            if not 0 <= value < grade_count:
                raise EvaluationContractError(
                    f"{sequence_name} grade {value} is outside [0, {grade_count - 1}]"
                )
    return tuple(expected), tuple(predicted)


def quadratic_weighted_kappa(
    expected: Sequence[int],
    predicted: Sequence[int],
    *,
    grade_count: int,
) -> float:
    """Cohen's kappa with quadratic disagreement weights over ordinal grades.

    When the marginal distributions make disagreement impossible (all mass in
    one identical category), observed and chance disagreement are both zero;
    the conventional value 1.0 is returned for zero observed disagreement and
    0.0 otherwise.
    """

    checked_expected, checked_predicted = _checked_grades(
        expected,
        predicted,
        grade_count=grade_count,
    )
    if not checked_expected:
        raise EvaluationContractError("weighted kappa requires at least one graded case")
    total = len(checked_expected)
    observed = [[0.0] * grade_count for _ in range(grade_count)]
    expected_marginal = [0.0] * grade_count
    predicted_marginal = [0.0] * grade_count
    for truth, estimate in zip(checked_expected, checked_predicted, strict=True):
        observed[truth][estimate] += 1.0
        expected_marginal[truth] += 1.0
        predicted_marginal[estimate] += 1.0

    denominator_scale = (grade_count - 1) ** 2
    observed_disagreement = 0.0
    chance_disagreement = 0.0
    for row in range(grade_count):
        for column in range(grade_count):
            weight = ((row - column) ** 2) / denominator_scale
            observed_disagreement += weight * observed[row][column] / total
            chance_disagreement += (
                weight * expected_marginal[row] * predicted_marginal[column] / (total * total)
            )
    if chance_disagreement == 0.0:
        return 1.0 if observed_disagreement == 0.0 else 0.0
    return 1.0 - observed_disagreement / chance_disagreement


def grade_agreement(
    expected: Sequence[int],
    predicted: Sequence[int],
    *,
    grade_count: int,
) -> GradeAgreementSummary:
    """Exact and within-one ordinal agreement with a fixed-size confusion matrix."""

    checked_expected, checked_predicted = _checked_grades(
        expected,
        predicted,
        grade_count=grade_count,
    )
    if not checked_expected:
        raise EvaluationContractError("grade agreement requires at least one graded case")
    total = len(checked_expected)
    matrix = [[0 for _ in range(grade_count)] for _ in range(grade_count)]
    exact = 0
    within_one = 0
    absolute_error = 0
    for truth, estimate in zip(checked_expected, checked_predicted, strict=True):
        matrix[truth][estimate] += 1
        distance = abs(truth - estimate)
        exact += distance == 0
        within_one += distance <= 1
        absolute_error += distance
    return GradeAgreementSummary(
        case_count=total,
        grade_count=grade_count,
        exact_agreement=exact / total,
        within_one_agreement=within_one / total,
        mean_absolute_error=absolute_error / total,
        quadratic_weighted_kappa=quadratic_weighted_kappa(
            checked_expected,
            checked_predicted,
            grade_count=grade_count,
        ),
        confusion_matrix=tuple(tuple(row) for row in matrix),
    )


def grade_agreement_for_cases(
    cases: Sequence[GradedCase],
    *,
    grade_count: int,
) -> GradeAgreementSummary:
    return grade_agreement(
        [case.expected_grade for case in cases],
        [case.predicted_grade for case in cases],
        grade_count=grade_count,
    )


def stratified_grade_agreement(
    cases: Sequence[GradedCase],
    *,
    subgroup_field: str,
    minimum_cases: int,
    grade_count: int,
) -> dict[str, GradeAgreementSummary | None]:
    """Per-subgroup agreement with honest minimum-n suppression.

    Every observed subgroup value appears in the result; a band with fewer than
    ``minimum_cases`` graded cases maps to ``None`` (reported as suppressed)
    rather than to a statistically meaningless number.  Cases without the
    subgroup key are grouped under ``"missing"``.
    """

    if not isinstance(minimum_cases, int) or isinstance(minimum_cases, bool) or minimum_cases < 1:
        raise EvaluationContractError("minimum_cases must be a positive integer")
    grouped: dict[str, list[GradedCase]] = {}
    for case in cases:
        key = case.subgroups.get(subgroup_field, "missing")
        grouped.setdefault(key, []).append(case)
    return {
        key: (
            grade_agreement_for_cases(members, grade_count=grade_count)
            if len(members) >= minimum_cases
            else None
        )
        for key, members in sorted(grouped.items())
    }


def within_one_agreement_interval(
    cases: Sequence[GradedCase],
    *,
    grade_count: int,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> BootstrapInterval:
    """Patient-bootstrapped confidence interval for within-one grade agreement."""

    def statistic(sample: Sequence[GradedCase]) -> float:
        return grade_agreement_for_cases(sample, grade_count=grade_count).within_one_agreement

    return patient_bootstrap(
        cases,
        patient_id=lambda case: case.patient_group_id,
        statistic=statistic,
        resamples=resamples,
        confidence_level=confidence_level,
        seed=seed,
    )
