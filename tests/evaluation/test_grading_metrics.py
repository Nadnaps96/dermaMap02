from __future__ import annotations

import pytest

from dermamap_acnefusion.evaluation.contracts import EvaluationContractError
from dermamap_acnefusion.evaluation.metrics import (
    GradedCase,
    grade_agreement,
    quadratic_weighted_kappa,
    stratified_grade_agreement,
    within_one_agreement_interval,
)


def _reference_qwk(expected: list[int], predicted: list[int], grade_count: int) -> float:
    """Independent textbook implementation, deliberately not sharing code."""

    total = len(expected)
    observed = [[0.0] * grade_count for _ in range(grade_count)]
    for truth, estimate in zip(expected, predicted, strict=True):
        observed[truth][estimate] += 1.0
    row_totals = [sum(row) for row in observed]
    column_totals = [sum(row[index] for row in observed) for index in range(grade_count)]
    numerator = 0.0
    denominator = 0.0
    for row in range(grade_count):
        for column in range(grade_count):
            weight = ((row - column) ** 2) / ((grade_count - 1) ** 2)
            numerator += weight * observed[row][column]
            denominator += weight * row_totals[row] * column_totals[column] / total
    return 1.0 - numerator / denominator


def test_weighted_kappa_matches_an_independent_implementation() -> None:
    expected = [0, 1, 2, 3, 4, 2, 1, 0, 3, 4, 2, 2, 1, 3, 0]
    predicted = [0, 2, 2, 4, 4, 1, 1, 1, 3, 3, 2, 0, 2, 4, 0]
    assert quadratic_weighted_kappa(expected, predicted, grade_count=5) == pytest.approx(
        _reference_qwk(expected, predicted, 5)
    )


def test_perfect_and_inverted_agreement_bracket_the_scale() -> None:
    perfect = [0, 1, 2, 3, 4]
    assert quadratic_weighted_kappa(perfect, perfect, grade_count=5) == pytest.approx(1.0)
    inverted = [4, 3, 2, 1, 0]
    assert quadratic_weighted_kappa(perfect, inverted, grade_count=5) < 0.0


def test_degenerate_identical_marginals_return_one() -> None:
    assert quadratic_weighted_kappa([2, 2, 2], [2, 2, 2], grade_count=5) == 1.0


def test_grade_agreement_counts_exact_and_within_one() -> None:
    summary = grade_agreement([0, 1, 2, 3, 4, 2], [0, 2, 2, 4, 2, 2], grade_count=5)
    assert summary.case_count == 6
    assert summary.exact_agreement == pytest.approx(3 / 6)
    assert summary.within_one_agreement == pytest.approx(5 / 6)
    assert summary.mean_absolute_error == pytest.approx(4 / 6)
    assert summary.confusion_matrix[4][2] == 1
    assert sum(sum(row) for row in summary.confusion_matrix) == 6


def test_grade_agreement_rejects_out_of_range_and_mismatched_input() -> None:
    with pytest.raises(EvaluationContractError):
        grade_agreement([0, 5], [0, 1], grade_count=5)
    with pytest.raises(EvaluationContractError):
        grade_agreement([0, 1], [0], grade_count=5)
    with pytest.raises(EvaluationContractError):
        grade_agreement([], [], grade_count=5)
    with pytest.raises(EvaluationContractError):
        grade_agreement([True], [0], grade_count=5)


def _cases(count: int, band: str, offset: int = 0) -> list[GradedCase]:
    return [
        GradedCase(
            patient_group_id=f"{band}-{index}",
            expected_grade=index % 5,
            predicted_grade=(index + offset) % 5,
            subgroups={"skin_tone_bin": band},
        )
        for index in range(count)
    ]


def test_subgroups_below_minimum_are_suppressed_not_estimated() -> None:
    cases = _cases(12, "brown") + _cases(4, "dark")
    result = stratified_grade_agreement(
        cases,
        subgroup_field="skin_tone_bin",
        minimum_cases=10,
        grade_count=5,
    )
    assert set(result) == {"brown", "dark"}
    assert result["dark"] is None, "an under-powered band must report no number"
    assert result["brown"] is not None
    assert result["brown"].case_count == 12


def test_cases_without_the_subgroup_key_group_under_missing() -> None:
    cases = [
        GradedCase(patient_group_id="p1", expected_grade=1, predicted_grade=1),
        GradedCase(patient_group_id="p2", expected_grade=2, predicted_grade=2),
    ]
    result = stratified_grade_agreement(
        cases,
        subgroup_field="skin_tone_bin",
        minimum_cases=1,
        grade_count=5,
    )
    assert set(result) == {"missing"}


def test_within_one_interval_is_deterministic_and_brackets_the_estimate() -> None:
    cases = _cases(30, "brown", offset=1)
    first = within_one_agreement_interval(
        cases, grade_count=5, resamples=200, confidence_level=0.95, seed=7
    )
    second = within_one_agreement_interval(
        cases, grade_count=5, resamples=200, confidence_level=0.95, seed=7
    )
    assert first == second
    assert first.lower <= first.point_estimate <= first.upper
    assert first.patient_count == 30
