from __future__ import annotations

import pytest
import torch

from dermamap_acnefusion.training import (
    CategoricalObservation,
    DenseBinaryObservation,
    SupervisionContractError,
    SupervisionScope,
    build_categorical_targets,
    build_dense_binary_targets,
    gather_task_availability,
)


def _scope(*values: SupervisionScope) -> torch.Tensor:
    return torch.tensor([int(value) for value in values], dtype=torch.int64)


def test_partial_dense_labels_do_not_create_implicit_negatives() -> None:
    positive = torch.zeros(1, 1, 3, 4, dtype=torch.bool)
    explicit_negative = torch.zeros_like(positive)
    positive[0, 0, 1, 1] = True
    explicit_negative[0, 0, 2, 3] = True
    result = build_dense_binary_targets(
        DenseBinaryObservation(
            positive=positive,
            explicit_negative=explicit_negative,
            eligible=torch.ones(1, 1, 3, 4, dtype=torch.bool),
            scope=_scope(SupervisionScope.PARTIAL),
            task_available=torch.ones(1, 1, dtype=torch.bool),
        )
    )

    assert result.valid.sum().item() == 2
    assert result.valid[0, 0, 1, 1]
    assert result.valid[0, 0, 2, 3]
    assert not result.valid[0, 0, 0, 0]
    assert result.target[0, 0, 1, 1] == 1
    assert result.target[0, 0, 2, 3] == 0


def test_exhaustive_dense_labels_supervise_eligible_background() -> None:
    positive = torch.zeros(1, 1, 2, 3, dtype=torch.bool)
    positive[0, 0, 0, 0] = True
    result = build_dense_binary_targets(
        DenseBinaryObservation(
            positive=positive,
            explicit_negative=torch.zeros_like(positive),
            eligible=torch.ones(1, 1, 2, 3, dtype=torch.bool),
            scope=_scope(SupervisionScope.EXHAUSTIVE),
            task_available=torch.ones(1, 1, dtype=torch.bool),
        )
    )

    assert result.valid.all()
    assert result.target.sum().item() == 1


def test_not_assessable_dense_and_categorical_targets_have_no_valid_entries() -> None:
    dense_shape = (1, 2, 2, 2)
    dense = build_dense_binary_targets(
        DenseBinaryObservation(
            positive=torch.zeros(dense_shape, dtype=torch.bool),
            explicit_negative=torch.zeros(dense_shape, dtype=torch.bool),
            eligible=torch.ones(1, 1, 2, 2, dtype=torch.bool),
            scope=_scope(SupervisionScope.NOT_ASSESSABLE),
            task_available=torch.ones(1, 2, dtype=torch.bool),
        )
    )
    categorical = build_categorical_targets(
        CategoricalObservation(
            target=torch.tensor([-1], dtype=torch.int64),
            label_present=torch.tensor([False]),
            scope=_scope(SupervisionScope.NOT_ASSESSABLE),
            task_available=torch.tensor([True]),
        )
    )

    assert not dense.valid.any()
    assert not categorical.valid.any()


def test_missing_source_task_remains_unsupervised() -> None:
    matrix = torch.tensor(
        [
            [True, False, False],
            [True, True, False],
        ],
        dtype=torch.bool,
    )
    availability = gather_task_availability(
        torch.tensor([0, 1, 0], dtype=torch.int64),
        matrix,
    )

    assert availability.tolist() == [
        [True, False, False],
        [True, True, False],
        [True, False, False],
    ]


def test_label_for_unavailable_source_task_is_rejected() -> None:
    with pytest.raises(SupervisionContractError, match="unavailable"):
        build_categorical_targets(
            CategoricalObservation(
                target=torch.tensor([2], dtype=torch.int64),
                label_present=torch.tensor([True]),
                scope=_scope(SupervisionScope.PARTIAL),
                task_available=torch.tensor([False]),
            )
        )


def test_not_assessable_cannot_carry_observed_label() -> None:
    with pytest.raises(SupervisionContractError, match="not-assessable"):
        build_categorical_targets(
            CategoricalObservation(
                target=torch.tensor([1], dtype=torch.int64),
                label_present=torch.tensor([True]),
                scope=_scope(SupervisionScope.NOT_ASSESSABLE),
                task_available=torch.tensor([True]),
            )
        )
