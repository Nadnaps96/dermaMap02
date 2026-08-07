from __future__ import annotations

import pytest
import torch

from dermamap_acnefusion.models.contracts import TensorContractError
from dermamap_acnefusion.models.grading import (
    IGA_GRADE_COUNT,
    CaseGradingModel,
    CoralOrdinalHead,
    coral_loss,
)


def test_cumulative_targets_encode_the_ordinal_ladder() -> None:
    labels = torch.tensor([0, 2, 4], dtype=torch.int64)
    targets = CoralOrdinalHead.cumulative_targets(labels, category_count=5)
    assert targets.tolist() == [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
    ]


def test_prediction_counts_crossed_thresholds() -> None:
    logits = torch.tensor([[5.0, 5.0, -5.0, -5.0], [-5.0, -5.0, -5.0, -5.0]])
    assert CoralOrdinalHead.predict(logits).tolist() == [2, 0]


def test_prediction_is_rank_consistent_by_construction() -> None:
    """A shared score with ordered thresholds cannot produce a gapped ladder."""

    head = CoralOrdinalHead(8, IGA_GRADE_COUNT)
    with torch.no_grad():
        head.thresholds.copy_(torch.tensor([2.0, 1.0, 0.0, -1.0]))
    logits = head(torch.randn(64, 8))
    probabilities = torch.sigmoid(logits)
    # P(y > k) must be non-increasing in k for every case.
    assert bool((probabilities[:, :-1] >= probabilities[:, 1:] - 1e-6).all())


def test_coral_loss_is_lower_for_near_misses_than_far_misses() -> None:
    """The whole point of an ordinal head: distance must cost."""

    truth = torch.tensor([4], dtype=torch.int64)
    valid = torch.tensor([True])
    near = torch.tensor([[6.0, 6.0, 6.0, -6.0]])  # predicts 3
    far = torch.tensor([[-6.0, -6.0, -6.0, -6.0]])  # predicts 0
    near_loss = coral_loss(near, truth, valid, category_count=IGA_GRADE_COUNT)
    far_loss = coral_loss(far, truth, valid, category_count=IGA_GRADE_COUNT)
    assert float(near_loss) < float(far_loss)


def test_coral_loss_returns_finite_zero_when_nothing_is_observed() -> None:
    logits = torch.zeros((3, 4), requires_grad=True)
    loss = coral_loss(
        logits,
        torch.zeros(3, dtype=torch.int64),
        torch.zeros(3, dtype=torch.bool),
        category_count=IGA_GRADE_COUNT,
    )
    assert float(loss) == 0.0
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_coral_loss_rejects_out_of_range_labels() -> None:
    with pytest.raises(TensorContractError):
        coral_loss(
            torch.zeros((1, 4)),
            torch.tensor([7], dtype=torch.int64),
            torch.tensor([True]),
            category_count=IGA_GRADE_COUNT,
        )


def _model() -> CaseGradingModel:
    torch.manual_seed(0)
    return CaseGradingModel(embedding_channels=16, hidden_channels=32)


def test_forward_shapes_and_attention_normalisation() -> None:
    model = _model()
    embeddings = torch.randn(4, 3, 16)
    present = torch.ones(4, 3, dtype=torch.bool)
    output = model(embeddings, present)
    output.validate(batch_size=4)
    assert torch.allclose(output.view_attention.sum(dim=1), torch.ones(4), atol=1e-6)


def test_absent_views_receive_exactly_zero_attention() -> None:
    model = _model()
    embeddings = torch.randn(2, 3, 16)
    present = torch.tensor([[True, False, False], [True, True, False]])
    output = model(embeddings, present)
    assert float(output.view_attention[0, 1]) == 0.0
    assert float(output.view_attention[0, 2]) == 0.0
    assert float(output.view_attention[1, 2]) == 0.0


def test_missing_oblique_views_do_not_change_the_frontal_only_result() -> None:
    """Degrading to frontal-only must depend only on the views actually used."""

    model = _model().eval()
    present = torch.tensor([[True, False, False]])
    base = torch.randn(1, 3, 16)
    altered = base.clone()
    altered[:, 1:] = torch.randn(1, 2, 16)
    with torch.no_grad():
        first = model(base, present)
        second = model(altered, present)
    assert torch.allclose(first.iga_cumulative_logits, second.iga_cumulative_logits, atol=1e-6)


def test_case_with_no_present_view_is_rejected() -> None:
    model = _model()
    with pytest.raises(TensorContractError):
        model(torch.randn(1, 3, 16), torch.zeros(1, 3, dtype=torch.bool))


def test_malformed_inputs_are_rejected() -> None:
    model = _model()
    with pytest.raises(TensorContractError):
        model(torch.randn(1, 2, 16), torch.ones(1, 2, dtype=torch.bool))
    with pytest.raises(TensorContractError):
        model(torch.randn(1, 3, 8), torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(TensorContractError):
        model(torch.randn(1, 3, 16), torch.ones(1, 3))
