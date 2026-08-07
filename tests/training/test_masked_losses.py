from __future__ import annotations

import torch

from dermamap_acnefusion.training import (
    masked_binary_cross_entropy_with_logits,
    masked_cross_entropy,
    masked_smooth_l1,
)


def test_no_categorical_supervision_returns_finite_gradient_zero() -> None:
    logits = torch.randn(4, 6, requires_grad=True)
    loss = masked_cross_entropy(
        logits,
        torch.full((4,), -1, dtype=torch.int64),
        torch.zeros(4, dtype=torch.bool),
    )

    assert torch.isfinite(loss)
    assert loss.item() == 0
    loss.backward()
    assert logits.grad is not None
    assert not logits.grad.any()


def test_missing_categorical_rows_cannot_change_loss() -> None:
    targets = torch.tensor([1, -1, 2], dtype=torch.int64)
    valid = torch.tensor([True, False, True])
    first = torch.tensor([[0.0, 2.0, -1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 2.0]])
    second = first.clone()
    second[1] = torch.tensor([10_000.0, -10_000.0, 5_000.0])

    loss_first = masked_cross_entropy(first, targets, valid)
    loss_second = masked_cross_entropy(second, targets, valid)

    torch.testing.assert_close(loss_first, loss_second)


def test_no_dense_supervision_returns_finite_zero() -> None:
    logits = torch.randn(2, 3, 4, 4, requires_grad=True)
    valid = torch.zeros_like(logits, dtype=torch.bool)
    binary_loss = masked_binary_cross_entropy_with_logits(
        logits,
        torch.zeros_like(logits),
        valid,
    )
    regression_loss = masked_smooth_l1(
        logits,
        torch.zeros_like(logits),
        valid,
    )

    assert torch.isfinite(binary_loss)
    assert torch.isfinite(regression_loss)
    assert binary_loss.item() == 0
    assert regression_loss.item() == 0


def test_unobserved_dense_logits_cannot_change_binary_loss() -> None:
    valid = torch.tensor([[[[True, False]]]])
    targets = torch.tensor([[[[1.0, 0.0]]]])
    first = torch.tensor([[[[0.25, -1.0]]]])
    second = torch.tensor([[[[0.25, 10_000.0]]]])

    torch.testing.assert_close(
        masked_binary_cross_entropy_with_logits(first, targets, valid),
        masked_binary_cross_entropy_with_logits(second, targets, valid),
    )
