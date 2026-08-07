"""Masked losses that return finite zero for absent clinical supervision."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from dermamap_acnefusion.training.supervision import SupervisionContractError


def _finite_zero(reference: Tensor) -> Tensor:
    # Retain a gradient path while contributing no clinical supervision.
    return reference.sum() * 0.0


def masked_binary_cross_entropy_with_logits(
    logits: Tensor,
    targets: Tensor,
    valid: Tensor,
) -> Tensor:
    """Mean BCE over explicitly observed entries only."""

    if logits.shape != targets.shape or logits.shape != valid.shape:
        raise SupervisionContractError("binary logits, targets and valid must match")
    if not logits.is_floating_point() or not targets.is_floating_point():
        raise SupervisionContractError("binary logits and targets must be floating point")
    if valid.dtype is not torch.bool:
        raise SupervisionContractError("binary valid mask must be boolean")
    if not bool(valid.any()):
        return _finite_zero(logits)
    selected_targets = targets[valid].to(dtype=logits.dtype)
    if bool((selected_targets < 0).any()) or bool((selected_targets > 1).any()):
        raise SupervisionContractError("observed binary targets must remain in [0, 1]")
    return F.binary_cross_entropy_with_logits(logits[valid], selected_targets)


def masked_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    valid: Tensor,
) -> Tensor:
    """Mean categorical cross entropy over present labels only."""

    if logits.ndim != 2:
        raise SupervisionContractError("categorical logits must have shape [N, K]")
    if targets.shape != (logits.shape[0],) or valid.shape != (logits.shape[0],):
        raise SupervisionContractError("categorical targets and valid must have shape [N]")
    if targets.dtype is not torch.int64 or valid.dtype is not torch.bool:
        raise SupervisionContractError(
            "categorical targets must be int64 and valid must be boolean"
        )
    if not bool(valid.any()):
        return _finite_zero(logits)
    selected_targets = targets[valid]
    if int(selected_targets.min()) < 0 or int(selected_targets.max()) >= logits.shape[1]:
        raise SupervisionContractError("observed categorical target is out of range")
    return F.cross_entropy(logits[valid], selected_targets)


def masked_smooth_l1(
    prediction: Tensor,
    targets: Tensor,
    valid: Tensor,
    *,
    beta: float = 1.0,
) -> Tensor:
    """Mean smooth-L1 loss over explicit regression observations."""

    if prediction.shape != targets.shape or prediction.shape != valid.shape:
        raise SupervisionContractError("regression prediction, targets and valid must match")
    if not prediction.is_floating_point() or not targets.is_floating_point():
        raise SupervisionContractError("regression prediction and targets must be floating point")
    if valid.dtype is not torch.bool:
        raise SupervisionContractError("regression valid mask must be boolean")
    if beta <= 0:
        raise SupervisionContractError("beta must be positive")
    if not bool(valid.any()):
        return _finite_zero(prediction)
    return F.smooth_l1_loss(
        prediction[valid],
        targets[valid].to(dtype=prediction.dtype),
        beta=beta,
    )


def penalty_reduced_focal_loss(
    logits: Tensor,
    gaussian_targets: Tensor,
    center_positive: Tensor,
    valid: Tensor,
    *,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> Tensor:
    """CornerNet/CenterNet focal loss over Gaussian-splatted centre maps.

    Exact centre cells are positives; every other observed cell is a negative
    whose penalty is reduced by ``(1 - gaussian)**beta`` near a true centre.
    The sum is normalised by the positive count, so sparse tiny targets cannot
    collapse the objective into predicting background.  Cells outside ``valid``
    contribute nothing: an unobserved location never becomes a negative.
    """

    if logits.shape != gaussian_targets.shape or logits.shape != valid.shape:
        raise SupervisionContractError("focal logits, targets and valid must match")
    if center_positive.shape != logits.shape:
        raise SupervisionContractError("focal centre mask must match logits")
    if not logits.is_floating_point() or not gaussian_targets.is_floating_point():
        raise SupervisionContractError("focal logits and targets must be floating point")
    if valid.dtype is not torch.bool or center_positive.dtype is not torch.bool:
        raise SupervisionContractError("focal masks must be boolean")
    if alpha <= 0 or beta <= 0:
        raise SupervisionContractError("focal alpha and beta must be positive")
    if bool(((gaussian_targets < 0) | (gaussian_targets > 1)).any()):
        raise SupervisionContractError("gaussian targets must stay in [0, 1]")
    if bool((center_positive & ~valid).any()):
        raise SupervisionContractError("positive centres must be observed cells")
    if not bool(valid.any()):
        return _finite_zero(logits)

    probabilities = torch.sigmoid(logits)
    epsilon = 1e-12
    positive_mask = center_positive & valid
    negative_mask = valid & ~center_positive
    positive_loss = torch.zeros((), dtype=logits.dtype)
    if bool(positive_mask.any()):
        positive_probabilities = probabilities[positive_mask]
        positive_loss = -(
            (1.0 - positive_probabilities) ** alpha
            * torch.log(positive_probabilities.clamp_min(epsilon))
        ).sum()
    negative_loss = torch.zeros((), dtype=logits.dtype)
    if bool(negative_mask.any()):
        negative_probabilities = probabilities[negative_mask]
        negative_weights = (1.0 - gaussian_targets[negative_mask].to(dtype=logits.dtype)) ** beta
        negative_loss = -(
            negative_weights
            * negative_probabilities**alpha
            * torch.log((1.0 - negative_probabilities).clamp_min(epsilon))
        ).sum()
    normaliser = positive_mask.sum().clamp_min(1).to(dtype=logits.dtype)
    return (positive_loss + negative_loss) / normaliser
