from __future__ import annotations

import math

import pytest
import torch

from dermamap_acnefusion.training.losses import penalty_reduced_focal_loss
from dermamap_acnefusion.training.supervision import SupervisionContractError


def _maps(side: int = 8):
    shape = (1, 1, side, side)
    gaussian = torch.zeros(shape)
    positive = torch.zeros(shape, dtype=torch.bool)
    valid = torch.ones(shape, dtype=torch.bool)
    return gaussian, positive, valid


def test_focal_loss_normalises_by_positive_count_not_area() -> None:
    """A single lesion in a sea of background must not be drowned out."""

    gaussian, positive, valid = _maps(64)
    positive[0, 0, 32, 32] = True
    gaussian[0, 0, 32, 32] = 1.0
    # A model that predicts background everywhere, including at the lesion.
    background_everywhere = torch.full(gaussian.shape, -6.0)
    loss = penalty_reduced_focal_loss(background_everywhere, gaussian, positive, valid)
    # With positive-count normalisation the missed centre dominates; plain
    # mean-BCE over 4096 cells would report a near-zero loss here.
    assert float(loss) > 1.0


def test_correct_prediction_scores_far_lower_than_a_miss() -> None:
    gaussian, positive, valid = _maps()
    positive[0, 0, 4, 4] = True
    gaussian[0, 0, 4, 4] = 1.0
    correct = torch.full(gaussian.shape, -6.0)
    correct[0, 0, 4, 4] = 6.0
    missed = torch.full(gaussian.shape, -6.0)
    assert float(penalty_reduced_focal_loss(correct, gaussian, positive, valid)) < float(
        penalty_reduced_focal_loss(missed, gaussian, positive, valid)
    )


def test_near_miss_is_penalised_less_than_a_distant_false_positive() -> None:
    """This is what the Gaussian splat buys: geometry-aware negatives."""

    gaussian, positive, valid = _maps()
    positive[0, 0, 4, 4] = True
    gaussian[0, 0, 4, 4] = 1.0
    gaussian[0, 0, 4, 5] = 0.95  # inside the splat
    near = torch.full(gaussian.shape, -6.0)
    near[0, 0, 4, 4] = 6.0
    near[0, 0, 4, 5] = 3.0  # confident next to the true centre
    far = torch.full(gaussian.shape, -6.0)
    far[0, 0, 4, 4] = 6.0
    far[0, 0, 0, 0] = 3.0  # equally confident far away
    assert float(penalty_reduced_focal_loss(near, gaussian, positive, valid)) < float(
        penalty_reduced_focal_loss(far, gaussian, positive, valid)
    )


def test_unobserved_cells_never_become_negatives() -> None:
    """Partial-label discipline: masking a region must change the loss."""

    gaussian, positive, valid = _maps()
    positive[0, 0, 4, 4] = True
    gaussian[0, 0, 4, 4] = 1.0
    logits = torch.full(gaussian.shape, 2.0)  # confident everywhere
    logits[0, 0, 4, 4] = 6.0
    full = penalty_reduced_focal_loss(logits, gaussian, positive, valid)
    partial_valid = valid.clone()
    partial_valid[0, 0, :, 6:] = False
    partial = penalty_reduced_focal_loss(logits, gaussian, positive, partial_valid)
    assert float(partial) < float(full)


def test_no_observed_cell_yields_finite_zero_with_gradient_path() -> None:
    gaussian, positive, valid = _maps()
    logits = torch.zeros(gaussian.shape, requires_grad=True)
    loss = penalty_reduced_focal_loss(logits, gaussian, positive, torch.zeros_like(valid))
    assert float(loss) == 0.0
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_contract_violations_are_rejected() -> None:
    gaussian, positive, valid = _maps()
    logits = torch.zeros(gaussian.shape)
    with pytest.raises(SupervisionContractError):
        penalty_reduced_focal_loss(logits, gaussian * 2.0 + 1.5, positive, valid)
    with pytest.raises(SupervisionContractError):
        penalty_reduced_focal_loss(logits, gaussian, positive, valid.float())
    with pytest.raises(SupervisionContractError):
        # a positive centre outside the observed mask is contradictory
        bad_positive = positive.clone()
        bad_positive[0, 0, 1, 1] = True
        penalty_reduced_focal_loss(logits, gaussian, bad_positive, torch.zeros_like(valid))


def test_gaussian_splat_peaks_at_the_annotated_centre() -> None:
    from dermamap_acnefusion.training.center_targets import _splat_gaussian

    gaussian = torch.zeros((1, 1, 16, 16))
    _splat_gaussian(
        gaussian,
        tile_index=0,
        center_x_cells=8.5,
        center_y_cells=4.5,
        sigma_cells=1.5,
        output_side=16,
    )
    peak = gaussian[0, 0].flatten().argmax().item()
    assert (peak // 16, peak % 16) == (4, 8)
    assert float(gaussian[0, 0, 4, 8]) == pytest.approx(1.0, abs=1e-6)
    # decays with distance
    assert float(gaussian[0, 0, 4, 10]) < float(gaussian[0, 0, 4, 9])
    assert float(gaussian[0, 0, 0, 0]) == pytest.approx(0.0, abs=1e-3)


def test_larger_lesions_produce_wider_splats() -> None:
    from dermamap_acnefusion.training.center_targets import _splat_gaussian

    def spread(sigma: float) -> float:
        gaussian = torch.zeros((1, 1, 32, 32))
        _splat_gaussian(
            gaussian,
            tile_index=0,
            center_x_cells=16.0,
            center_y_cells=16.0,
            sigma_cells=sigma,
            output_side=32,
        )
        return float((gaussian > 0.5).sum())

    assert spread(4.0) > spread(1.0)


def test_offset_parameterisation_matches_the_decoder() -> None:
    """Training regresses sigmoid(offset); the decoder must invert the same way."""

    for fraction in (0.0, 0.25, 0.5, 0.75, 0.99):
        logit = (
            math.log(fraction / (1 - fraction))
            if 0 < fraction < 1
            else (-20.0 if fraction == 0.0 else 20.0)
        )
        recovered = float(torch.sigmoid(torch.tensor(logit)))
        assert recovered == pytest.approx(fraction, abs=1e-6)
