"""Morphology primitives: the separable rewrite must be exact, not merely close.

``_binary_dilate`` was rewritten from a square max-pool to two one-dimensional
passes, which took the detector from 71 s to 8 s on a full-resolution capture.
That rewrite is only safe if it is bit-identical to the square kernel, so this
compares it against the naive implementation directly rather than testing its
consequences.
"""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from dermamap_acnefusion.analysis.lesion_detector import _binary_dilate, _binary_erode


def _square_dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """The original square-kernel dilation this replaced."""

    size = 2 * radius + 1
    return (
        F.max_pool2d(mask.to(dtype=torch.float32)[None, None], size, stride=1, padding=radius)[0, 0]
        > 0.5
    )


@pytest.mark.parametrize("radius", [1, 2, 3, 5, 8, 13, 21])
@pytest.mark.parametrize("shape", [(64, 64), (97, 131), (128, 96)])
def test_dilate_matches_square_kernel_exactly(radius: int, shape: tuple[int, int]) -> None:
    generator = torch.Generator().manual_seed(radius * 1000 + shape[0])
    mask = torch.rand(shape, generator=generator) > 0.7
    assert torch.equal(_binary_dilate(mask, radius), _square_dilate(mask, radius))


@pytest.mark.parametrize("radius", [1, 3, 8, 21])
def test_erode_is_dilation_of_the_complement(radius: int) -> None:
    generator = torch.Generator().manual_seed(radius)
    mask = torch.rand((96, 96), generator=generator) > 0.4
    assert torch.equal(_binary_erode(mask, radius), ~_square_dilate(~mask, radius))


def test_dilate_on_structured_blobs_matches_square_kernel() -> None:
    """Random noise and smooth blobs stress different parts of the kernel."""

    generator = torch.Generator().manual_seed(7)
    noise = torch.rand((128, 128), generator=generator)
    blobs = F.avg_pool2d(noise[None, None], 11, stride=1, padding=5)[0, 0] > 0.5
    for radius in (2, 6, 15):
        assert torch.equal(_binary_dilate(blobs, radius), _square_dilate(blobs, radius))


def test_zero_radius_is_identity() -> None:
    mask = torch.rand((32, 32), generator=torch.Generator().manual_seed(3)) > 0.5
    assert torch.equal(_binary_dilate(mask, 0), mask)


def test_dilation_grows_and_erosion_shrinks() -> None:
    mask = torch.zeros((41, 41), dtype=torch.bool)
    mask[20, 20] = True
    dilated = _binary_dilate(mask, 4)
    # A square structuring element of side 9 centred on the single true pixel.
    assert int(dilated.sum()) == 81
    assert not bool(_binary_erode(mask, 1).any())
