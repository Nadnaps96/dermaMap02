"""Gaussian-splatted centre, offset, and radius targets for lesion proposals.

CenterNet-style supervision over the shared stride-4 tile geometry: each
trusted lesion centre becomes an exact positive cell, a size-scaled Gaussian
penalty-reduction neighbourhood, a sub-cell offset target, and a log-radius
target.  Partial-label discipline is preserved: cells outside the eligibility
mask contribute nothing, and a missing annotation never becomes a negative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from dermamap_acnefusion.contracts import (
    EllipseGeometry,
    FindingState,
    ImageAnnotationV2,
)
from dermamap_acnefusion.inference.preprocessing import PreparedHybridInput
from dermamap_acnefusion.training.supervision import SupervisionContractError

PROPOSAL_STRIDE = 4
MINIMUM_GAUSSIAN_SIGMA_CELLS = 0.5
MINIMUM_RADIUS_CELLS = 0.25


@dataclass(frozen=True, slots=True)
class ProposalGeometryTargets:
    """Dense proposal supervision for one prepared image."""

    gaussian: Tensor
    center_positive: Tensor
    offsets: Tensor
    offset_valid: Tensor
    log_radii: Tensor
    radius_valid: Tensor

    def validate(self, *, tile_count: int, output_side: int) -> None:
        expected_single = (tile_count, 1, output_side, output_side)
        expected_pair = (tile_count, 2, output_side, output_side)
        if self.gaussian.shape != expected_single or self.gaussian.dtype is not torch.float32:
            raise SupervisionContractError("gaussian target must be float32 [T, 1, H, W]")
        if self.center_positive.shape != expected_single:
            raise SupervisionContractError("center_positive must have shape [T, 1, H, W]")
        if self.center_positive.dtype is not torch.bool:
            raise SupervisionContractError("center_positive must be boolean")
        for name, value in (("offsets", self.offsets), ("log_radii", self.log_radii)):
            if value.shape != expected_pair or value.dtype is not torch.float32:
                raise SupervisionContractError(f"{name} must be float32 [T, 2, H, W]")
        for name, value in (
            ("offset_valid", self.offset_valid),
            ("radius_valid", self.radius_valid),
        ):
            if value.shape != expected_pair or value.dtype is not torch.bool:
                raise SupervisionContractError(f"{name} must be boolean [T, 2, H, W]")
        if bool((self.gaussian < 0).any()) or bool((self.gaussian > 1).any()):
            raise SupervisionContractError("gaussian targets must stay in [0, 1]")


def _finding_radii_px(finding_geometry: object) -> tuple[float, float]:
    if isinstance(finding_geometry, EllipseGeometry):
        return float(finding_geometry.radius_x_px), float(finding_geometry.radius_y_px)
    # RLE mask cluster: use the equivalent-area circle radius for both axes.
    foreground = finding_geometry.foreground_pixel_count  # type: ignore[attr-defined]
    radius = math.sqrt(float(foreground) / math.pi)
    return radius, radius


def _splat_gaussian(
    gaussian: Tensor,
    *,
    tile_index: int,
    center_x_cells: float,
    center_y_cells: float,
    sigma_cells: float,
    output_side: int,
) -> None:
    reach = max(1, math.ceil(3.0 * sigma_cells))
    column_center = math.floor(center_x_cells)
    row_center = math.floor(center_y_cells)
    row_low = max(0, row_center - reach)
    row_high = min(output_side - 1, row_center + reach)
    column_low = max(0, column_center - reach)
    column_high = min(output_side - 1, column_center + reach)
    if row_low > row_high or column_low > column_high:
        return
    rows = torch.arange(row_low, row_high + 1, dtype=torch.float32)
    columns = torch.arange(column_low, column_high + 1, dtype=torch.float32)
    delta_y = (rows + 0.5 - center_y_cells)[:, None]
    delta_x = (columns + 0.5 - center_x_cells)[None, :]
    patch = torch.exp(-(delta_x * delta_x + delta_y * delta_y) / (2.0 * sigma_cells * sigma_cells))
    region = gaussian[tile_index, 0, row_low : row_high + 1, column_low : column_high + 1]
    torch.maximum(region, patch, out=region)


def build_proposal_geometry_targets(
    annotation: ImageAnnotationV2,
    prepared: PreparedHybridInput,
    *,
    tile_side_px: int,
    task_available: bool,
) -> ProposalGeometryTargets:
    """Build Gaussian centre maps plus offset and log-radius regression targets.

    Every clinical or uncertain finding produces one exact positive cell in
    every covering tile (matching the binary-centre supervision), a Gaussian
    neighbourhood whose sigma scales with the annotated lesion radius, an
    offset target recovering the sub-cell centre, and log-radius targets in
    stride-4 feature cells.  Mimic findings contribute no positives; they are
    supervised through the existing explicit-negative path.  When two findings
    quantise into the same cell the lexically first finding (annotation order)
    keeps the regression targets, and the Gaussian takes the pointwise
    maximum.
    """

    tile_count = len(prepared.metadata.tiles)
    output_side = tile_side_px // PROPOSAL_STRIDE
    shape_single = (tile_count, 1, output_side, output_side)
    shape_pair = (tile_count, 2, output_side, output_side)
    gaussian = torch.zeros(shape_single, dtype=torch.float32)
    center_positive = torch.zeros(shape_single, dtype=torch.bool)
    offsets = torch.zeros(shape_pair, dtype=torch.float32)
    offset_valid = torch.zeros(shape_pair, dtype=torch.bool)
    log_radii = torch.zeros(shape_pair, dtype=torch.float32)
    radius_valid = torch.zeros(shape_pair, dtype=torch.bool)
    result = ProposalGeometryTargets(
        gaussian=gaussian,
        center_positive=center_positive,
        offsets=offsets,
        offset_valid=offset_valid,
        log_radii=log_radii,
        radius_valid=radius_valid,
    )
    if not task_available:
        result.validate(tile_count=tile_count, output_side=output_side)
        return result

    source_width = prepared.metadata.source_width_px
    source_height = prepared.metadata.source_height_px
    working_scale = prepared.metadata.working_scale
    for finding in annotation.findings:
        if finding.state is FindingState.MIMIC_OR_NONACNE:
            continue
        source_x = finding.center.x_px / source_width
        source_y = finding.center.y_px / source_height
        radius_x_px, radius_y_px = _finding_radii_px(finding.geometry)
        radius_x_cells = max(
            MINIMUM_RADIUS_CELLS,
            radius_x_px * working_scale / PROPOSAL_STRIDE,
        )
        radius_y_cells = max(
            MINIMUM_RADIUS_CELLS,
            radius_y_px * working_scale / PROPOSAL_STRIDE,
        )
        sigma_cells = max(
            MINIMUM_GAUSSIAN_SIGMA_CELLS,
            min(radius_x_cells, radius_y_cells) / 3.0,
        )
        for tile in prepared.metadata.tiles:
            x0, y0, x1, y1 = tile.source_box_normalized
            if not (x0 <= source_x < x1 and y0 <= source_y < y1):
                continue
            local_x_cells = (source_x - x0) / (x1 - x0) * output_side
            local_y_cells = (source_y - y0) / (y1 - y0) * output_side
            column = min(output_side - 1, max(0, math.floor(local_x_cells)))
            row = min(output_side - 1, max(0, math.floor(local_y_cells)))
            center_positive[tile.tile_index, 0, row, column] = True
            _splat_gaussian(
                gaussian,
                tile_index=tile.tile_index,
                center_x_cells=local_x_cells,
                center_y_cells=local_y_cells,
                sigma_cells=sigma_cells,
                output_side=output_side,
            )
            if not bool(offset_valid[tile.tile_index, 0, row, column]):
                offsets[tile.tile_index, 0, row, column] = float(local_x_cells - column)
                offsets[tile.tile_index, 1, row, column] = float(local_y_cells - row)
                offset_valid[tile.tile_index, :, row, column] = True
                log_radii[tile.tile_index, 0, row, column] = math.log(radius_x_cells)
                log_radii[tile.tile_index, 1, row, column] = math.log(radius_y_cells)
                radius_valid[tile.tile_index, :, row, column] = True

    # Exact positive cells always carry target 1.0 regardless of splat reach.
    gaussian.masked_fill_(center_positive, 1.0)
    result.validate(tile_count=tile_count, output_side=output_side)
    return result
