"""Per-region involvement: affected area and erythema intensity.

Two measurements a clinician makes by eye and currently cannot get from the
lesion counts alone:

    Affected area   What proportion of each facial region carries lesions.
                    Ten papules clustered on one cheek and ten scattered over
                    the whole face are the same count and a different disease.

    Erythema        How inflamed the region is as a field, independent of
                    whether discrete lesions were resolved. Confluent
                    inflammation raises this even where no single lesion can
                    be picked out, which is exactly where counting fails.

Both are expressed against the patient's own uninvolved skin, so neither is a
fixed-colour threshold and both behave the same across the Fitzpatrick range.

WHY AREA IS NOT A LESION COUNT
------------------------------
Counting saturates. Past roughly forty lesions the count becomes an artefact of
the detector's suppression radius rather than of the disease, and confluent
inflammation defeats it entirely because there are no separable lesions left to
count. Area keeps rising after the count stops meaning anything, which makes it
the more honest severity signal in exactly the severe cases that matter most.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

# Region boxes in normalised face-bounding-box coordinates: (x0, y0, x1, y1).
# Deliberately coarse. These orient a reader to "left cheek" rather than claim
# an anatomical segmentation, which would need a landmark model.
REGION_BOXES: Final = {
    "forehead": (0.15, 0.00, 0.85, 0.30),
    "left_cheek": (0.00, 0.30, 0.36, 0.75),
    "right_cheek": (0.64, 0.30, 1.00, 0.75),
    "nose_perioral": (0.36, 0.30, 0.64, 0.80),
    "chin": (0.25, 0.75, 0.75, 1.00),
}

REGION_LABELS: Final = {
    "forehead": "Forehead",
    "left_cheek": "Left cheek",
    "right_cheek": "Right cheek",
    "nose_perioral": "Nose / perioral",
    "chin": "Chin",
}


@dataclass(frozen=True, slots=True)
class RegionInvolvement:
    region: str
    display_name: str
    assessable_fraction: float
    affected_area_fraction: float
    erythema_index: float
    erythema_band: str

    @property
    def is_assessable(self) -> bool:
        """Whether enough skin was visible in this region to say anything.

        A region mostly hidden by hair or turned away from the camera produces
        a confident-looking zero otherwise, which reads as "clear" when it
        means "not seen".
        """

        return self.assessable_fraction >= 0.15


def erythema_band(index: float) -> str:
    """Bands chosen so 'none' means indistinguishable from the patient's own skin."""

    if index < 0.5:
        return "none"
    if index < 1.5:
        return "mild"
    if index < 3.0:
        return "moderate"
    return "marked"


def _region_masks(mask: Tensor) -> dict[str, Tensor]:
    """Slice the face bounding box into coarse regions."""

    rows = torch.nonzero(mask.any(dim=1), as_tuple=False).flatten()
    columns = torch.nonzero(mask.any(dim=0), as_tuple=False).flatten()
    if rows.numel() < 4 or columns.numel() < 4:
        return {}
    top, bottom = int(rows[0]), int(rows[-1])
    left, right = int(columns[0]), int(columns[-1])
    height = max(1, bottom - top)
    width = max(1, right - left)

    grid_rows = torch.arange(mask.shape[0], dtype=torch.float32)[:, None]
    grid_columns = torch.arange(mask.shape[1], dtype=torch.float32)[None, :]
    normalised_y = (grid_rows - top) / height
    normalised_x = (grid_columns - left) / width

    output: dict[str, Tensor] = {}
    for name, (x0, y0, x1, y1) in REGION_BOXES.items():
        output[name] = (
            (normalised_x >= x0) & (normalised_x < x1) & (normalised_y >= y0) & (normalised_y < y1)
        )
    return output


def measure_regions(
    skin_mask: NDArray[np.bool_],
    redness_z: Tensor,
    lesion_positions: list[tuple[float, float, float]],
) -> tuple[RegionInvolvement, ...]:
    """Measure area involvement and erythema per facial region.

    ``lesion_positions`` are ``(x_px, y_px, radius_px)`` in the same working
    resolution as ``skin_mask`` and ``redness_z``.
    """

    mask = torch.from_numpy(np.ascontiguousarray(skin_mask))
    regions = _region_masks(mask)
    if not regions:
        return ()

    # Paint the lesion footprints so area can be measured as coverage rather
    # than inferred from counts and an assumed size.
    height, width = mask.shape
    lesion_area = torch.zeros((height, width), dtype=torch.bool)
    if lesion_positions:
        grid_rows = torch.arange(height, dtype=torch.float32)[:, None]
        grid_columns = torch.arange(width, dtype=torch.float32)[None, :]
        for x, y, radius in lesion_positions:
            reach = max(2.0, radius)
            row_low = max(0, int(y - reach) - 1)
            row_high = min(height, int(y + reach) + 2)
            column_low = max(0, int(x - reach) - 1)
            column_high = min(width, int(x + reach) + 2)
            if row_high <= row_low or column_high <= column_low:
                continue
            local_rows = grid_rows[row_low:row_high]
            local_columns = grid_columns[:, column_low:column_high]
            disc = ((local_rows - y) ** 2 + (local_columns - x) ** 2) <= reach**2
            lesion_area[row_low:row_high, column_low:column_high] |= disc

    output: list[RegionInvolvement] = []
    for name, region_mask in regions.items():
        region_pixels = float(region_mask.sum())
        if region_pixels <= 0:
            continue
        assessable = region_mask & mask
        assessable_pixels = float(assessable.sum())
        assessable_fraction = assessable_pixels / region_pixels
        if assessable_pixels <= 0:
            output.append(
                RegionInvolvement(
                    region=name,
                    display_name=REGION_LABELS[name],
                    assessable_fraction=0.0,
                    affected_area_fraction=0.0,
                    erythema_index=0.0,
                    erythema_band="none",
                )
            )
            continue

        affected = float((lesion_area & assessable).sum()) / assessable_pixels
        # Field erythema: mean positive redness excursion over assessable skin.
        values = redness_z[assessable]
        index = float(values.clamp_min(0.0).mean()) if values.numel() else 0.0
        output.append(
            RegionInvolvement(
                region=name,
                display_name=REGION_LABELS[name],
                assessable_fraction=round(assessable_fraction, 3),
                affected_area_fraction=round(affected, 4),
                erythema_index=round(index, 2),
                erythema_band=erythema_band(index),
            )
        )
    return tuple(output)
