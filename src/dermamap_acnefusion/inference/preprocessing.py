"""Receipt-configured image tensor preparation for the hybrid model.

This module is deliberately deterministic and network-free.  It consumes the
sanitized RGB array produced by :mod:`dermamap_acnefusion.inference.intake`,
creates one letterboxed global view, and covers the complete source image with
overlapping square tiles.  Every transform is described by metadata that can
be audited alongside a release receipt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor
from torch.nn import functional as F

from dermamap_acnefusion.models.contracts import HybridInputBatch

from .intake import DecodedImage

CANDIDATE_SAMPLING_MODE: Final = "source_point_most_centered_covering_tile_v1"
CandidateSamplingMode = Literal["source_point_most_centered_covering_tile_v1"]

ILLUMINATION_NONE: Final = "none"
ILLUMINATION_SKIN_GREY_WORLD_V1: Final = "skin_grey_world_v1"
IlluminationNormalisation = Literal["none", "skin_grey_world_v1"]

_ILLUMINANT_GAIN_LIMIT: Final = 4.0
_ILLUMINANT_MIN_ESTIMATE: Final = 1e-6


def _srgb_to_linear(srgb: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact sRGB electro-optical transfer function on [0, 1] values."""

    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    )


def _linear_to_srgb(linear: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * np.maximum(linear, 0.0) ** (1.0 / 2.4) - 0.055,
    )


@dataclass(frozen=True, slots=True)
class IlluminationNormalisationResult:
    """Deterministic white-balance outcome for one sanitized RGB image."""

    rgb: NDArray[np.uint8]
    stage: str
    channel_gains: tuple[float, float, float]
    applied: bool


def _likely_skin_mask(linear: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Central face ellipse intersected with the 20-95th luma percentile band.

    Identical pixel selection to :func:`estimate_ita_rgb8`, so the illuminant
    is estimated from the same likely-skin population whose tone we report.
    """

    height, width = linear.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    ellipse = (
        ((yy - height / 2.0) / (0.48 * height)) ** 2 + ((xx - width / 2.0) / (0.40 * width)) ** 2
    ) <= 1.0
    if not bool(ellipse.any()):
        ellipse = np.ones((height, width), dtype=bool)
    luma = 0.2126 * linear[:, :, 0] + 0.7152 * linear[:, :, 1] + 0.0722 * linear[:, :, 2]
    low, high = np.percentile(luma[ellipse], [20.0, 95.0])
    banded = ellipse & (luma >= low) & (luma <= high)
    return banded if bool(banded.any()) else ellipse


def normalise_illumination_rgb8(
    rgb: NDArray[np.uint8],
) -> IlluminationNormalisationResult:
    """Skin-region grey-world illuminant correction, versioned v1.

    NOT ENABLED BY DEFAULT, and deliberately so.  Measured on the 229-case
    cohort, this stage makes photographic tone estimation *worse*: the
    between-patient / total ITA variance ratio falls from 0.734 (uncorrected)
    to 0.607, and median skin b* collapses from 11.5 to 1.4.  The cause is
    structural - a grey-world estimator assumes the average of the sampled
    region is neutral, but the sampled region here is almost entirely skin,
    so the estimator removes skin's own intrinsic yellowness and mistakes
    pigment for an illuminant cast.  Whole-frame Minkowski p=6 (the variant
    proposed in the build plan) degrades the ratio less, to 0.700, but still
    does not beat leaving the pixels alone.

    Cross-view tone-group agreement alone must not be used to justify a
    correction: any transform that collapses every case toward one band
    trivially maximises agreement while destroying the tone signal, which is
    exactly what this stage does.

    The implementation is retained, versioned, and receipt-bound so a future
    estimator with a skin prior (or a physical reference patch in the capture
    protocol) can be ablated against it on equal terms.  Enabling it requires
    an explicit configuration choice and should be justified by an ICC-style
    measurement, not by agreement counts.

    This function is shared byte-identically by training, inference, and the
    cohort inventory tooling; its behaviour is bound by the release receipt
    through :class:`PreprocessingConfig.illumination_normalisation`.
    """

    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("illumination input must be a uint8 NumPy array")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("illumination input must have shape [height, width, 3]")

    linear = _srgb_to_linear(rgb.astype(np.float64) / 255.0)
    estimates = np.mean(linear[_likely_skin_mask(linear)], axis=0)
    if bool(np.any(estimates < _ILLUMINANT_MIN_ESTIMATE)):
        return IlluminationNormalisationResult(
            rgb=rgb,
            stage=ILLUMINATION_SKIN_GREY_WORLD_V1,
            channel_gains=(1.0, 1.0, 1.0),
            applied=False,
        )
    gains = np.clip(
        float(np.mean(estimates)) / estimates,
        1.0 / _ILLUMINANT_GAIN_LIMIT,
        _ILLUMINANT_GAIN_LIMIT,
    )
    corrected_linear = np.clip(linear * gains[None, None, :], 0.0, 1.0)
    corrected = np.rint(_linear_to_srgb(corrected_linear) * 255.0)
    return IlluminationNormalisationResult(
        rgb=np.clip(corrected, 0.0, 255.0).astype(np.uint8),
        stage=ILLUMINATION_SKIN_GREY_WORLD_V1,
        channel_gains=(float(gains[0]), float(gains[1]), float(gains[2])),
        applied=True,
    )


def apply_illumination_normalisation(
    rgb: NDArray[np.uint8],
    stage: IlluminationNormalisation,
) -> NDArray[np.uint8]:
    """Apply the receipt-configured illumination stage; unknown stages fail closed."""

    if stage == ILLUMINATION_NONE:
        return rgb
    if stage == ILLUMINATION_SKIN_GREY_WORLD_V1:
        return normalise_illumination_rgb8(rgb).rgb
    raise ValueError(f"unsupported illumination normalisation stage: {stage!r}")


_ITA_TONE_BANDS: Final = (
    ("very_light", 55.0),
    ("light", 41.0),
    ("intermediate", 28.0),
    ("tan", 10.0),
    ("brown", -30.0),
)
_ITA_LUMA_PERCENTILE_LOW: Final = 20.0
_ITA_LUMA_PERCENTILE_HIGH: Final = 95.0


@dataclass(frozen=True, slots=True)
class ToneEstimate:
    """Individual typology angle summary for one face photograph."""

    ita_degrees: float
    tone_group: str
    lightness_median: float
    b_star_median: float
    sampled_pixel_fraction: float


def ita_tone_group(ita_degrees: float) -> str:
    for name, threshold in _ITA_TONE_BANDS:
        if ita_degrees > threshold:
            return name
    return "dark"


def estimate_ita_rgb8(rgb: NDArray[np.uint8]) -> ToneEstimate:
    """Estimate the individual typology angle over likely-skin pixels.

    Deterministic heuristic: pixels inside a central face ellipse whose luma
    falls between the 20th and 95th percentile of that ellipse (excluding deep
    shadow and specular highlight).  ITA = atan((L* - 50) / b*) in degrees over
    the median CIELAB values, D65 reference white.  This is a photographic
    tone estimate, not a diagnosis of constitutive pigmentation.
    """

    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("tone-estimate input must be a uint8 NumPy array")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("tone-estimate input must have shape [height, width, 3]")

    height, width = rgb.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    centre_y, centre_x = height / 2.0, width / 2.0
    ellipse = (
        ((yy - centre_y) / (0.48 * height)) ** 2 + ((xx - centre_x) / (0.40 * width)) ** 2
    ) <= 1.0
    if not bool(ellipse.any()):
        ellipse = np.ones((height, width), dtype=bool)

    srgb = rgb.astype(np.float64) / 255.0
    luma = 0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2]
    ellipse_luma = luma[ellipse]
    low = float(np.percentile(ellipse_luma, _ITA_LUMA_PERCENTILE_LOW))
    high = float(np.percentile(ellipse_luma, _ITA_LUMA_PERCENTILE_HIGH))
    selected = ellipse & (luma >= low) & (luma <= high)
    if not bool(selected.any()):
        selected = ellipse

    linear = _srgb_to_linear(srgb[selected])
    # ITA needs only L* and b*, so the X tristimulus is never required.
    y = linear @ np.array([0.2126729, 0.7151522, 0.0721750])
    z = linear @ np.array([0.0193339, 0.1191920, 0.9503041])
    # D65 reference white
    y_ratio, z_ratio = y / 1.0, z / 1.08883

    def _f(value: NDArray[np.float64]) -> NDArray[np.float64]:
        delta = 6.0 / 29.0
        return np.where(
            value > delta**3,
            np.cbrt(value),
            value / (3.0 * delta**2) + 4.0 / 29.0,
        )

    lightness = 116.0 * _f(y_ratio) - 16.0
    b_star = 200.0 * (_f(y_ratio) - _f(z_ratio))
    lightness_median = float(np.median(lightness))
    b_median = float(np.median(b_star))
    ita = math.degrees(math.atan2(lightness_median - 50.0, b_median))
    return ToneEstimate(
        ita_degrees=ita,
        tone_group=ita_tone_group(ita),
        lightness_median=lightness_median,
        b_star_median=b_median,
        sampled_pixel_fraction=float(selected.sum()) / float(height * width),
    )


class PreprocessingConfig(BaseModel):
    """Strict JSON contract stored in the release ``preprocessing`` artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.hybrid-preprocessing.v1"]
    colour_space: Literal["srgb"] = "srgb"
    pixel_scale: Literal["zero_to_one"] = "zero_to_one"
    exif_orientation: Literal["apply_before_tensorization"] = "apply_before_tensorization"
    # Absent in pre-v1.1 receipts; "none" preserves their exact behaviour. A
    # checkpoint trained under a future stage version fails closed here.
    illumination_normalisation: IlluminationNormalisation = ILLUMINATION_NONE
    global_resize: Literal["letterbox_bilinear"] = "letterbox_bilinear"
    global_side_px: int = Field(ge=32, le=2_048)
    tile_resize: Literal["preserve_native_or_upsample_short_side"] = (
        "preserve_native_or_upsample_short_side"
    )
    tile_side_px: int = Field(ge=32, le=2_048)
    tile_overlap_px: int = Field(ge=0, le=2_047)
    max_tiles: int = Field(ge=1, le=4_096)

    @model_validator(mode="after")
    def validate_geometry(self) -> PreprocessingConfig:
        if self.global_side_px % 16:
            raise ValueError("global_side_px must be divisible by 16")
        if self.tile_side_px % 16:
            raise ValueError("tile_side_px must be divisible by 16")
        if self.tile_overlap_px >= self.tile_side_px:
            raise ValueError("tile_overlap_px must be smaller than tile_side_px")
        return self


class PreprocessingAbstention(ValueError):
    """A safe preparation failure that should produce an abstention, not findings."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


@dataclass(frozen=True, slots=True)
class TileTransform:
    """One exact working-image crop and its source-normalized coordinates."""

    tile_index: int
    x_px: int
    y_px: int
    side_px: int
    source_box_normalized: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class PreprocessingMetadata:
    """Auditable transform metadata for one source image."""

    source_width_px: int
    source_height_px: int
    working_width_px: int
    working_height_px: int
    working_scale: float
    global_content_box_px: tuple[int, int, int, int]
    tiles: tuple[TileTransform, ...]


@dataclass(frozen=True, slots=True)
class PreparedHybridInput:
    """Validated tensors plus their deterministic spatial transform record."""

    batch: HybridInputBatch
    metadata: PreprocessingMetadata


def source_point_to_most_centered_tile(
    metadata: PreprocessingMetadata,
    *,
    source_xy_normalized: tuple[float, float],
) -> tuple[int, tuple[float, float]]:
    """Map a source-space point to one canonical covering tile.

    Overlap is required for boundary-robust proposal localization, but it also
    means that a single source point can be represented by several tile-local
    coordinates.  Candidate classification must use exactly one of those
    representations in both training and serving.  This mapper selects the
    covering tile in which the point is closest to the tile-local centre.
    Exact ties are resolved by the stable ``tile_index``.

    Tile boxes are treated as closed for this point mapping.  That keeps
    points clamped to the right or bottom source edge representable while the
    centre-distance rule still resolves shared tile boundaries
    deterministically.
    """

    source_x, source_y = source_xy_normalized
    if (
        not math.isfinite(source_x)
        or not math.isfinite(source_y)
        or not 0.0 <= source_x <= 1.0
        or not 0.0 <= source_y <= 1.0
    ):
        raise ValueError("source point must contain finite normalized coordinates in [0, 1]")

    candidates: list[tuple[float, int, tuple[float, float]]] = []
    for tile in metadata.tiles:
        x0, y0, x1, y1 = tile.source_box_normalized
        if not (x0 <= source_x <= x1 and y0 <= source_y <= y1):
            continue
        local_x = min(1.0, max(0.0, (source_x - x0) / (x1 - x0)))
        local_y = min(1.0, max(0.0, (source_y - y0) / (y1 - y0)))
        centre_distance_squared = (local_x - 0.5) ** 2 + (local_y - 0.5) ** 2
        candidates.append(
            (
                centre_distance_squared,
                tile.tile_index,
                (local_x, local_y),
            )
        )

    if not candidates:
        raise ValueError("source point is not covered by the deterministic tile plan")
    _, tile_index, local_xy = min(candidates, key=lambda item: (item[0], item[1]))
    return tile_index, local_xy


def _resize(rgb: Tensor, *, height: int, width: int) -> Tensor:
    if rgb.shape[-2:] == (height, width):
        return rgb
    resized = F.interpolate(
        rgb,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    # The antialias kernel is not strictly interpolating, so a saturated input
    # can land a few ULP outside [0, 1] (observed 1.00000012). That is float
    # rounding in a resampling of already-valid pixels, not out-of-range
    # evidence, and the downstream tensor contract rejects it. Clamp here so
    # the guarantee holds exactly, at the one place the deviation is created.
    return resized.clamp_(0.0, 1.0)


def _axis_starts(length: int, side: int, overlap: int) -> tuple[int, ...]:
    if length < side:
        raise ValueError("working image side cannot be smaller than tile side")
    if length == side:
        return (0,)
    step = side - overlap
    starts = list(range(0, length - side + 1, step))
    last = length - side
    if starts[-1] != last:
        starts.append(last)
    return tuple(starts)


def _global_view(rgb: Tensor, side: int) -> tuple[Tensor, Tensor, tuple[int, int, int, int]]:
    _, source_height, source_width = rgb.shape
    scale = min(side / source_width, side / source_height)
    resized_width = max(1, min(side, round(source_width * scale)))
    resized_height = max(1, min(side, round(source_height * scale)))
    resized = _resize(
        rgb.unsqueeze(0),
        height=resized_height,
        width=resized_width,
    ).squeeze(0)
    x0 = (side - resized_width) // 2
    y0 = (side - resized_height) // 2
    global_rgb = rgb.new_zeros((3, side, side))
    global_rgb[:, y0 : y0 + resized_height, x0 : x0 + resized_width] = resized
    valid = torch.zeros((1, side, side), dtype=torch.bool, device=rgb.device)
    valid[:, y0 : y0 + resized_height, x0 : x0 + resized_width] = True
    return (
        global_rgb,
        valid,
        (x0, y0, x0 + resized_width, y0 + resized_height),
    )


def prepare_hybrid_input(
    decoded: DecodedImage,
    config: PreprocessingConfig,
) -> PreparedHybridInput:
    """Create a complete, deterministic one-image ``HybridInputBatch``.

    Small sources are uniformly upsampled only enough to make one native tile.
    This never creates evidence: the original dimensions remain available to
    the independent abstention policy.
    """

    source_height, source_width, channels = decoded.rgb.shape
    if channels != 3:
        raise PreprocessingAbstention("other", "sanitized RGB input must have three channels")
    source_rgb = apply_illumination_normalisation(
        decoded.rgb,
        config.illumination_normalisation,
    )
    rgb = torch.tensor(source_rgb, dtype=torch.float32).permute(2, 0, 1).contiguous()
    rgb = rgb.div_(255.0)

    global_rgb, global_valid, global_box = _global_view(rgb, config.global_side_px)

    # Upsample tiny sources so one native tile fits; downscale large sources so
    # the sliding-window tile grid stays within the receipt-approved envelope.
    working_scale = max(
        1.0,
        config.tile_side_px / source_width,
        config.tile_side_px / source_height,
    )
    working_width = max(config.tile_side_px, round(source_width * working_scale))
    working_height = max(config.tile_side_px, round(source_height * working_scale))

    def _grid_count(width: int, height: int) -> int:
        return len(_axis_starts(width, config.tile_side_px, config.tile_overlap_px)) * len(
            _axis_starts(height, config.tile_side_px, config.tile_overlap_px)
        )

    if _grid_count(working_width, working_height) > config.max_tiles:
        # Binary-search the largest uniform scale that fits max_tiles.
        lo = float(config.tile_side_px) / float(max(source_width, source_height))
        hi = min(working_scale, 1.0)
        best_scale = lo
        best_w = config.tile_side_px
        best_h = config.tile_side_px
        for _ in range(48):
            mid = (lo + hi) / 2.0
            cand_w = max(config.tile_side_px, round(source_width * mid))
            cand_h = max(config.tile_side_px, round(source_height * mid))
            if _grid_count(cand_w, cand_h) <= config.max_tiles:
                best_scale = mid
                best_w = cand_w
                best_h = cand_h
                lo = mid
            else:
                hi = mid
        # Final clamp: if even tile-sized still overflows (pathological config), abstain.
        if _grid_count(best_w, best_h) > config.max_tiles:
            raise PreprocessingAbstention(
                "other",
                "the image requires more tiles than the receipt-approved runtime envelope",
            )
        working_scale = best_scale
        working_width = best_w
        working_height = best_h

    working = _resize(
        rgb.unsqueeze(0),
        height=working_height,
        width=working_width,
    ).squeeze(0)

    x_starts = _axis_starts(
        working_width,
        config.tile_side_px,
        config.tile_overlap_px,
    )
    y_starts = _axis_starts(
        working_height,
        config.tile_side_px,
        config.tile_overlap_px,
    )
    tile_count = len(x_starts) * len(y_starts)
    if tile_count > config.max_tiles:
        raise PreprocessingAbstention(
            "other",
            "the image requires more tiles than the receipt-approved runtime envelope",
        )

    tiles: list[Tensor] = []
    boxes: list[tuple[float, float, float, float]] = []
    transforms: list[TileTransform] = []
    for y in y_starts:
        for x in x_starts:
            tile_index = len(tiles)
            tiles.append(
                working[
                    :,
                    y : y + config.tile_side_px,
                    x : x + config.tile_side_px,
                ]
            )
            box = (
                x / working_width,
                y / working_height,
                (x + config.tile_side_px) / working_width,
                (y + config.tile_side_px) / working_height,
            )
            boxes.append(box)
            transforms.append(
                TileTransform(
                    tile_index=tile_index,
                    x_px=x,
                    y_px=y,
                    side_px=config.tile_side_px,
                    source_box_normalized=box,
                )
            )

    tile_rgb = torch.stack(tiles)
    batch = HybridInputBatch(
        global_rgb=global_rgb.unsqueeze(0),
        global_valid_mask=global_valid.unsqueeze(0),
        tile_rgb=tile_rgb,
        tile_valid_mask=torch.ones(
            (tile_count, 1, config.tile_side_px, config.tile_side_px),
            dtype=torch.bool,
        ),
        tile_source_index=torch.zeros(tile_count, dtype=torch.int64),
        tile_boxes_normalized=torch.tensor(boxes, dtype=torch.float32),
    )
    batch.validate()
    return PreparedHybridInput(
        batch=batch,
        metadata=PreprocessingMetadata(
            source_width_px=source_width,
            source_height_px=source_height,
            working_width_px=working_width,
            working_height_px=working_height,
            working_scale=working_scale,
            global_content_box_px=global_box,
            tiles=tuple(transforms),
        ),
    )
