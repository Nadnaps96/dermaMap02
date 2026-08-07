"""Deterministic image-analysis lesion finder for face photographs.

WHAT THIS IS
------------
A principled, fully deterministic computer-vision detector. It segments skin,
removes non-skin facial structure, and finds lesion-like blobs by their local
colour contrast against each individual's own surrounding skin.

WHAT THIS IS NOT
----------------
It is not a trained model and it has never been compared against dermatologist
ground truth, because no such labels exist for this cohort. It measures visible
photographic contrast, which correlates with but is not identical to clinical
lesion counts. No accuracy figure may be quoted from it.

WHY IT WORKS ACROSS SKIN TONES
------------------------------
Every decision threshold is expressed as a robust z-score against the person's
*own* skin, using median and median-absolute-deviation. Nothing compares a
pixel to a fixed colour. A faint papule on Fitzpatrick VI skin and an obvious
one on Fitzpatrick II skin both register as "redder than the surrounding
cheek", which is what a clinician actually reads. A fixed redness threshold —
the approach the first weak-label heuristic took — systematically under-detects
darker skin, which is the exact failure this project exists to avoid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from .face_detection import FaceBox, detect_face
from .morphology import (
    LesionClass,
    LesionFeatures,
    classify_lesion,
    millimetres_per_pixel,
    size_band,
)
from .regional import measure_regions

# Working resolution. A 1 mm open comedone must span several pixels to be
# separable from skin texture, and at 900 px a face occupying half the frame
# gave roughly 3 px per millimetre — enough for a papule, too coarse for a
# blackhead. 2000 px roughly doubles the linear detail. Cost is bounded because
# every filter here is separable and therefore linear in pixel count.
WORKING_LONG_EDGE_PX = 2000

# Skin segmentation runs here instead; its iterative passes scale with image
# diameter, and the face outline needs no fine detail.
SEGMENTATION_LONG_EDGE_PX = 640


@dataclass(frozen=True, slots=True)
class Lesion:
    """One detected lesion in working-image pixel coordinates."""

    x: float
    y: float
    radius: float
    lesion_class: LesionClass
    score: float
    diameter_mm: float
    size_band: str
    redness_z: float
    darkness_z: float

    def to_normalised_box(self, width: int, height: int) -> tuple[float, float, float, float]:
        return (
            max(0.0, (self.x - self.radius) / width),
            max(0.0, (self.y - self.radius) / height),
            min(1.0, (self.x + self.radius) / width),
            min(1.0, (self.y + self.radius) / height),
        )


@dataclass(frozen=True, slots=True)
class DetectionResult:
    lesions: tuple[Lesion, ...]
    skin_mask: NDArray[np.bool_]
    working_rgb: NDArray[np.uint8]
    scale: float
    # Photometric context of this capture. Recorded so two visits can be
    # tested for comparability before any change figure is reported.
    mean_luma: float = 0.0
    face_width_px: float = 0.0
    focus_laplacian_variance: float = 0.0
    # Per-region area involvement and field erythema. Counting saturates in
    # confluent disease; area and erythema keep rising after it stops meaning
    # anything.
    regions: tuple = ()

    @property
    def counts(self) -> dict[str, int]:
        output: dict[str, int] = {}
        for lesion in self.lesions:
            output[lesion.lesion_class] = output.get(lesion.lesion_class, 0) + 1
        return output


# ---------------------------------------------------------------- colour ----


def _srgb_to_linear(srgb: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(
        np.float32
    )


def to_lab(rgb: NDArray[np.uint8]) -> tuple[NDArray[np.float32], ...]:
    """Return CIELAB L*, a*, b* planes under a D65 white point."""

    linear = _srgb_to_linear(rgb.astype(np.float32) / 255.0)
    x = linear @ np.array([0.4124564, 0.3575761, 0.1804375], dtype=np.float32)
    y = linear @ np.array([0.2126729, 0.7151522, 0.0721750], dtype=np.float32)
    z = linear @ np.array([0.0193339, 0.1191920, 0.9503041], dtype=np.float32)

    def f(value: NDArray[np.float32]) -> NDArray[np.float32]:
        delta = 6.0 / 29.0
        return np.where(
            value > delta**3,
            np.cbrt(np.maximum(value, 1e-8)),
            value / (3.0 * delta**2) + 4.0 / 29.0,
        ).astype(np.float32)

    fx, fy, fz = f(x / 0.95047), f(y), f(z / 1.08883)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


# ---------------------------------------------------------------- filters ---


def _gaussian_kernel(sigma: float) -> Tensor:
    radius = max(1, round(3.0 * sigma))
    positions = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-(positions**2) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def _blur(plane: Tensor, sigma: float) -> Tensor:
    """Separable Gaussian blur with edge replication."""

    kernel = _gaussian_kernel(sigma)
    radius = (kernel.numel() - 1) // 2
    view = plane[None, None]
    view = F.pad(view, (radius, radius, 0, 0), mode="replicate")
    view = F.conv2d(view, kernel.view(1, 1, 1, -1))
    view = F.pad(view, (0, 0, radius, radius), mode="replicate")
    view = F.conv2d(view, kernel.view(1, 1, -1, 1))
    return view[0, 0]


def _masked_blur(plane: Tensor, mask: Tensor, sigma: float) -> Tensor:
    """Blur that only averages over masked-in pixels.

    Without this, skin near the jawline or hairline gets its local background
    pulled toward dark hair, inventing a bright "lesion" at every boundary.
    """

    weight = mask.to(dtype=torch.float32)
    numerator = _blur(plane * weight, sigma)
    denominator = _blur(weight, sigma).clamp_min(1e-6)
    return numerator / denominator


def _masked_blur_large(plane: Tensor, mask: Tensor, sigma: float) -> Tensor:
    """Large-sigma masked blur, evaluated at reduced resolution.

    The local-background estimate uses a sigma around a twelfth of the face
    width, which at detection resolution means a kernel several hundred pixels
    wide — the dominant cost in the whole detector. The result is by
    construction smooth at that scale, so nothing is lost by computing it on a
    downsampled copy and interpolating back.
    """

    if sigma <= 8.0:
        return _masked_blur(plane, mask, sigma)
    height, width = plane.shape
    factor = max(1, int(sigma // 8))
    small_size = (max(8, height // factor), max(8, width // factor))
    small_plane = F.interpolate(plane[None, None], size=small_size, mode="area")[0, 0]
    small_mask = (
        F.interpolate(mask[None, None].to(dtype=torch.float32), size=small_size, mode="area")[0, 0]
        > 0.4
    )
    if not bool(small_mask.any()):
        return _masked_blur(plane, mask, sigma)
    blurred = _masked_blur(small_plane, small_mask, sigma / factor)
    return F.interpolate(blurred[None, None], size=(height, width), mode="bilinear")[0, 0]


def _binary_dilate(mask: Tensor, radius: int) -> Tensor:
    """Dilate by a square structuring element of side ``2 * radius + 1``.

    Applied as two one-dimensional passes rather than one square kernel. A
    square structuring element is separable under max, so a row pass followed
    by a column pass is *exactly* the square dilation, not an approximation of
    it — but it costs O(radius) comparisons per pixel instead of O(radius**2).

    That distinction dominated the whole detector's runtime. The radii here are
    derived from face width (the interior erosion is a fortieth of it), so on a
    2000 px working image they reach 30-60 px, where the square kernel spends
    roughly 10,000 comparisons per pixel across four million pixels. Profiling
    put 94% of total wall time in this one function.
    """

    if radius <= 0:
        return mask
    size = 2 * radius + 1
    view = mask.to(dtype=torch.float32)[None, None]
    view = F.max_pool2d(view, (1, size), stride=1, padding=(0, radius))
    view = F.max_pool2d(view, (size, 1), stride=1, padding=(radius, 0))
    return view[0, 0] > 0.5


def _binary_erode(mask: Tensor, radius: int) -> Tensor:
    return ~_binary_dilate(~mask, radius)


# ------------------------------------------------------------ skin region ---


def segment_skin(rgb: NDArray[np.uint8], box: FaceBox | None = None) -> Tensor:
    """Segment facial skin, excluding hair, brows, eyes, lips and background.

    Chrominance-based skin detection first (which is largely tone-invariant
    because melanin moves luminance far more than it moves Cr/Cb), then removal
    of the dark facial structures that sit *inside* the skin envelope.

    ``box``, when supplied, is a located face. It replaces the guessed centred
    ellipse with one fitted to the actual face and gives the hue gate a
    reliable place to sample skin from. Both matter most in exactly the frames
    the geometric prior handles worst: an off-centre subject, or a background
    that occupies more of the frame than the patient does.
    """

    array = rgb.astype(np.float32)
    red, green, blue = array[:, :, 0], array[:, :, 1], array[:, :, 2]
    cr = 128.0 + (0.5 * red - 0.418688 * green - 0.081312 * blue)
    cb = 128.0 + (-0.168736 * red - 0.331264 * green + 0.5 * blue)
    luma = 0.299 * red + 0.587 * green + 0.114 * blue

    skin = (
        (cr >= 133.0)
        & (cr <= 180.0)
        & (cb >= 71.0)
        & (cb <= 130.0)
        & (luma > 40.0)
        & (red > green)
        & (green > blue * 0.85)
    )
    mask = torch.from_numpy(skin)

    # Close small gaps (lesions and stubble punch holes in the raw mask), then
    # open to drop thin background slivers of similar chrominance.
    mask = _binary_erode(_binary_dilate(mask, 5), 5)
    mask = _binary_dilate(_binary_erode(mask, 3), 3)
    # Drop skin-coloured surroundings before anything topological runs. A wall
    # or carton bridged to the face survives every erosion and component step
    # below, so it has to go while it can still be told apart by colour.
    mask = _remove_off_hue_regions(rgb, mask, box)
    # Fill interior holes so eyes and brows do not split the face into pieces
    # and hand component selection to the chest instead.
    mask = _fill_holes(mask)
    # Warm walls, wooden doors and skin-toned clothing pass any chrominance
    # skin test, and they touch the face at the hairline or jaw, so a plain
    # connected-component step happily returns face-plus-wall. Eroding first
    # severs thin bridges; the geometric prior below handles the broad ones.
    separation = max(4, round(0.02 * math.sqrt(float(mask.sum()) + 1.0)))
    core = _binary_erode(mask, separation)
    core = (
        _select_face_component(core)
        if box is None
        else _select_component_overlapping_box(core, box)
    )
    if bool(core.any()):
        mask = _binary_dilate(core, separation + 2) & mask
        mask = _keep_component_overlapping(mask, core)
    elif box is None:
        mask = _select_face_component(mask)
    else:
        mask = _select_component_overlapping_box(mask, box)
    if box is None:
        mask = _apply_face_prior(mask)
        mask = _cut_below_neck(mask)
    else:
        # A fitted ellipse already excludes the neck and chest, and the
        # narrowest-row heuristic misreads a jaw as a neck often enough that
        # running it as well only loses jawline skin.
        mask = _apply_detected_face_prior(mask, box)

    # Eyes, brows and lips by position where they are known. This is both more
    # accurate and far safer than removing them by colour, because it cannot
    # touch skin elsewhere on the face.
    landmarks_used = box is not None and box.has_landmarks
    if landmarks_used:
        mask = _remove_landmark_features(mask, box)

    # Facial structure that is skin-coloured at the edges but must not be
    # searched for lesions: eyes, brows, nostrils, lips, and shadowed hair.
    lightness = torch.from_numpy(luma)
    inside = lightness[mask]
    if inside.numel() > 32:
        median = inside.median()
        deviation = (inside - median).abs().median().clamp_min(1.0)
        # Deep shadow relative to this person's own face.
        too_dark = lightness < (median - 2.6 * deviation)
        # Removed with a generous margin, because what produces false comedones
        # is not the dark core but the diffuse fringe of stray hairs around it.
        #
        # Exempting lesion-sized dark specks from this was tried, on the theory
        # that a blackhead is exactly such a speck and should stay in the search
        # region. It made matters worse: the specks that survived were
        # overwhelmingly hair rather than comedones, and findings rose on every
        # bearded capture. The fringe matters more than the core.
        mask &= ~_binary_dilate(too_dark & mask, 8)

    if not landmarks_used:
        mask = _remove_saturated_lip_and_eye_regions(rgb, mask)
    mask = _remove_hair_textured_regions(luma, mask)
    # Pull the boundary in so hairline and jaw edges cannot seed detections.
    return _binary_erode(mask, 4)


def _remove_off_hue_regions(
    rgb: NDArray[np.uint8], mask: Tensor, box: FaceBox | None = None
) -> Tensor:
    """Remove broad regions whose hue is not skin's.

    Chrominance skin gates admit anything skin-coloured, and in this cohort
    that is the single largest source of wrong answers. Painted walls,
    cardboard cartons, wooden doors and pink clothing all satisfy every
    Cr/Cb test, they touch the face at the hairline or jaw so no
    connected-component step separates them, and once inside the mask they
    contribute dozens of false lesions along their mortar lines, tape seams and
    lace edges — enough to swamp the real findings entirely.

    Hue separates them where chroma and lightness cannot. Melanin and
    haemoglobin move skin's lightness and saturation enormously but move its
    *hue* very little, so the CIELAB hue angle of facial skin sits in a narrow
    band across the whole Fitzpatrick range, whereas the objects behind the
    patient generally do not:

        skin              37-53 degrees (measured here, light through dark)
        pink paint         8 degrees
        cardboard         72 degrees
        pink clothing     -2 degrees
        dark hair        -12 degrees

    Two safeguards keep this from becoming a fixed colour rule of the kind this
    detector otherwise avoids.

    First the band is anchored on the image's own median hue rather than an
    absolute constant, so a tungsten-lit capture — which shifts every hue in
    the frame together — is not penalised. The anchor is clamped to the skin
    locus so that a frame more than half filled with wall cannot drag the band
    onto the wall and reject the face instead.

    Second, only regions far broader than any lesion are removed. An inflamed
    papule is by definition off-hue against its surrounding skin, so a plain
    per-pixel hue mask would delete precisely what is being looked for. Opening
    the off-hue set at well above lesion scale keeps every small excursion and
    removes only the large flat expanses that are the actual problem.
    """

    if not bool(mask.any()):
        return mask
    _, a_star, b_star = to_lab(rgb)
    a_plane = torch.from_numpy(np.ascontiguousarray(a_star))
    b_plane = torch.from_numpy(np.ascontiguousarray(b_star))
    hue = torch.rad2deg(torch.atan2(b_plane, a_plane))
    chroma = torch.sqrt(a_plane**2 + b_plane**2)

    # Hue is meaningless as chroma approaches zero, so near-neutral pixels
    # (specular highlights on skin, mostly) are never judged by it.
    coloured = mask & (chroma > 4.0)
    if int(coloured.sum()) < 64:
        return mask

    # The anchor has to come from skin, and taking it from the whole mask does
    # not achieve that: where a wall fills more of the frame than the face, the
    # median hue *is* the wall's, and the gate then rejects the patient and
    # keeps the wall. Sampling inside the detected face removes the ambiguity.
    sample_region = coloured
    if box is not None:
        height, width = mask.shape
        rows = torch.arange(height, dtype=torch.float32)[:, None]
        columns = torch.arange(width, dtype=torch.float32)[None, :]
        centre_x, centre_y = box.centre
        # Mid-face only: the cheeks and nose are reliably skin, while the upper
        # third of the box is often brow and hair.
        inner = ((rows - centre_y - 0.10 * box.height).abs() < 0.30 * box.height) & (
            (columns - centre_x).abs() < 0.32 * box.width
        )
        candidate = coloured & inner
        if int(candidate.sum()) >= 64:
            sample_region = candidate

    sample = hue[sample_region]
    anchor = float(sample.median())
    if box is None:
        # Without a located face the anchor may still be sitting on background,
        # so it is clamped into the skin locus as a last line of defence.
        anchor = min(80.0, max(32.0, anchor))

    difference = (hue - anchor).abs()
    off_hue = (difference > 26.0) & coloured

    # Close before opening. Walls and cartons are not uniformly off-hue — mortar
    # lines, tape seams and highlights punch holes through the off-hue set — and
    # eroding first destroyed those fragmented regions before they could be
    # removed, which made an earlier version of this gate silently do nothing on
    # exactly the captures it was written for.
    face_width = math.sqrt(float(mask.sum()))
    radius = max(4, round(0.035 * face_width))
    solid = _binary_erode(_binary_dilate(off_hue, radius), radius)
    broad = _binary_dilate(_binary_erode(solid, radius), radius)
    remaining = mask & ~broad
    # If this would take nearly everything, the assumption has failed for this
    # frame and the unfiltered mask is the safer answer.
    if float(remaining.sum()) < 0.20 * float(mask.sum()):
        return mask
    return remaining


def _remove_hair_textured_regions(luma: NDArray[np.float32], mask: Tensor) -> Tensor:
    """Exclude beard, moustache and stubble.

    Facial hair is the single largest source of false lesions on male faces:
    individual hairs are dark, small, and round-ish at this resolution, which
    is exactly the blob signature a lesion detector looks for. Hair is
    separable by *texture* rather than colour — it oscillates rapidly, so the
    local standard deviation of luminance at fine scale stays persistently
    high across a whole region, whereas a lesion is a single isolated
    excursion on otherwise smooth skin.
    """

    plane = torch.from_numpy(np.ascontiguousarray(luma))
    if not bool(mask.any()):
        return mask
    face_width = math.sqrt(float(mask.sum()))
    fine = max(1.0, face_width / 200.0)
    coarse = max(3.0, face_width / 22.0)

    mean_fine = _masked_blur(plane, mask, fine)
    variance = _masked_blur((plane - mean_fine) ** 2, mask, fine).clamp_min(0.0)
    roughness = torch.sqrt(variance)
    # Average the roughness over a region much larger than one lesion, so an
    # isolated papule cannot look like a hairy patch.
    regional_roughness = _masked_blur(roughness, mask, coarse)

    inside = regional_roughness[mask]
    if inside.numel() < 32:
        return mask
    median = inside.median()
    deviation = (inside - median).abs().median().clamp_min(1e-3)
    hairy = (regional_roughness > median + 3.0 * deviation) & mask
    # The margin matters more than the core. A beard does not end at a line; it
    # thins into stubble that is too sparse to raise regional roughness above
    # the threshold but still dark enough, hair by hair, to read as a blackhead.
    # A fixed five-pixel dilation left that fringe behind, and on bearded
    # captures it produced a dense arc of false comedones tracing the jaw. The
    # margin is scaled to the face so it behaves the same at any capture size.
    margin = max(6, round(0.022 * face_width))
    hairy = _binary_dilate(_binary_erode(hairy, 3), margin)
    remaining = mask & ~hairy
    # Never let this remove most of the face; if it does, the assumption has
    # failed for this image and the raw mask is the safer answer.
    if float(remaining.sum()) < 0.45 * float(mask.sum()):
        return mask
    return remaining


def _fill_holes(mask: Tensor) -> Tensor:
    """Fill enclosed background holes by flood-filling inward from the border."""

    background = ~mask
    reachable = torch.zeros_like(mask)
    reachable[0, :] = background[0, :]
    reachable[-1, :] = background[-1, :]
    reachable[:, 0] = background[:, 0]
    reachable[:, -1] = background[:, -1]
    for _ in range(160):
        grown = _binary_dilate(reachable, 2) & background
        if bool(torch.equal(grown, reachable)):
            break
        reachable = grown
    return mask | (background & ~reachable)


def _components(mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Label connected regions via iterative max propagation.

    Propagation moves one pixel per iteration, so a full-resolution face needs
    ~1000 rounds to converge. Labelling on a reduced-scale copy makes each
    round cover several source pixels; an unconverged run silently returns
    fragments of one region, which previously handed face selection to a
    stray patch of neck.
    """

    height, width = mask.shape
    factor = max(1, math.ceil(max(height, width) / 220.0))
    small = mask
    if factor > 1:
        small = (
            F.max_pool2d(mask.to(dtype=torch.float32)[None, None], factor, stride=factor)[0, 0]
            > 0.5
        )
    small_height, small_width = small.shape
    labels = torch.arange(small_height * small_width, dtype=torch.float32).reshape(
        small_height, small_width
    )
    labels = torch.where(small, labels, torch.full_like(labels, -1.0))
    for _ in range(small_height + small_width + 8):
        pooled = F.max_pool2d(labels[None, None], 3, stride=1, padding=1)[0, 0]
        updated = torch.where(small, pooled, torch.full_like(labels, -1.0))
        if bool(torch.equal(updated, labels)):
            break
        labels = updated
    if factor > 1:
        labels = F.interpolate(labels[None, None], size=(height, width), mode="nearest")[0, 0]
    labels = torch.where(mask, labels, torch.full_like(labels, -1.0))
    valid = labels[mask]
    values, counts = torch.unique(valid, return_counts=True)
    return labels, values, counts


def _remove_landmark_features(mask: Tensor, box: FaceBox) -> Tensor:
    """Exclude the eyes, brows and lips using their located positions.

    Once background was rejected, this became the dominant error. Eyebrow
    hairs, eyelashes and the vermilion border produced dense rows of false
    "comedones" — on one capture roughly thirty-five of fifty-one findings sat
    on the brow line, the lash line and the lip edge, and seven of eighty-five
    images were similarly dominated.

    Colour cannot fix it. A single dark brow hair against skin and the oxidised
    plug of an open comedone are the same small dark blob at this resolution,
    and any threshold that removes one removes the other. Position can fix it,
    because a brow is only ever above an eye.

    Every region is sized in interocular distances rather than pixels or box
    fractions, so the exclusions track the face through scale and through the
    foreshortening of an oblique view.

    The brow region deliberately extends well above the eye. Brows sit roughly
    0.3-0.5 interocular distances above the eye centre and have a diffuse
    fringe of stray hairs above that, and a tight exclusion leaves exactly that
    fringe behind — which is what was being counted.
    """

    if not box.has_landmarks:
        return mask
    height, width = mask.shape
    rows = torch.arange(height, dtype=torch.float32)[:, None].expand(height, width)
    columns = torch.arange(width, dtype=torch.float32)[None, :].expand(height, width)
    unit = box.interocular_distance
    remove = torch.zeros_like(mask)

    def ellipse(
        centre: tuple[float, float], radius_x: float, radius_y: float, shift_y: float = 0.0
    ) -> Tensor:
        return ((rows - (centre[1] + shift_y)) / radius_y) ** 2 + (
            (columns - centre[0]) / radius_x
        ) ** 2 <= 1.0

    for eye in (box.right_eye, box.left_eye):
        if eye is None:
            continue
        # Eye socket, then the brow above it as a separate taller region.
        remove |= ellipse(eye, 0.42 * unit, 0.30 * unit)
        remove |= ellipse(eye, 0.52 * unit, 0.34 * unit, shift_y=-0.38 * unit)

    if box.right_mouth is not None and box.left_mouth is not None:
        mouth_x = 0.5 * (box.right_mouth[0] + box.left_mouth[0])
        mouth_y = 0.5 * (box.right_mouth[1] + box.left_mouth[1])
        mouth_width = max(
            0.5 * unit,
            math.hypot(
                box.left_mouth[0] - box.right_mouth[0], box.left_mouth[1] - box.right_mouth[1]
            ),
        )
        # Lips only. Kept tight vertically because perioral skin immediately
        # above and below the vermilion is a genuine acne site, and an earlier
        # colour-based version of this erased the whole chin.
        remove |= ellipse((mouth_x, mouth_y), 0.62 * mouth_width, 0.34 * unit)

    remaining = mask & ~remove
    return remaining if bool(remaining.any()) else mask


def _select_component_overlapping_box(mask: Tensor, box: FaceBox) -> Tensor:
    """Keep the skin region that overlaps the located face.

    The area-and-position heuristic this replaces picks the largest
    upper-centre region, which on a shirtless or low-necked capture is the
    chest rather than the face. That was survivable while the elliptical prior
    was a guess centred on the frame, because the two errors overlapped; once
    the prior is fitted to the real face, selecting the chest leaves almost
    nothing behind — one capture in this batch fell to 2% of the face box and
    returned no findings at all.
    """

    height, width = mask.shape
    centre_x, centre_y = box.centre
    rows = torch.arange(height, dtype=torch.float32)[:, None].expand(height, width)
    columns = torch.arange(width, dtype=torch.float32)[None, :].expand(height, width)
    seed = ((rows - centre_y).abs() < 0.40 * box.height) & (
        (columns - centre_x).abs() < 0.40 * box.width
    )
    overlapping = _keep_component_overlapping(mask, seed & mask)
    return overlapping if bool(overlapping.any()) else mask


def _apply_detected_face_prior(mask: Tensor, box: FaceBox) -> Tensor:
    """Restrict the skin region to an ellipse fitted to the detected face.

    The detector's box spans roughly brow to chin, so it is widened to take in
    the forehead and jaw that carry lesions but sit outside it. The margins are
    deliberately generous: clipping real skin costs recall directly, whereas
    the colour and texture stages downstream can still reject whatever extra
    background this lets through.
    """

    height, width = mask.shape
    centre_x, centre_y = box.centre
    # Sized to the box, which already spans forehead to chin — the eyes sit
    # around 40% down it, not at its top edge. An earlier version assumed the
    # box ran brow to chin and extended 1.05 box-heights above centre to
    # "recover the forehead"; on a 640 px frame that put the ellipse top off
    # the image and pulled the whole hair mass into the mask.
    #
    # Slightly taller above than below, because hair is rejected downstream by
    # colour and texture whereas neck skin is not rejected by anything.
    radius_x = 0.58 * box.width
    radius_up = 0.60 * box.height
    radius_down = 0.52 * box.height
    rows = torch.arange(height, dtype=torch.float32)[:, None].expand(height, width)
    columns = torch.arange(width, dtype=torch.float32)[None, :].expand(height, width)
    vertical = rows - centre_y
    radius_y = torch.where(
        vertical < 0, torch.full_like(vertical, radius_up), torch.full_like(vertical, radius_down)
    )
    ellipse = (vertical / radius_y) ** 2 + ((columns - centre_x) / radius_x) ** 2 <= 1.0

    if box.right_mouth is not None and box.left_mouth is not None:
        # Cut below the chin. The facial grading schemes this reports against
        # — IGA and GAGS — score the forehead, cheeks, nose and chin. The
        # submental neck is not a facial site, and including it was costing
        # accuracy rather than adding coverage: below the jaw of a bearded
        # patient is shaving stubble, too sparse to register as a hairy region
        # but dark enough hair by hair to read as blackheads, which produced a
        # dense arc of false comedones tracing the jawline.
        #
        # Placed from the mouth rather than the box, because the box's lower
        # edge follows the detector's framing rather than the chin.
        mouth_y = 0.5 * (box.right_mouth[1] + box.left_mouth[1])
        chin_limit = mouth_y + 0.85 * box.interocular_distance
        ellipse &= rows <= chin_limit

    restricted = mask & ellipse
    return restricted if bool(restricted.any()) else mask


def _apply_face_prior(mask: Tensor) -> Tensor:
    """Restrict the skin region to a centred elliptical face envelope.

    Colour alone cannot separate a face from a wall of the same colour, and on
    clinic captures the background is frequently warm paint, wood, or fabric
    that satisfies every chrominance skin test. This applies the one strong
    prior such captures do obey: the subject's face is near the middle of the
    frame. The ellipse centre is the skin centroid pulled toward the image
    centre, so a moderately off-centre face still survives.

    This is an explicit geometric assumption, not a face detector. A face in a
    corner of the frame, or two faces in one photograph, will be clipped. A
    proper face-landmark model should replace this once one can be admitted
    through the source registry.
    """

    if not bool(mask.any()):
        return mask
    height, width = mask.shape
    rows = torch.arange(height, dtype=torch.float32)[:, None].expand(height, width)
    columns = torch.arange(width, dtype=torch.float32)[None, :].expand(height, width)
    centre_y = 0.5 * float(rows[mask].mean()) + 0.5 * (height / 2.0)
    centre_x = 0.5 * float(columns[mask].mean()) + 0.5 * (width / 2.0)
    radius_y, radius_x = 0.46 * height, 0.40 * width
    ellipse = ((rows - centre_y) / radius_y) ** 2 + ((columns - centre_x) / radius_x) ** 2 <= 1.0
    restricted = mask & ellipse
    return restricted if bool(restricted.any()) else mask


def _keep_component_overlapping(mask: Tensor, seed: Tensor) -> Tensor:
    """Keep only the region of ``mask`` that contains the seed region."""

    if not bool(mask.any()) or not bool(seed.any()):
        return mask
    labels, _values, _ = _components(mask)
    seed_labels = torch.unique(labels[seed & mask])
    seed_labels = seed_labels[seed_labels >= 0]
    if seed_labels.numel() == 0:
        return mask
    keep = torch.zeros_like(mask)
    for label in seed_labels.tolist():
        keep |= labels == label
    return mask & keep


def _select_face_component(mask: Tensor) -> Tensor:
    """Choose the skin region that is the face, not the chest or an arm.

    Largest-area alone is wrong: in a portrait the chest is often a bigger,
    smoother skin region than the face. Faces sit high and near the horizontal
    centre, so score each region by area weighted toward the upper-centre of
    the frame.
    """

    if not bool(mask.any()):
        return mask
    labels, values, counts = _components(mask)
    if values.numel() == 0:
        return mask
    height, width = mask.shape
    rows = torch.arange(height, dtype=torch.float32)[:, None].expand(height, width)
    columns = torch.arange(width, dtype=torch.float32)[None, :].expand(height, width)

    best_score = -1.0
    best_label = float(values[int(counts.argmax())])
    for index in range(values.numel()):
        label = float(values[index])
        area = float(counts[index])
        if area < 0.01 * height * width:
            continue
        region = labels == label
        centre_y = float(rows[region].mean()) / height
        centre_x = float(columns[region].mean()) / width
        # Prefer high (small centre_y) and horizontally centred regions.
        height_weight = math.exp(-3.0 * centre_y)
        centre_weight = math.exp(-4.0 * (centre_x - 0.5) ** 2)
        score = area * height_weight * centre_weight
        if score > best_score:
            best_score, best_label = score, label
    return mask & (labels == best_label)


def _cut_below_neck(mask: Tensor) -> Tensor:
    """Drop neck and chest when they are contiguous with the face.

    The face is the wide region at the top; below it the silhouette narrows at
    the neck and then widens again into the chest. Cutting at that narrowest
    row keeps the face and discards everything below it.
    """

    if not bool(mask.any()):
        return mask
    widths = mask.sum(dim=1).to(dtype=torch.float32)
    occupied = torch.nonzero(widths > 0, as_tuple=False).flatten()
    if occupied.numel() < 16:
        return mask
    top, bottom = int(occupied[0]), int(occupied[-1])
    span = bottom - top
    if span < 32:
        return mask
    # Widest row within the upper part of the region is the cheek line.
    upper_limit = top + max(1, int(0.55 * span))
    face_row = top + int(widths[top:upper_limit].argmax())
    search_end = bottom + 1
    if search_end - face_row < 12:
        return mask
    below = widths[face_row:search_end]
    neck_offset = int(below.argmin())
    neck_row = face_row + neck_offset
    # Only cut if the narrowing is real; otherwise the frame is face-only.
    if float(below[neck_offset]) > 0.72 * float(widths[face_row]):
        return mask
    cut = torch.zeros_like(mask)
    cut[: neck_row + 1] = True
    return mask & cut


def _remove_saturated_lip_and_eye_regions(rgb: NDArray[np.uint8], mask: Tensor) -> Tensor:
    """Drop the lips, which are red and broad, while keeping red lesions.

    Three conditions must hold together, because any one alone also describes
    inflamed acne: strongly red, broad enough to survive an opening at lesion
    scale, and sitting in the lower-central face where a mouth is. An earlier
    version tested only redness and breadth with an asymmetric opening, and
    erased the entire chin and perioral region — precisely where inflammatory
    acne concentrates.
    """

    _, a_star, _ = to_lab(rgb)
    redness = torch.from_numpy(a_star)
    inside = redness[mask]
    if inside.numel() < 32:
        return mask
    median = inside.median()
    deviation = (inside - median).abs().median().clamp_min(0.5)

    rows = torch.nonzero(mask.any(dim=1), as_tuple=False).flatten()
    columns = torch.nonzero(mask.any(dim=0), as_tuple=False).flatten()
    if rows.numel() < 8 or columns.numel() < 8:
        return mask
    top, bottom = int(rows[0]), int(rows[-1])
    left, right = int(columns[0]), int(columns[-1])
    face_height, face_width = bottom - top, right - left
    radius = max(3, round(0.035 * face_width))

    height, width = mask.shape
    row_index = torch.arange(height, dtype=torch.float32)[:, None].expand(height, width)
    column_index = torch.arange(width, dtype=torch.float32)[None, :].expand(height, width)
    # Mouth band: lower-middle of the face box, horizontally central.
    in_mouth_zone = (
        (row_index > top + 0.55 * face_height)
        & (row_index < top + 0.92 * face_height)
        & (column_index > left + 0.22 * face_width)
        & (column_index < left + 0.78 * face_width)
    )

    very_red = (redness > median + 5.0 * deviation) & mask & in_mouth_zone
    broad = _binary_dilate(_binary_erode(very_red, radius), radius)
    return mask & ~broad


# -------------------------------------------------------------- detection ---


def _robust_z(plane: Tensor, mask: Tensor) -> Tensor:
    values = plane[mask]
    if values.numel() < 32:
        return torch.zeros_like(plane)
    median = values.median()
    deviation = (values - median).abs().median().clamp_min(1e-3)
    return (plane - median) / (1.4826 * deviation)


def detect_lesions(
    rgb: NDArray[np.uint8],
    *,
    sensitivity: float = 1.0,
) -> DetectionResult:
    """Find lesion-like blobs on facial skin.

    ``sensitivity`` scales the detection threshold; 1.0 is the default
    operating point. Higher values surface fainter lesions at the cost of
    more false positives.
    """

    working, scale = _to_working_resolution(rgb)
    # Segmentation and detection want different resolutions. Finding the face
    # outline needs no fine detail, but its iterative flood-fill and
    # connected-component passes are O(image diameter) rounds over the whole
    # frame, so running them at detection resolution cost minutes per image.
    # Segment small, then upsample the mask; detect at full working resolution
    # where a 1 mm comedone actually spans several pixels.
    coarse, _ = _to_working_resolution(working, long_edge=SEGMENTATION_LONG_EDGE_PX)
    # Located on the same reduced image the mask is built on, so the box needs
    # no rescaling. Returns None when no detector is configured or no face is
    # found, and segmentation then falls back to its geometric prior.
    box = detect_face(coarse)
    coarse_mask = segment_skin(coarse, box)
    if not bool(coarse_mask.any()):
        return DetectionResult((), coarse_mask.numpy(), working, scale)
    mask = (
        F.interpolate(
            coarse_mask[None, None].to(dtype=torch.float32),
            size=working.shape[:2],
            mode="nearest",
        )[0, 0]
        > 0.5
    )
    if not bool(mask.any()):
        return DetectionResult((), mask.numpy(), working, scale)

    lightness, a_star, b_star = to_lab(working)
    redness = torch.from_numpy(a_star)
    luminance = torch.from_numpy(lightness)
    yellowness = torch.from_numpy(b_star)

    # Lesion scale is set by face size, not image size, so a close-up and a
    # full-frame portrait behave the same.
    face_pixels = float(mask.sum())
    face_width = math.sqrt(face_pixels)
    background_sigma = max(6.0, face_width / 12.0)

    redness_excess = redness - _masked_blur_large(redness, mask, background_sigma)
    darkness_excess = _masked_blur_large(luminance, mask, background_sigma) - luminance
    yellow_excess = yellowness - _masked_blur_large(yellowness, mask, background_sigma)

    redness_z = _robust_z(redness_excess, mask)
    darkness_z = _robust_z(darkness_excess, mask)
    yellow_z = _robust_z(yellow_excess, mask)

    # Multi-scale blob response. Sigmas span a 2 mm comedone to a 6 mm nodule
    # on a face of this pixel width.
    scales = [face_width / 260.0, face_width / 150.0, face_width / 85.0]
    scales = [max(1.0, s) for s in scales]

    inflammatory = torch.zeros_like(redness_z)
    pigmented = torch.zeros_like(redness_z)
    radius_map = torch.zeros_like(redness_z)
    for sigma in scales:
        smooth_red = _masked_blur(redness_z, mask, sigma)
        smooth_dark = _masked_blur(darkness_z, mask, sigma)
        stronger_red = smooth_red > inflammatory
        inflammatory = torch.where(stronger_red, smooth_red, inflammatory)
        radius_map = torch.where(stronger_red, torch.full_like(radius_map, sigma * 1.8), radius_map)
        pigmented = torch.maximum(pigmented, smooth_dark)

    # Peaks are only accepted well inside the skin region. At a mask boundary
    # — hairline, eye socket, lip edge — the local background estimate is
    # computed from a truncated neighbourhood and manufactures contrast, which
    # produced a dense ring of false detections around every edge.
    interior_radius = max(3, round(0.025 * face_width))
    interior = _binary_erode(mask, interior_radius)

    inflammatory = torch.where(interior, inflammatory, torch.full_like(inflammatory, -10.0))
    # Post-inflammatory macules are dark and brownish but NOT red; requiring
    # low redness is what separates them from active inflammatory lesions.
    pigmented = torch.where(
        interior & (redness_z < 0.8), pigmented, torch.full_like(pigmented, -10.0)
    )

    # Contrast floors, so a genuinely clear face returns nothing: a purely
    # relative z-score cannot do this, because on flat skin the deviation
    # collapses and ordinary texture becomes "significant".
    #
    # The floor adapts to the individual. Melanin compresses the a* range, so
    # a papule on Fitzpatrick VI skin shows perhaps half the absolute redness
    # excursion of the same lesion on Fitzpatrick II. A fixed floor therefore
    # under-detects darker skin — the precise bias this project exists to
    # avoid — so the floor is a fraction of the person's own skin variation,
    # bounded below so it can never vanish entirely.
    red_spread = float(redness_excess[mask].abs().median())
    dark_spread = float(darkness_excess[mask].abs().median())
    has_red_contrast = redness_excess >= max(0.9, 2.2 * red_spread)
    has_dark_contrast = darkness_excess >= max(1.4, 2.2 * dark_spread)

    # Elevation hint. A raised lesion under diffuse room light carries a small
    # luminance gradient across itself — brighter on the lit side, shadowed on
    # the other — whereas a flat macule is uniformly coloured. This does not
    # recover true relief; it only separates "raised" from "flat" well enough
    # to tell a papule from a post-inflammatory macule.
    fine_sigma = max(1.0, face_width / 220.0)
    smoothed = _masked_blur(luminance, mask, fine_sigma)
    gradient_y = torch.gradient(smoothed, dim=0)[0]
    gradient_x = torch.gradient(smoothed, dim=1)[0]
    relief = torch.sqrt(gradient_x**2 + gradient_y**2)
    elevation = _robust_z(_masked_blur(relief, mask, fine_sigma * 2.0), mask) - 0.5

    millimetres_per_px = millimetres_per_pixel(face_width)

    lesions: list[Lesion] = []
    lesions.extend(
        _peaks_to_lesions(
            torch.where(has_red_contrast, inflammatory, torch.full_like(inflammatory, -10.0)),
            radius_map=radius_map,
            threshold=3.1 / max(sensitivity, 1e-3),
            redness_z=redness_z,
            darkness_z=darkness_z,
            luminance=luminance,
            mask=mask,
            yellow_z=yellow_z,
            elevation=elevation,
            millimetres_per_px=millimetres_per_px,
        )
    )
    lesions.extend(
        _peaks_to_lesions(
            torch.where(has_dark_contrast, pigmented, torch.full_like(pigmented, -10.0)),
            radius_map=radius_map,
            threshold=3.4 / max(sensitivity, 1e-3),
            redness_z=redness_z,
            darkness_z=darkness_z,
            luminance=luminance,
            mask=mask,
            yellow_z=yellow_z,
            elevation=elevation,
            millimetres_per_px=millimetres_per_px,
        )
    )
    lesions = _suppress_overlaps(lesions)
    skin_luma = luminance[mask]
    # Laplacian variance over skin only, matching the metric the cohort
    # inventory uses so thresholds transfer between the two.
    laplacian = (
        luminance[:-2, 1:-1]
        + luminance[2:, 1:-1]
        + luminance[1:-1, :-2]
        + luminance[1:-1, 2:]
        - 4.0 * luminance[1:-1, 1:-1]
    )
    interior_focus = laplacian[mask[1:-1, 1:-1]]
    return DetectionResult(
        tuple(lesions),
        mask.numpy(),
        working,
        scale,
        mean_luma=float(skin_luma.mean() * 2.55) if skin_luma.numel() else 0.0,
        face_width_px=face_width,
        focus_laplacian_variance=(float(interior_focus.var()) if interior_focus.numel() else 0.0),
        regions=measure_regions(
            mask.numpy(),
            redness_z,
            [(item.x, item.y, item.radius) for item in lesions],
        ),
    )


def _peaks_to_lesions(
    response: Tensor,
    *,
    radius_map: Tensor,
    threshold: float,
    redness_z: Tensor,
    darkness_z: Tensor,
    luminance: Tensor,
    mask: Tensor,
    yellow_z: Tensor,
    elevation: Tensor,
    millimetres_per_px: float,
) -> list[Lesion]:
    """Extract per-lesion morphology features at each response peak.

    Each peak yields the measurements the clinical rules in
    :mod:`morphology` reason over: how red, how dark, how yellow, whether the
    core is brighter (purulence) or darker (an oxidised comedonal plug) than
    its own rim, an elevation hint, and an estimated physical diameter.
    """

    pooled = F.max_pool2d(response[None, None], 7, stride=1, padding=3)[0, 0]
    peaks = (response >= threshold) & (response >= pooled - 1e-6)
    coordinates = torch.nonzero(peaks, as_tuple=False)
    output: list[Lesion] = []
    for point in coordinates.tolist():
        row, column = int(point[0]), int(point[1])
        radius = float(radius_map[row, column].clamp_min(1.5))
        core_radius = max(1, round(radius * 0.4))
        rim = _ring_median(luminance, row, column, int(radius) + 2)
        core_patch = luminance[
            max(0, row - core_radius) : row + core_radius + 1,
            max(0, column - core_radius) : column + core_radius + 1,
        ]
        if core_patch.numel() == 0:
            continue
        features = LesionFeatures(
            redness_z=float(redness_z[row, column]),
            darkness_z=float(darkness_z[row, column]),
            yellowness_z=float(yellow_z[row, column]),
            # Purulent centre: core brighter than the surrounding rim.
            core_brightness_delta=float(core_patch.max() - rim),
            # Oxidised plug: core darker than the surrounding rim.
            core_darkness_delta=float(rim - core_patch.min()),
            diameter_mm=2.0 * radius * millimetres_per_px,
            elevation_hint=float(elevation[row, column]),
        )
        output.append(
            Lesion(
                x=float(column),
                y=float(row),
                radius=radius,
                lesion_class=classify_lesion(features),
                score=float(response[row, column]),
                diameter_mm=features.diameter_mm,
                size_band=size_band(features.diameter_mm),
                redness_z=features.redness_z,
                darkness_z=features.darkness_z,
            )
        )
    return output


def _ring_median(plane: Tensor, row: int, column: int, radius: int) -> Tensor:
    top = max(0, row - radius)
    bottom = min(plane.shape[0], row + radius + 1)
    left = max(0, column - radius)
    right = min(plane.shape[1], column + radius + 1)
    patch = plane[top:bottom, left:right]
    return patch.median() if patch.numel() else plane.median()


def _suppress_overlaps(lesions: list[Lesion]) -> list[Lesion]:
    """Greedy non-maximum suppression by centre distance."""

    ordered = sorted(lesions, key=lambda item: -item.score)
    kept: list[Lesion] = []
    for lesion in ordered:
        if any(
            (lesion.x - other.x) ** 2 + (lesion.y - other.y) ** 2
            < (0.9 * max(lesion.radius, other.radius)) ** 2
            for other in kept
        ):
            continue
        kept.append(lesion)
    return kept


def _to_working_resolution(
    rgb: NDArray[np.uint8],
    *,
    long_edge: int = WORKING_LONG_EDGE_PX,
) -> tuple[NDArray[np.uint8], float]:
    height, width = rgb.shape[:2]
    longest = max(height, width)
    if longest <= long_edge:
        return rgb, 1.0
    scale = long_edge / longest
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(dtype=torch.float32)
    resized = F.interpolate(
        tensor,
        size=(max(1, round(height * scale)), max(1, round(width * scale))),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    array = resized[0].permute(1, 2, 0).clamp(0, 255).to(dtype=torch.uint8).numpy()
    return array, scale
