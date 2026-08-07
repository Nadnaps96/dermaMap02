"""Detector behaviour on synthetic faces with known ground truth.

The clinic archive cannot be used for this: it holds identifiable patients, it
must not enter the repository, and no clinician has marked it, so there is no
ground truth to assert against. Synthetic faces give exact lesion positions and
let the properties that actually matter be stated as tests — that planted
lesions are found, that skin-coloured background is not reported as disease,
and that the same lesions are found on dark skin as on light.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from dermamap_acnefusion.analysis.face_detection import FaceBox
from dermamap_acnefusion.analysis.lesion_detector import (
    SEGMENTATION_LONG_EDGE_PX,
    _to_working_resolution,
    detect_lesions,
    segment_skin,
)

# Passes the chrominance skin gate and sits at a skin-like CIELAB hue.
LIGHT_SKIN = (222, 170, 140)
DARK_SKIN = (110, 76, 58)
# Passes the same chrominance gate but is magenta rather than skin-hued: this
# is the painted wall that put eighty false comedones on a clinic capture.
PINK_WALL = (235, 150, 165)
BACKDROP = (70, 80, 95)
# The face ellipse reaches 0.71 of the frame width; the wall starts beyond it.
WALL_STARTS_AT = 0.78


def _disc(
    canvas: NDArray[np.uint8],
    centre: tuple[int, int],
    radius: float,
    colour: tuple[int, int, int],
) -> None:
    height, width = canvas.shape[:2]
    ys = np.arange(height)[:, None]
    xs = np.arange(width)[None, :]
    inside = (ys - centre[1]) ** 2 + (xs - centre[0]) ** 2 <= radius**2
    canvas[inside] = colour


def _ellipse(
    canvas: NDArray[np.uint8],
    centre: tuple[int, int],
    radii: tuple[float, float],
    colour: tuple[int, int, int],
) -> None:
    height, width = canvas.shape[:2]
    ys = np.arange(height)[:, None]
    xs = np.arange(width)[None, :]
    inside = ((ys - centre[1]) / radii[1]) ** 2 + ((xs - centre[0]) / radii[0]) ** 2 <= 1.0
    canvas[inside] = colour


def synthetic_face(
    *,
    skin: tuple[int, int, int] = LIGHT_SKIN,
    lesions: tuple[tuple[int, int], ...] = (),
    lesion_radius: float = 9.0,
    wall: bool = False,
    size: tuple[int, int] = (900, 700),
) -> tuple[NDArray[np.uint8], tuple[tuple[int, int], ...]]:
    """A face-shaped skin region with optional planted lesions and a wall."""

    height, width = size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = BACKDROP
    if wall:
        # Starts clear of the face ellipse (which reaches 0.71 of the width) so
        # "findings on the wall" cannot be confused with findings on the cheek.
        canvas[:, int(WALL_STARTS_AT * width) :] = PINK_WALL

    centre = (width // 2, height // 2)
    _ellipse(canvas, centre, (0.21 * width, 0.30 * height), skin)
    # Mild vertical shading, so the face is not a flat colour patch.
    gradient = np.linspace(0.93, 1.07, height, dtype=np.float32)[:, None, None]
    canvas = np.clip(canvas.astype(np.float32) * gradient, 0, 255).astype(np.uint8)

    # Eyes and mouth: dark structures that segmentation is expected to remove.
    for dx in (-60, 60):
        _ellipse(canvas, (centre[0] + dx, centre[1] - 70), (26, 13), (48, 40, 38))
    _ellipse(canvas, (centre[0], centre[1] + 150), (52, 18), (150, 70, 70))

    # A luminance-preserving red shift: haemoglobin, not shadow. The green
    # channel absorbs exactly the luma the red channel adds, so the planted
    # lesion differs from its surroundings in a* alone.
    #
    # Colouring it darker instead made the fixture wrong in a way that mattered.
    # Segmentation's dark-structure removal dilates by eight pixels, so a
    # handful of grain-noise pixels dipping below its threshold inside a lesion
    # erased the entire lesion before detection ever ran, and the test measured
    # that artefact rather than the detector.
    boost = 0.11 * skin[0]
    lesion_colour = (
        min(255, round(skin[0] + boost)),
        max(0, round(skin[1] - boost * 0.299 / 0.587)),
        skin[2],
    )
    for x, y in lesions:
        _disc(canvas, (x, y), lesion_radius, lesion_colour)

    # Fine grain over the whole frame. Real skin is never a flat colour patch,
    # and without texture the robust spread of this face collapses toward zero,
    # at which point the segmentation's own dark-structure removal reads every
    # planted lesion as an eyebrow and deletes it. Seeded, so the fixture stays
    # deterministic.
    generator = np.random.default_rng(20260803)
    grain = generator.normal(0.0, 3.5, size=canvas.shape)
    canvas = np.clip(canvas.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    return canvas, lesions


def _cheek_positions(size: tuple[int, int] = (900, 700)) -> tuple[tuple[int, int], ...]:
    height, width = size
    cx, cy = width // 2, height // 2
    return (
        (cx - 105, cy + 20),
        (cx - 70, cy + 90),
        (cx + 85, cy + 30),
        (cx + 110, cy + 100),
        (cx - 20, cy - 150),
        (cx + 40, cy - 165),
    )


def _found_near(result, x: int, y: int, tolerance: float) -> bool:
    return any(
        (lesion.x - x) ** 2 + (lesion.y - y) ** 2 <= tolerance**2 for lesion in result.lesions
    )


def test_segmentation_keeps_the_face_and_drops_the_backdrop() -> None:
    rgb, _ = synthetic_face()
    mask = segment_skin(rgb).numpy()
    height, width = mask.shape
    assert mask[height // 2, width // 2 - 120], "cheek should be inside the skin mask"
    assert not mask[20, 20], "backdrop must not be inside the skin mask"


def test_planted_lesions_are_found() -> None:
    positions = _cheek_positions()
    rgb, planted = synthetic_face(lesions=positions)
    result = detect_lesions(rgb)
    hits = sum(1 for x, y in planted if _found_near(result, x, y, 45.0))
    assert hits >= 4, f"expected most planted lesions, found {hits} of {len(planted)}"


def test_clear_face_reports_few_findings() -> None:
    """A face with nothing on it must not manufacture disease."""

    rgb, _ = synthetic_face()
    result = detect_lesions(rgb)
    assert len(result.lesions) <= 3


def _centre_face_box(rgb: NDArray[np.uint8]) -> FaceBox:
    """The box a face detector would return for ``synthetic_face``.

    Constructed rather than detected so this runs in CI, where the detector
    weights are deliberately absent.
    """

    height, width = rgb.shape[:2]
    return FaceBox(
        x=0.5 * width - 0.16 * width,
        y=0.5 * height - 0.19 * height,
        width=0.32 * width,
        height=0.38 * height,
        score=0.99,
    )


def test_skin_coloured_wall_is_excluded_from_the_skin_mask() -> None:
    """The regression this detector was rebuilt for.

    A magenta wall passes every chrominance skin test and touches the face, so
    it used to enter the mask and contribute dozens of "comedones" along its
    mortar lines. With the face located, none of it may survive segmentation.
    """

    rgb, _ = synthetic_face(lesions=_cheek_positions(), wall=True)
    coarse, _ = _to_working_resolution(rgb, long_edge=SEGMENTATION_LONG_EDGE_PX)
    mask = segment_skin(coarse, _centre_face_box(coarse)).numpy()
    wall_starts = int(WALL_STARTS_AT * mask.shape[1]) + 4
    on_wall = mask[:, wall_starts:].mean()
    assert on_wall < 0.01, f"{on_wall:.3f} of the wall region survived segmentation"


def test_wall_rejection_does_not_reject_the_face() -> None:
    """Rejecting the wall must not also reject the patient."""

    rgb, _ = synthetic_face(lesions=_cheek_positions(), wall=True)
    coarse, _ = _to_working_resolution(rgb, long_edge=SEGMENTATION_LONG_EDGE_PX)
    box = _centre_face_box(coarse)
    mask = segment_skin(coarse, box).numpy()
    covered = mask.sum() / (box.width * box.height)
    assert covered > 0.15, f"only {covered:.2f} of the face box survived segmentation"


def test_wall_does_not_destroy_recall_on_the_face() -> None:
    """Even on the fallback path, a wall must not cost the face its findings."""

    positions = _cheek_positions()
    without = detect_lesions(synthetic_face(lesions=positions)[0])
    with_wall = detect_lesions(synthetic_face(lesions=positions, wall=True)[0])
    face_side = [lesion for lesion in with_wall.lesions if lesion.x < WALL_STARTS_AT * 700]
    assert len(face_side) >= max(1, len(without.lesions) // 3)


@pytest.mark.parametrize("skin", [LIGHT_SKIN, DARK_SKIN], ids=["light", "dark"])
def test_detection_is_comparable_across_skin_tone(skin: tuple[int, int, int]) -> None:
    """Tone-relative thresholds are the project's central claim; hold them to it."""

    positions = _cheek_positions()
    rgb, planted = synthetic_face(skin=skin, lesions=positions)
    result = detect_lesions(rgb)
    hits = sum(1 for x, y in planted if _found_near(result, x, y, 45.0))
    assert hits >= 3, f"only {hits} of {len(planted)} planted lesions found on {skin} skin"


def test_regions_are_reported_for_an_analysed_face() -> None:
    rgb, _ = synthetic_face(lesions=_cheek_positions())
    result = detect_lesions(rgb)
    assert result.regions
    assert any(region.is_assessable for region in result.regions)


def _landmark_face_box(rgb: NDArray[np.uint8]) -> FaceBox:
    """A located face with the five landmarks a real detector returns."""

    height, width = rgb.shape[:2]
    cx, cy = 0.5 * width, 0.5 * height
    eye_dy = -0.078 * height
    return FaceBox(
        x=cx - 0.16 * width,
        y=cy - 0.19 * height,
        width=0.32 * width,
        height=0.38 * height,
        score=0.99,
        right_eye=(cx - 0.086 * width, cy + eye_dy),
        left_eye=(cx + 0.086 * width, cy + eye_dy),
        nose_tip=(cx, cy + 0.03 * height),
        right_mouth=(cx - 0.055 * width, cy + 0.167 * height),
        left_mouth=(cx + 0.055 * width, cy + 0.167 * height),
    )


def test_landmarks_exclude_the_eye_and_brow_region() -> None:
    """Brow hairs and an open comedone are the same blob; only position separates them."""

    rgb, _ = synthetic_face()
    coarse, _ = _to_working_resolution(rgb, long_edge=SEGMENTATION_LONG_EDGE_PX)
    box = _landmark_face_box(coarse)
    mask = segment_skin(coarse, box).numpy()
    for eye in (box.right_eye, box.left_eye):
        assert not mask[int(eye[1]), int(eye[0])], "eye centre must be excluded"
        brow_y = int(eye[1] - 0.38 * box.interocular_distance)
        assert not mask[brow_y, int(eye[0])], "brow must be excluded"


def test_landmarks_exclude_the_lips_but_keep_the_chin() -> None:
    """Perioral and chin skin are genuine acne sites and must survive."""

    rgb, _ = synthetic_face()
    coarse, _ = _to_working_resolution(rgb, long_edge=SEGMENTATION_LONG_EDGE_PX)
    box = _landmark_face_box(coarse)
    mask = segment_skin(coarse, box).numpy()
    mouth_x = int(0.5 * (box.right_mouth[0] + box.left_mouth[0]))
    mouth_y = int(0.5 * (box.right_mouth[1] + box.left_mouth[1]))
    assert not mask[mouth_y, mouth_x], "lips must be excluded"
    cheek_y = int(mouth_y - 0.55 * box.interocular_distance)
    cheek_x = int(mouth_x + 0.75 * box.interocular_distance)
    assert mask[cheek_y, cheek_x], "cheek beside the mouth must be kept"


def test_landmarks_do_not_remove_cheek_lesions() -> None:
    """The exclusions must be positional, never broad enough to cost findings."""

    rgb, _ = synthetic_face(lesions=_cheek_positions())
    coarse, _ = _to_working_resolution(rgb, long_edge=SEGMENTATION_LONG_EDGE_PX)
    box = _landmark_face_box(coarse)
    without = segment_skin(coarse).numpy().sum()
    with_landmarks = segment_skin(coarse, box).numpy().sum()
    assert with_landmarks > 0.35 * without
