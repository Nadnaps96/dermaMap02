"""Lesion morphology classification and count-based acne grading.

The dermatological rules encoded here are the standard visual definitions a
clinician reads off a photograph. Each is expressed against the patient's own
skin, never against an absolute colour, so the same rule holds across the
Fitzpatrick range.

    Open comedone (blackhead)   Dark oxidised keratin plug, 1-2 mm, no erythema.
                                Darker than surrounding skin, and NOT red.
    Closed comedone (whitehead) Skin-coloured or paler papule, 1-2 mm, minimal
                                erythema, slightly raised.
    Papule                      Erythematous, < 5 mm, raised, no purulent centre.
    Pustule                     Erythematous base with a visible white or yellow
                                purulent centre.
    Nodule                      > 5 mm, deep-seated, erythematous, diffuse border.
    PIH                         Flat brown macule, no erythema. Follows
                                inflammation; common and persistent on Indian skin.
    PIE                         Flat pink/red macule without elevation — the
                                erythematous counterpart of PIH.

SIZE
----
Physical size is estimated by assuming an adult bizygomatic (cheekbone) width
of ~140 mm and scaling from the measured face width in pixels. That is an
assumption, not a measurement: a child, an unusual capture distance, or strong
perspective will shift it. It is good enough to separate a 1 mm comedone from a
6 mm nodule, which is the distinction that changes management, and it is
reported as an estimate everywhere it surfaces.

SCARS
-----
Atrophic scar subtypes — icepick, boxcar, rolling — are defined by depth and
edge profile. A single uncalibrated photograph under uncontrolled lighting
cannot recover depth, so this module detects *textural irregularity consistent
with atrophic scarring* and deliberately does not name a subtype. Claiming
icepick versus boxcar from this input would be invention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

ASSUMED_FACE_WIDTH_MM: Final = 140.0

LesionClass = Literal[
    "open_comedone",
    "closed_comedone",
    "papule",
    "pustule",
    "nodule",
    "post_inflammatory_hyperpigmentation",
    "post_inflammatory_erythema",
    "scar_candidate",
]

SIZE_BANDS: Final = (
    ("small", 0.0, 2.0),
    ("medium", 2.0, 5.0),
    ("large", 5.0, math.inf),
)

INFLAMMATORY_CLASSES: Final = frozenset({"papule", "pustule", "nodule"})
COMEDONAL_CLASSES: Final = frozenset({"open_comedone", "closed_comedone"})
SEQUELAE_CLASSES: Final = frozenset(
    {
        "post_inflammatory_hyperpigmentation",
        "post_inflammatory_erythema",
        "scar_candidate",
    }
)

DISPLAY_NAMES: Final = {
    "open_comedone": "Open comedones (blackheads)",
    "closed_comedone": "Closed comedones (whiteheads)",
    "papule": "Papules",
    "pustule": "Pustules",
    "nodule": "Nodules / cysts",
    "post_inflammatory_hyperpigmentation": "Post-inflammatory hyperpigmentation",
    "post_inflammatory_erythema": "Post-inflammatory erythema",
    "scar_candidate": "Textural irregularity (possible scarring)",
}


def millimetres_per_pixel(face_width_px: float) -> float:
    """Estimate image scale from an assumed adult facial width."""

    if face_width_px <= 0:
        return 0.0
    return ASSUMED_FACE_WIDTH_MM / face_width_px


def size_band(diameter_mm: float) -> str:
    for name, low, high in SIZE_BANDS:
        if low <= diameter_mm < high:
            return name
    return "large"


@dataclass(frozen=True, slots=True)
class LesionFeatures:
    """Per-lesion measurements the classifier reasons over.

    All z-scores are relative to the patient's own surrounding skin.
    """

    redness_z: float
    darkness_z: float
    yellowness_z: float
    core_brightness_delta: float
    core_darkness_delta: float
    diameter_mm: float
    elevation_hint: float


def classify_lesion(features: LesionFeatures) -> LesionClass:
    """Apply the visual definitions above, most specific rule first.

    Order matters. A pustule is also erythematous, and a nodule is also a
    papule by colour; testing the discriminating feature first (purulent core,
    then size) prevents the broader class from absorbing the specific one.
    """

    inflamed = features.redness_z >= 1.4

    # Purulent centre: a bright, yellow core sitting inside a red lesion.
    if inflamed and features.core_brightness_delta >= 5.0 and features.yellowness_z >= 0.3:
        return "pustule"

    # Size separates a nodule from a papule; both are inflamed.
    if inflamed and features.diameter_mm >= 5.0:
        return "nodule"
    if inflamed and features.elevation_hint > 0.0:
        return "papule"

    # Comedones are small, not inflamed, and split by whether the plug is
    # oxidised (dark) or enclosed (pale).
    if not inflamed and features.diameter_mm < 2.5:
        if features.core_darkness_delta >= 4.0 and features.darkness_z >= 1.2:
            return "open_comedone"
        if features.core_brightness_delta >= 2.5 or features.elevation_hint > 0.0:
            return "closed_comedone"

    # Flat sequelae. Redness without elevation is erythema, not an active
    # papule; brown without redness is hyperpigmentation.
    if features.redness_z >= 1.0 and features.elevation_hint <= 0.0:
        return "post_inflammatory_erythema"
    if features.darkness_z >= 1.2:
        return "post_inflammatory_hyperpigmentation"
    if inflamed:
        return "papule"
    return "closed_comedone"


# --------------------------------------------------------------- grading ---

GAGS_REGION_FACTOR: Final = {
    "forehead": 2,
    "left_cheek": 2,
    "right_cheek": 2,
    "nose": 1,
    "nose_perioral": 1,
    "chin": 1,
}
# GAGS lesion grade: the most severe lesion type present in a region.
GAGS_LESION_GRADE: Final = {
    "open_comedone": 1,
    "closed_comedone": 1,
    "papule": 2,
    "pustule": 3,
    "nodule": 4,
}


@dataclass(frozen=True, slots=True)
class GradingResult:
    gags_score: int
    gags_band: str
    iga_grade: int
    iga_label: str
    rationale: str
    inflammatory_count: int
    comedonal_count: int
    nodule_count: int


def gags_band(score: int) -> str:
    """Published GAGS severity bands."""

    if score <= 0:
        return "none"
    if score <= 18:
        return "mild"
    if score <= 30:
        return "moderate"
    if score <= 38:
        return "severe"
    return "very_severe"


def grade_case(
    counts_by_class: dict[str, int],
    counts_by_region_class: dict[str, dict[str, int]],
) -> GradingResult:
    """Derive GAGS and an IGA 0-4 grade from lesion counts.

    This is a transparent rule, not a learned model. Every input is a count the
    detector produced and every threshold is written down, so a clinician can
    see exactly why a grade came out and disagree with a specific rule rather
    than with an opaque score.

    IGA anchors follow the standard scale:
      0  clear
      1  almost clear — rare comedones, at most one small inflammatory lesion
      2  mild — some comedones, few papules/pustules, no nodules
      3  moderate — many comedones, many papules/pustules, at most one nodule
      4  severe — extensive inflammatory lesions, nodules present
    """

    comedonal = sum(counts_by_class.get(name, 0) for name in COMEDONAL_CLASSES)
    inflammatory = sum(counts_by_class.get(name, 0) for name in INFLAMMATORY_CLASSES)
    nodules = counts_by_class.get("nodule", 0)

    gags = 0
    for region, class_counts in counts_by_region_class.items():
        factor = GAGS_REGION_FACTOR.get(region)
        if factor is None:
            continue
        present = [
            GAGS_LESION_GRADE[name]
            for name, count in class_counts.items()
            if count > 0 and name in GAGS_LESION_GRADE
        ]
        if present:
            gags += factor * max(present)

    if nodules >= 2 or inflammatory >= 40:
        iga, label = 4, "severe"
        reason = (
            f"{inflammatory} inflammatory lesions with {nodules} nodular"
            if nodules >= 2
            else f"extensive inflammatory involvement ({inflammatory} lesions)"
        )
    elif inflammatory >= 15 or nodules == 1 or comedonal >= 30:
        iga, label = 3, "moderate"
        reason = f"{inflammatory} inflammatory and {comedonal} comedonal lesions"
    elif inflammatory >= 4 or comedonal >= 10:
        iga, label = 2, "mild"
        reason = f"{inflammatory} inflammatory and {comedonal} comedonal lesions"
    elif inflammatory >= 1 or comedonal >= 1:
        iga, label = 1, "almost_clear"
        reason = f"{comedonal} comedonal and {inflammatory} inflammatory lesions"
    else:
        iga, label = 0, "clear"
        sequelae = sum(counts_by_class.get(name, 0) for name in SEQUELAE_CLASSES)
        # IGA grades active acne only, so a face can be "clear" while carrying
        # substantial sequelae. Saying "no lesions" there would read as a
        # detector failure; naming the sequelae shows it looked and found them.
        reason = (
            f"no active lesions; {sequelae} post-inflammatory or textural findings"
            if sequelae
            else "no lesions detected"
        )

    return GradingResult(
        gags_score=gags,
        gags_band=gags_band(gags),
        iga_grade=iga,
        iga_label=label,
        rationale=reason,
        inflammatory_count=inflammatory,
        comedonal_count=comedonal,
        nodule_count=nodules,
    )
