"""Versioned ontology for visible acne evidence in ordinary RGB photographs.

The ontology intentionally separates active acne, resolving lesions,
post-inflammatory change, scars, non-acne findings, and uncertainty.  It does
not encode a diagnosis, treatment recommendation, or a physical-depth claim.
Every annotation and model artifact must bind to :data:`ONTOLOGY_FINGERPRINT`.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final

ONTOLOGY_VERSION: Final = "dermamap-indian-acne-visible-evidence.1"


class FindingState(StrEnum):
    ACTIVE_ACNE = "active_acne"
    RESOLVING_LESION = "resolving_lesion"
    POST_INFLAMMATORY_CHANGE = "post_inflammatory_change"
    SCAR = "scar"
    MIMIC_OR_NONACNE = "mimic_or_nonacne"
    UNCERTAIN = "uncertain"


class ActiveLesionType(StrEnum):
    OPEN_COMEDONE = "open_comedone"
    CLOSED_COMEDONE = "closed_comedone"
    COMEDONE_UNSPECIFIED = "comedone_unspecified"
    PAPULE = "papule"
    PUSTULE = "pustule"
    DEEP_INFLAMMATORY_SUSPECT = "deep_inflammatory_suspect"
    CONFLUENT_DEEP_SUSPECT = "confluent_deep_suspect"


class PostInflammatoryType(StrEnum):
    HYPERPIGMENTED_MACULE = "hyperpigmented_macule"
    ERYTHEMATOUS_OR_VIOLACEOUS_MACULE = "erythematous_or_violaceous_macule"
    POST_INFLAMMATORY_UNSPECIFIED = "post_inflammatory_unspecified"


class ScarType(StrEnum):
    ICEPICK = "icepick"
    BOXCAR = "boxcar"
    ROLLING = "rolling"
    ATROPHIC_UNTYPED = "atrophic_untyped"
    HYPERTROPHIC = "hypertrophic"
    KELOID = "keloid"
    RAISED_UNTYPED = "raised_untyped"


class HardNegativeType(StrEnum):
    PORE_OR_FOLLICLE = "pore_or_follicle"
    BEARD_OR_HAIR = "beard_or_hair"
    FRECKLE_OR_NEVUS = "freckle_or_nevus"
    GLARE_OR_SHADOW = "glare_or_shadow"
    TEXT_OR_UI = "text_or_ui"
    JEWELLERY_OR_BINDI = "jewellery_or_bindi"
    NORMAL_STRUCTURE = "normal_structure"
    CRUST_OR_EXCORIATION = "crust_or_excoriation"
    POSSIBLE_MIMIC = "possible_mimic"


class SeverityGrade(StrEnum):
    """Investigator's Global Assessment for acne, 0-4, case level.

    The scale is ordinal: members are declared in clinical order and
    :func:`severity_grade_index` exposes the ordinal position for
    cumulative-link modelling and weighted-kappa evaluation.
    """

    IGA_0_CLEAR = "iga_0_clear"
    IGA_1_ALMOST_CLEAR = "iga_1_almost_clear"
    IGA_2_MILD = "iga_2_mild"
    IGA_3_MODERATE = "iga_3_moderate"
    IGA_4_SEVERE = "iga_4_severe"


class PIHBurden(StrEnum):
    """Case-level post-inflammatory hyperpigmentation burden, 0-3 ordinal."""

    NONE = "none"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


class PredominantMorphology(StrEnum):
    COMEDONAL = "comedonal"
    PAPULOPUSTULAR = "papulopustular"
    NODULOCYSTIC = "nodulocystic"
    MIXED = "mixed"


SEVERITY_GRADE_ORDER: Final = tuple(SeverityGrade)
PIH_BURDEN_ORDER: Final = tuple(PIHBurden)


def severity_grade_index(grade: SeverityGrade) -> int:
    """Return the 0-4 ordinal position of an IGA grade."""

    return SEVERITY_GRADE_ORDER.index(grade)


def pih_burden_index(burden: PIHBurden) -> int:
    """Return the 0-3 ordinal position of a PIH burden."""

    return PIH_BURDEN_ORDER.index(burden)


class ObservationState(StrEnum):
    PRESENT = "present"
    ABSENT = "absent"
    INDETERMINATE = "indeterminate"
    NOT_ASSESSABLE = "not_assessable"


class RelativeInflammation(StrEnum):
    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    INDETERMINATE = "indeterminate"
    NOT_ASSESSABLE = "not_assessable"


class RelativeColour(StrEnum):
    SKIN_COLOURED = "skin_coloured"
    ERYTHEMATOUS = "erythematous"
    VIOLACEOUS = "violaceous"
    HYPERPIGMENTED = "hyperpigmented"
    HYPOPIGMENTED = "hypopigmented"
    MIXED = "mixed"
    INDETERMINATE = "indeterminate"
    NOT_ASSESSABLE = "not_assessable"


class SurfaceElevation(StrEnum):
    FLAT = "flat"
    RAISED = "raised"
    DEPRESSED = "depressed"
    INDETERMINATE = "indeterminate"


class DeepLesionSuspicion(StrEnum):
    YES = "yes"
    NO = "no"
    UNCERTAIN = "uncertain"


class LesionExtent(StrEnum):
    DISCRETE = "discrete"
    CONFLUENT = "confluent"
    INDETERMINATE = "indeterminate"


class Visibility(StrEnum):
    CLEAR = "clear"
    PARTIAL = "partial"
    POOR = "poor"
    NOT_ASSESSABLE = "not_assessable"


class AnnotationConfidence(StrEnum):
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    VERY_LOW = "very_low"


class AnnotationUnit(StrEnum):
    INDIVIDUAL = "individual"
    CLUSTER = "cluster"


class AnnotationScope(StrEnum):
    EXHAUSTIVE = "exhaustive"
    PARTIAL = "partial"
    NOT_ASSESSABLE = "not_assessable"


class FacialRegion(StrEnum):
    FOREHEAD = "forehead"
    LEFT_TEMPLE = "left_temple"
    RIGHT_TEMPLE = "right_temple"
    LEFT_CHEEK = "left_cheek"
    RIGHT_CHEEK = "right_cheek"
    NOSE = "nose"
    PERIORAL = "perioral"
    CHIN = "chin"
    LEFT_JAW = "left_jaw"
    RIGHT_JAW = "right_jaw"
    OTHER = "other"


class IgnoreRegionType(StrEnum):
    EYE = "eye"
    LIP = "lip"
    NOSTRIL = "nostril"
    HAIR = "hair"
    DENSE_BEARD = "dense_beard"
    HAND_OR_FINGER = "hand_or_finger"
    JEWELLERY_OR_BINDI = "jewellery_or_bindi"
    TEXT_OR_UI = "text_or_ui"
    GLARE_OR_SHADOW = "glare_or_shadow"
    SEVERE_BLUR = "severe_blur"
    OTHER_NONASSESSABLE = "other_nonassessable"


class UncertaintyReason(StrEnum):
    INSUFFICIENT_RESOLUTION = "insufficient_resolution"
    OUT_OF_FOCUS = "out_of_focus"
    OCCLUDED = "occluded"
    GLARE_OR_SHADOW = "glare_or_shadow"
    COLOUR_UNRELIABLE = "colour_unreliable"
    AMBIGUOUS_MORPHOLOGY = "ambiguous_morphology"
    OVERLAPPING_FINDINGS = "overlapping_findings"
    POSSIBLE_MIMIC = "possible_mimic"
    PARTIAL_VIEW = "partial_view"
    OTHER = "other"


STATE_SUBTYPE_FIELD: Final = MappingProxyType(
    {
        FindingState.ACTIVE_ACNE: "active_type",
        FindingState.RESOLVING_LESION: None,
        FindingState.POST_INFLAMMATORY_CHANGE: "post_inflammatory_type",
        FindingState.SCAR: "scar_type",
        FindingState.MIMIC_OR_NONACNE: "hard_negative_type",
        FindingState.UNCERTAIN: None,
    }
)

_ONTOLOGY_ENUMS: Final = (
    ActiveLesionType,
    AnnotationConfidence,
    AnnotationScope,
    AnnotationUnit,
    DeepLesionSuspicion,
    FacialRegion,
    FindingState,
    HardNegativeType,
    IgnoreRegionType,
    LesionExtent,
    ObservationState,
    PIHBurden,
    PostInflammatoryType,
    PredominantMorphology,
    RelativeColour,
    RelativeInflammation,
    ScarType,
    SeverityGrade,
    SurfaceElevation,
    UncertaintyReason,
    Visibility,
)


def canonical_ontology_payload() -> dict[str, Any]:
    """Return the complete ontology as a deterministic JSON-ready object."""

    return {
        "enums": {
            enum_type.__name__: [item.value for item in enum_type]
            for enum_type in sorted(_ONTOLOGY_ENUMS, key=lambda item: item.__name__)
        },
        "state_subtype_field": {
            state.value: STATE_SUBTYPE_FIELD[state]
            for state in sorted(FindingState, key=lambda item: item.value)
        },
        "version": ONTOLOGY_VERSION,
    }


def canonical_ontology_json() -> str:
    return json.dumps(
        canonical_ontology_payload(),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def ontology_fingerprint() -> str:
    return hashlib.sha256(canonical_ontology_json().encode("utf-8")).hexdigest()


ONTOLOGY_FINGERPRINT: Final = ontology_fingerprint()
