"""Strict, provenance-bound annotation contract for acne model development.

This module is an untrusted-data boundary.  It distinguishes exhaustive,
partial, and not-assessable review; separates active acne from sequelae and
non-acne findings; and binds every record to image, source-manifest, rights,
ontology, annotation-guide, and reviewer provenance.

Only visible photographic evidence is represented.  In particular,
``physical_depth_mm`` is required to remain null.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Any, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .ontology import (
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
    STATE_SUBTYPE_FIELD,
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
    PostInflammatoryType,
    RelativeColour,
    RelativeInflammation,
    ScarType,
    SurfaceElevation,
    UncertaintyReason,
    Visibility,
)

ANNOTATION_SCHEMA_VERSION: Final = "dermamap-acne-gold-annotation.2"
MAX_JSON_DOCUMENT_BYTES: Final = 64 * 1024 * 1024
MAX_JSONL_RECORDS: Final = 100_000
MAX_IMAGE_DIMENSION_PX: Final = 16_384
MAX_IMAGE_PIXELS: Final = 100_000_000
MAX_ELLIPSE_RASTER_PIXELS: Final = 4_000_000

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class AnnotationContractViolation(ValueError):
    """Raised when an annotation fails the clean-room contract."""


class DataRole(StrEnum):
    COMMERCIAL_TRAIN = "commercial_train"
    COMMERCIAL_VALIDATION = "commercial_validation"
    COMMERCIAL_LOCKED_TEST = "commercial_locked_test"
    CHALLENGE_ONLY = "challenge_only"
    RESEARCH_ONLY = "research_only"
    QUARANTINE = "quarantine"


class LabelOrigin(StrEnum):
    HUMAN_PRIMARY = "human_primary"
    HUMAN_ADJUDICATED = "human_adjudicated"
    MACHINE_ASSISTED_HUMAN_VERIFIED = "machine_assisted_human_verified"


class ReviewStatus(StrEnum):
    SINGLE_REVIEW = "single_review"
    DOUBLE_REVIEW = "double_review"
    ADJUDICATED = "adjudicated"


def _identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must be a 1-256 character identifier containing only "
            "letters, numbers, '.', '_', ':', or '-'"
        )
    return value


def _sha256(value: str, field_name: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be a lowercase SHA-256")
    return value


def _validate_dimensions(width: int, height: int) -> None:
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")
    if width > MAX_IMAGE_DIMENSION_PX or height > MAX_IMAGE_DIMENSION_PX:
        raise ValueError(f"image dimensions cannot exceed {MAX_IMAGE_DIMENSION_PX} pixels per side")
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(f"image pixel count cannot exceed {MAX_IMAGE_PIXELS}")


class ContractModel(BaseModel):
    """Frozen base model with deterministic JSON serialization."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        ser_json_inf_nan="constants",
    )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=False)

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )


class SourceProvenance(ContractModel):
    """Immutable identity and use-decision binding for one source image."""

    source_id: str
    source_revision: str
    asset_id: str
    data_role: DataRole
    encoded_sha256: str
    canonical_pixel_sha256: str
    source_manifest_sha256: str
    rights_decision_id: str
    rights_decision_sha256: str
    patient_group_id: str | None

    @field_validator(
        "source_id",
        "source_revision",
        "asset_id",
        "rights_decision_id",
    )
    @classmethod
    def validate_identifiers(cls, value: str, info: Any) -> str:
        return _identifier(value, info.field_name)

    @field_validator("patient_group_id")
    @classmethod
    def validate_optional_identifier(cls, value: str | None) -> str | None:
        return None if value is None else _identifier(value, "patient_group_id")

    @field_validator(
        "encoded_sha256",
        "canonical_pixel_sha256",
        "source_manifest_sha256",
        "rights_decision_sha256",
    )
    @classmethod
    def validate_hashes(cls, value: str, info: Any) -> str:
        return _sha256(value, info.field_name)

    @model_validator(mode="after")
    def require_patient_group_for_customer_partitions(self) -> SourceProvenance:
        patient_bound_roles = {
            DataRole.COMMERCIAL_TRAIN,
            DataRole.COMMERCIAL_VALIDATION,
            DataRole.COMMERCIAL_LOCKED_TEST,
            DataRole.CHALLENGE_ONLY,
        }
        if self.data_role in patient_bound_roles and self.patient_group_id is None:
            raise ValueError("patient_group_id is required for customer and challenge data")
        return self


class AnnotationProvenance(ContractModel):
    """Reviewer, guide, and optional machine-assistance lineage."""

    reviewer_ids: tuple[str, ...]
    review_status: ReviewStatus
    label_origin: LabelOrigin
    annotation_guide_version: str
    annotation_guide_sha256: str
    annotation_tool_version: str
    machine_suggestion_receipt_sha256: str | None = None
    parent_annotation_sha256: str | None = None

    @field_validator("reviewer_ids")
    @classmethod
    def canonical_reviewer_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        checked = tuple(_identifier(value, "reviewer_ids") for value in values)
        if not checked:
            raise ValueError("reviewer_ids must contain at least one reviewer")
        if len(checked) != len(set(checked)):
            raise ValueError("reviewer_ids cannot contain duplicates")
        return tuple(sorted(checked))

    @field_validator(
        "annotation_guide_version",
        "annotation_tool_version",
    )
    @classmethod
    def validate_identifiers(cls, value: str, info: Any) -> str:
        return _identifier(value, info.field_name)

    @field_validator(
        "annotation_guide_sha256",
        "machine_suggestion_receipt_sha256",
        "parent_annotation_sha256",
    )
    @classmethod
    def validate_optional_hashes(cls, value: str | None, info: Any) -> str | None:
        return None if value is None else _sha256(value, info.field_name)

    @model_validator(mode="after")
    def validate_review_lineage(self) -> AnnotationProvenance:
        if (
            self.review_status in {ReviewStatus.DOUBLE_REVIEW, ReviewStatus.ADJUDICATED}
            and len(self.reviewer_ids) < 2
        ):
            raise ValueError("double review and adjudication require at least two reviewers")
        if (
            self.label_origin is LabelOrigin.HUMAN_ADJUDICATED
            and self.review_status is not ReviewStatus.ADJUDICATED
        ):
            raise ValueError("human_adjudicated origin requires adjudicated review status")
        if self.label_origin is LabelOrigin.MACHINE_ASSISTED_HUMAN_VERIFIED:
            if self.machine_suggestion_receipt_sha256 is None:
                raise ValueError(
                    "machine-assisted labels require a machine suggestion receipt hash"
                )
        elif self.machine_suggestion_receipt_sha256 is not None:
            raise ValueError(
                "machine suggestion receipt is allowed only for machine-assisted labels"
            )
        return self


class PointGeometry(ContractModel):
    x_px: float = Field(ge=0)
    y_px: float = Field(ge=0)


class RLEMask(ContractModel):
    """Canonical row-major binary mask using positive alternating run lengths."""

    geometry_type: Literal["mask_rle"] = "mask_rle"
    image_width_px: int
    image_height_px: int
    rle_counts: tuple[int, ...]
    starts_with_foreground: bool

    @model_validator(mode="after")
    def validate_mask(self) -> RLEMask:
        _validate_dimensions(self.image_width_px, self.image_height_px)
        if not self.rle_counts:
            raise ValueError("rle_counts cannot be empty")
        if any(
            not isinstance(count, int) or isinstance(count, bool) or count <= 0
            for count in self.rle_counts
        ):
            raise ValueError("every RLE count must be a positive integer")
        if sum(self.rle_counts) != self.image_width_px * self.image_height_px:
            raise ValueError("RLE counts must cover exactly the image pixel count")
        if self.foreground_pixel_count == 0:
            raise ValueError("a mask must contain at least one foreground pixel")
        return self

    @property
    def foreground_pixel_count(self) -> int:
        foreground = self.starts_with_foreground
        result = 0
        for count in self.rle_counts:
            if foreground:
                result += count
            foreground = not foreground
        return result

    def foreground_intervals(self) -> tuple[tuple[int, int], ...]:
        intervals: list[tuple[int, int]] = []
        foreground = self.starts_with_foreground
        cursor = 0
        for count in self.rle_counts:
            if foreground:
                intervals.append((cursor, cursor + count))
            cursor += count
            foreground = not foreground
        return tuple(intervals)

    def contains_index(self, index: int) -> bool:
        if index < 0 or index >= self.image_width_px * self.image_height_px:
            return False
        return any(start <= index < end for start, end in self.foreground_intervals())

    def contains_point(self, point: PointGeometry) -> bool:
        x = math.floor(point.x_px)
        y = math.floor(point.y_px)
        if not (0 <= x < self.image_width_px and 0 <= y < self.image_height_px):
            return False
        return self.contains_index(y * self.image_width_px + x)


class EllipseGeometry(ContractModel):
    geometry_type: Literal["ellipse"] = "ellipse"
    image_width_px: int
    image_height_px: int
    center_x_px: float = Field(ge=0)
    center_y_px: float = Field(ge=0)
    radius_x_px: float = Field(gt=0)
    radius_y_px: float = Field(gt=0)
    rotation_degrees: float = Field(default=0, ge=-180, le=180)

    @model_validator(mode="after")
    def validate_ellipse(self) -> EllipseGeometry:
        _validate_dimensions(self.image_width_px, self.image_height_px)
        angle = math.radians(self.rotation_degrees)
        x_extent = math.sqrt(
            (self.radius_x_px * math.cos(angle)) ** 2 + (self.radius_y_px * math.sin(angle)) ** 2
        )
        y_extent = math.sqrt(
            (self.radius_x_px * math.sin(angle)) ** 2 + (self.radius_y_px * math.cos(angle)) ** 2
        )
        if (
            self.center_x_px - x_extent < 0
            or self.center_x_px + x_extent > self.image_width_px
            or self.center_y_px - y_extent < 0
            or self.center_y_px + y_extent > self.image_height_px
        ):
            raise ValueError("ellipse must remain inside original image dimensions")
        raster_width = math.ceil(2 * x_extent) + 2
        raster_height = math.ceil(2 * y_extent) + 2
        if raster_width * raster_height > MAX_ELLIPSE_RASTER_PIXELS:
            raise ValueError(
                f"ellipse rasterization area cannot exceed {MAX_ELLIPSE_RASTER_PIXELS}"
            )
        if not any(True for _ in self.pixel_indices()):
            raise ValueError("ellipse must contain at least one pixel centre")
        return self

    def contains_point(self, point: PointGeometry) -> bool:
        angle = math.radians(self.rotation_degrees)
        delta_x = point.x_px - self.center_x_px
        delta_y = point.y_px - self.center_y_px
        local_x = delta_x * math.cos(angle) + delta_y * math.sin(angle)
        local_y = -delta_x * math.sin(angle) + delta_y * math.cos(angle)
        return (
            local_x * local_x / (self.radius_x_px * self.radius_x_px)
            + local_y * local_y / (self.radius_y_px * self.radius_y_px)
            <= 1.0 + 1e-12
        )

    def pixel_indices(self) -> Iterable[int]:
        angle = math.radians(self.rotation_degrees)
        x_extent = math.sqrt(
            (self.radius_x_px * math.cos(angle)) ** 2 + (self.radius_y_px * math.sin(angle)) ** 2
        )
        y_extent = math.sqrt(
            (self.radius_x_px * math.sin(angle)) ** 2 + (self.radius_y_px * math.cos(angle)) ** 2
        )
        minimum_x = max(0, math.floor(self.center_x_px - x_extent))
        maximum_x = min(self.image_width_px - 1, math.ceil(self.center_x_px + x_extent))
        minimum_y = max(0, math.floor(self.center_y_px - y_extent))
        maximum_y = min(self.image_height_px - 1, math.ceil(self.center_y_px + y_extent))
        for y in range(minimum_y, maximum_y + 1):
            for x in range(minimum_x, maximum_x + 1):
                if self.contains_point(PointGeometry(x_px=x + 0.5, y_px=y + 0.5)):
                    yield y * self.image_width_px + x


FindingGeometry = Annotated[
    RLEMask | EllipseGeometry,
    Field(discriminator="geometry_type"),
]


class CountInterval(ContractModel):
    minimum: int = Field(ge=1)
    maximum: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_order(self) -> CountInterval:
        if self.maximum < self.minimum:
            raise ValueError("count interval maximum cannot be below minimum")
        return self


class PhotographDepthAssessment(ContractModel):
    surface_elevation: SurfaceElevation
    deep_lesion_suspected: DeepLesionSuspicion
    physical_depth_mm: None = None


class VisibleMorphology(ContractModel):
    follicular_plug: ObservationState
    pus: ObservationState
    relative_inflammation: RelativeInflammation
    relative_colour: RelativeColour
    extent: LesionExtent
    visibility: Visibility
    occlusion_fraction: float = Field(ge=0, le=1)


class IgnoreRegion(ContractModel):
    region_id: str
    reason: IgnoreRegionType
    mask: RLEMask

    @field_validator("region_id")
    @classmethod
    def validate_region_id(cls, value: str) -> str:
        return _identifier(value, "region_id")


class VisibleFacialRegion(ContractModel):
    region: FacialRegion
    mask: RLEMask


def _mask_is_subset(candidate: RLEMask, container: RLEMask) -> bool:
    if (
        candidate.image_width_px != container.image_width_px
        or candidate.image_height_px != container.image_height_px
    ):
        return False
    containers = container.foreground_intervals()
    container_index = 0
    for candidate_start, candidate_end in candidate.foreground_intervals():
        while (
            container_index < len(containers) and containers[container_index][1] <= candidate_start
        ):
            container_index += 1
        if container_index >= len(containers):
            return False
        container_start, container_end = containers[container_index]
        if candidate_start < container_start or candidate_end > container_end:
            return False
    return True


def _masks_overlap(left: RLEMask, right: RLEMask) -> bool:
    if left.image_width_px != right.image_width_px or left.image_height_px != right.image_height_px:
        raise ValueError("mask dimensions must match")
    left_intervals = left.foreground_intervals()
    right_intervals = right.foreground_intervals()
    left_index = right_index = 0
    while left_index < len(left_intervals) and right_index < len(right_intervals):
        left_start, left_end = left_intervals[left_index]
        right_start, right_end = right_intervals[right_index]
        if max(left_start, right_start) < min(left_end, right_end):
            return True
        if left_end <= right_end:
            left_index += 1
        else:
            right_index += 1
    return False


class ImageLabelScope(ContractModel):
    scope: AnnotationScope
    assessable_skin_mask: RLEMask | None
    ignore_regions: tuple[IgnoreRegion, ...]
    visible_regions: tuple[VisibleFacialRegion, ...]
    reason_codes: tuple[UncertaintyReason, ...] = ()

    @field_validator("ignore_regions")
    @classmethod
    def canonical_ignore_regions(cls, values: tuple[IgnoreRegion, ...]) -> tuple[IgnoreRegion, ...]:
        identifiers = [item.region_id for item in values]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("ignore region identifiers must be unique")
        return tuple(sorted(values, key=lambda item: item.region_id))

    @field_validator("visible_regions")
    @classmethod
    def canonical_visible_regions(
        cls, values: tuple[VisibleFacialRegion, ...]
    ) -> tuple[VisibleFacialRegion, ...]:
        regions = [item.region for item in values]
        if len(regions) != len(set(regions)):
            raise ValueError("visible facial regions must be unique")
        return tuple(sorted(values, key=lambda item: item.region.value))

    @field_validator("reason_codes")
    @classmethod
    def canonical_reason_codes(
        cls, values: tuple[UncertaintyReason, ...]
    ) -> tuple[UncertaintyReason, ...]:
        if len(values) != len(set(values)):
            raise ValueError("reason_codes cannot contain duplicates")
        return tuple(sorted(values, key=lambda item: item.value))

    @model_validator(mode="after")
    def validate_scope(self) -> ImageLabelScope:
        if self.scope is AnnotationScope.NOT_ASSESSABLE:
            if self.assessable_skin_mask is not None or self.visible_regions:
                raise ValueError(
                    "not-assessable scope cannot carry assessable or visible skin masks"
                )
            if not self.reason_codes:
                raise ValueError("not-assessable scope requires at least one reason code")
            return self

        if self.assessable_skin_mask is None:
            raise ValueError("partial and exhaustive scopes require an assessable-skin mask")
        if not self.visible_regions:
            raise ValueError("partial and exhaustive scopes require visible facial regions")
        if self.scope is AnnotationScope.PARTIAL and not self.reason_codes:
            raise ValueError("partial scope requires at least one reason code")

        for ignored in self.ignore_regions:
            if _masks_overlap(self.assessable_skin_mask, ignored.mask):
                raise ValueError("assessable-skin and ignore-region masks must be disjoint")
        for visible in self.visible_regions:
            if not _mask_is_subset(visible.mask, self.assessable_skin_mask):
                raise ValueError("visible facial-region masks must be inside assessable skin")
        for index, left in enumerate(self.visible_regions):
            for right in self.visible_regions[index + 1 :]:
                if _masks_overlap(left.mask, right.mask):
                    raise ValueError("visible facial-region masks cannot overlap")
        return self


_ATROPHIC_SCARS: Final = frozenset(
    {
        ScarType.ICEPICK,
        ScarType.BOXCAR,
        ScarType.ROLLING,
        ScarType.ATROPHIC_UNTYPED,
    }
)
_RAISED_SCARS: Final = frozenset(
    {
        ScarType.HYPERTROPHIC,
        ScarType.KELOID,
        ScarType.RAISED_UNTYPED,
    }
)
_DEEP_ACTIVE_TYPES: Final = frozenset(
    {
        ActiveLesionType.DEEP_INFLAMMATORY_SUSPECT,
        ActiveLesionType.CONFLUENT_DEEP_SUSPECT,
    }
)
_HARD_NEGATIVE_IGNORE_REASONS: Final = {
    HardNegativeType.BEARD_OR_HAIR: frozenset(
        {IgnoreRegionType.HAIR, IgnoreRegionType.DENSE_BEARD}
    ),
    HardNegativeType.GLARE_OR_SHADOW: frozenset({IgnoreRegionType.GLARE_OR_SHADOW}),
    HardNegativeType.TEXT_OR_UI: frozenset({IgnoreRegionType.TEXT_OR_UI}),
    HardNegativeType.JEWELLERY_OR_BINDI: frozenset({IgnoreRegionType.JEWELLERY_OR_BINDI}),
}


class FindingAnnotation(ContractModel):
    finding_id: str
    annotation_unit: AnnotationUnit
    center: PointGeometry
    geometry: FindingGeometry
    state: FindingState
    active_type: ActiveLesionType | None
    post_inflammatory_type: PostInflammatoryType | None
    scar_type: ScarType | None
    hard_negative_type: HardNegativeType | None
    morphology: VisibleMorphology
    photograph_depth: PhotographDepthAssessment
    anatomical_region: FacialRegion
    count_interval: CountInterval | None
    confidence: AnnotationConfidence
    uncertainty_reason_codes: tuple[UncertaintyReason, ...] = ()

    @field_validator("finding_id")
    @classmethod
    def validate_finding_id(cls, value: str) -> str:
        return _identifier(value, "finding_id")

    @field_validator("uncertainty_reason_codes")
    @classmethod
    def canonical_uncertainty_reasons(
        cls, values: tuple[UncertaintyReason, ...]
    ) -> tuple[UncertaintyReason, ...]:
        if len(values) != len(set(values)):
            raise ValueError("uncertainty_reason_codes cannot contain duplicates")
        return tuple(sorted(values, key=lambda item: item.value))

    @model_validator(mode="after")
    def validate_finding(self) -> FindingAnnotation:
        if self.center.x_px >= self.geometry.image_width_px:
            raise ValueError("finding centre x coordinate is outside the image")
        if self.center.y_px >= self.geometry.image_height_px:
            raise ValueError("finding centre y coordinate is outside the image")
        if isinstance(self.geometry, EllipseGeometry):
            if not math.isclose(self.center.x_px, self.geometry.center_x_px):
                raise ValueError("point and ellipse x coordinates must describe one centre")
            if not math.isclose(self.center.y_px, self.geometry.center_y_px):
                raise ValueError("point and ellipse y coordinates must describe one centre")
        elif not self.geometry.contains_point(self.center):
            raise ValueError("finding centre must be inside its mask")

        if self.annotation_unit is AnnotationUnit.INDIVIDUAL:
            if self.count_interval is not None:
                raise ValueError("individual findings cannot carry a cluster count interval")
            if self.morphology.extent is LesionExtent.CONFLUENT:
                raise ValueError("a confluent finding must use the cluster annotation unit")
        else:
            if not isinstance(self.geometry, RLEMask):
                raise ValueError("cluster findings require mask geometry")
            if self.count_interval is None or self.count_interval.minimum < 2:
                raise ValueError(
                    "cluster findings require a count interval with minimum at least two"
                )

        subtype_values = {
            "active_type": self.active_type,
            "post_inflammatory_type": self.post_inflammatory_type,
            "scar_type": self.scar_type,
            "hard_negative_type": self.hard_negative_type,
        }
        expected_field = STATE_SUBTYPE_FIELD[self.state]
        populated_fields = {
            field_name for field_name, value in subtype_values.items() if value is not None
        }
        if expected_field is None:
            if populated_fields:
                raise ValueError(
                    f"{self.state.value} findings cannot carry a state-specific subtype"
                )
        elif populated_fields != {expected_field}:
            raise ValueError(f"{self.state.value} findings require only {expected_field}")

        requires_reason = (
            self.state is FindingState.UNCERTAIN
            or self.confidence in {AnnotationConfidence.LOW, AnnotationConfidence.VERY_LOW}
            or self.morphology.visibility
            in {Visibility.PARTIAL, Visibility.POOR, Visibility.NOT_ASSESSABLE}
        )
        if requires_reason and not self.uncertainty_reason_codes:
            raise ValueError(
                "uncertain, low-confidence, or limited-visibility findings require reasons"
            )
        if (
            self.morphology.visibility is Visibility.NOT_ASSESSABLE
            and self.state is not FindingState.UNCERTAIN
        ):
            raise ValueError("a non-assessable finding cannot receive a supported state")

        self._validate_clinical_compatibility()
        return self

    def _validate_clinical_compatibility(self) -> None:
        elevation = self.photograph_depth.surface_elevation
        deep_suspected = self.photograph_depth.deep_lesion_suspected

        if self.state is FindingState.ACTIVE_ACNE:
            assert self.active_type is not None
            if (
                self.active_type is ActiveLesionType.OPEN_COMEDONE
                and self.morphology.follicular_plug is not ObservationState.PRESENT
            ):
                raise ValueError("open comedones require a visible follicular plug")
            if (
                self.active_type is ActiveLesionType.PUSTULE
                and self.morphology.pus is not ObservationState.PRESENT
            ):
                raise ValueError("pustules require visible pus")
            if (
                self.active_type is ActiveLesionType.PAPULE
                and self.morphology.pus is not ObservationState.ABSENT
            ):
                raise ValueError("papules require pus='absent'")
            if self.active_type in _DEEP_ACTIVE_TYPES:
                if deep_suspected is not DeepLesionSuspicion.YES:
                    raise ValueError("deep inflammatory types require deep_lesion_suspected='yes'")
            elif deep_suspected is DeepLesionSuspicion.YES:
                raise ValueError("deep suspicion requires a deep inflammatory suspect active type")
            if self.active_type is ActiveLesionType.CONFLUENT_DEEP_SUSPECT:
                if self.annotation_unit is not AnnotationUnit.CLUSTER:
                    raise ValueError("confluent deep suspect requires a cluster annotation")
                if self.morphology.extent is not LesionExtent.CONFLUENT:
                    raise ValueError("confluent deep suspect requires extent='confluent'")

        if self.state is FindingState.POST_INFLAMMATORY_CHANGE:
            assert self.post_inflammatory_type is not None
            if elevation not in {SurfaceElevation.FLAT, SurfaceElevation.INDETERMINATE}:
                raise ValueError("post-inflammatory macules must be flat or indeterminate")
            if deep_suspected is DeepLesionSuspicion.YES:
                raise ValueError("post-inflammatory change cannot assert deep inflammation")
            if (
                self.post_inflammatory_type is PostInflammatoryType.HYPERPIGMENTED_MACULE
                and self.morphology.relative_colour
                not in {
                    RelativeColour.HYPERPIGMENTED,
                    RelativeColour.MIXED,
                    RelativeColour.INDETERMINATE,
                }
            ):
                raise ValueError("hyperpigmented macules require compatible relative colour")
            if (
                self.post_inflammatory_type
                is PostInflammatoryType.ERYTHEMATOUS_OR_VIOLACEOUS_MACULE
                and self.morphology.relative_colour
                not in {
                    RelativeColour.ERYTHEMATOUS,
                    RelativeColour.VIOLACEOUS,
                    RelativeColour.MIXED,
                    RelativeColour.INDETERMINATE,
                }
            ):
                raise ValueError(
                    "erythematous/violaceous macules require compatible relative colour"
                )

        if self.state is FindingState.SCAR:
            assert self.scar_type is not None
            if deep_suspected is DeepLesionSuspicion.YES:
                raise ValueError("scar appearance cannot assert a deep inflammatory lesion")
            if self.scar_type in _ATROPHIC_SCARS and elevation not in {
                SurfaceElevation.DEPRESSED,
                SurfaceElevation.INDETERMINATE,
            }:
                raise ValueError("atrophic scars must be depressed or indeterminate")
            if self.scar_type in _RAISED_SCARS and elevation not in {
                SurfaceElevation.RAISED,
                SurfaceElevation.INDETERMINATE,
            }:
                raise ValueError("raised scars must be raised or indeterminate")

        if (
            self.state is FindingState.MIMIC_OR_NONACNE
            and self.annotation_unit is not AnnotationUnit.INDIVIDUAL
        ):
            raise ValueError("hard-negative findings must use individual units")


def _geometry_is_subset_of_mask(
    geometry: FindingGeometry,
    mask: RLEMask,
) -> bool:
    if isinstance(geometry, RLEMask):
        return _mask_is_subset(geometry, mask)
    if (
        geometry.image_width_px != mask.image_width_px
        or geometry.image_height_px != mask.image_height_px
    ):
        return False
    pixels = tuple(geometry.pixel_indices())
    return bool(pixels) and all(mask.contains_index(index) for index in pixels)


class ImageAnnotationV2(ContractModel):
    record_id: str
    image_id: str
    image_width_px: int
    image_height_px: int
    source: SourceProvenance
    annotation: AnnotationProvenance
    label_scope: ImageLabelScope
    findings: tuple[FindingAnnotation, ...]
    schema_version: Literal["dermamap-acne-gold-annotation.2"] = ANNOTATION_SCHEMA_VERSION
    ontology_version: Literal["dermamap-indian-acne-visible-evidence.1"] = ONTOLOGY_VERSION
    ontology_fingerprint: str = ONTOLOGY_FINGERPRINT

    @field_validator("record_id", "image_id")
    @classmethod
    def validate_identifiers(cls, value: str, info: Any) -> str:
        return _identifier(value, info.field_name)

    @field_validator("ontology_fingerprint")
    @classmethod
    def validate_ontology_fingerprint(cls, value: str) -> str:
        value = _sha256(value, "ontology_fingerprint")
        if value != ONTOLOGY_FINGERPRINT:
            raise ValueError("ontology_fingerprint does not match the clean ontology")
        return value

    @field_validator("findings")
    @classmethod
    def canonical_findings(
        cls, values: tuple[FindingAnnotation, ...]
    ) -> tuple[FindingAnnotation, ...]:
        identifiers = [item.finding_id for item in values]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("finding identifiers must be unique")
        geometry_json = [item.geometry.to_json() for item in values]
        if len(geometry_json) != len(set(geometry_json)):
            raise ValueError("duplicate finding geometry is not allowed")
        return tuple(sorted(values, key=lambda item: item.finding_id))

    @model_validator(mode="after")
    def validate_image_record(self) -> ImageAnnotationV2:
        _validate_dimensions(self.image_width_px, self.image_height_px)
        if self.source.asset_id != self.image_id:
            raise ValueError("source asset_id must equal image_id")
        self._validate_dimensions()
        if self.label_scope.scope is AnnotationScope.NOT_ASSESSABLE:
            if self.findings:
                raise ValueError("not-assessable images cannot carry findings")
            return self

        assessable = self.label_scope.assessable_skin_mask
        assert assessable is not None
        visible_by_region = {
            visible.region: visible.mask for visible in self.label_scope.visible_regions
        }
        for finding in self.findings:
            geometry_on_skin = _geometry_is_subset_of_mask(finding.geometry, assessable)
            center_on_skin = assessable.contains_point(finding.center)
            if finding.state is FindingState.MIMIC_OR_NONACNE:
                assert finding.hard_negative_type is not None
                allowed_reasons = _HARD_NEGATIVE_IGNORE_REASONS.get(
                    finding.hard_negative_type, frozenset()
                )
                compatible_masks = tuple(
                    ignored.mask
                    for ignored in self.label_scope.ignore_regions
                    if ignored.reason in allowed_reasons
                )
                geometry_in_ignore = any(
                    _geometry_is_subset_of_mask(finding.geometry, mask) for mask in compatible_masks
                )
                center_in_ignore = any(
                    mask.contains_point(finding.center) for mask in compatible_masks
                )
                if geometry_on_skin and center_on_skin:
                    self._validate_anatomical_region(finding, visible_by_region)
                elif not (allowed_reasons and geometry_in_ignore and center_in_ignore):
                    raise ValueError(
                        "hard negatives must be on assessable skin or a compatible ignore region"
                    )
                elif finding.anatomical_region is not FacialRegion.OTHER:
                    raise ValueError(
                        "hard negatives in ignore regions require anatomical_region='other'"
                    )
            else:
                if not geometry_on_skin or not center_on_skin:
                    raise ValueError(
                        "clinical and uncertain findings must remain inside assessable skin"
                    )
                self._validate_anatomical_region(finding, visible_by_region)
        return self

    def _validate_dimensions(self) -> None:
        masks: list[RLEMask] = []
        if self.label_scope.assessable_skin_mask is not None:
            masks.append(self.label_scope.assessable_skin_mask)
        masks.extend(item.mask for item in self.label_scope.ignore_regions)
        masks.extend(item.mask for item in self.label_scope.visible_regions)
        for mask in masks:
            if (
                mask.image_width_px != self.image_width_px
                or mask.image_height_px != self.image_height_px
            ):
                raise ValueError("all scope masks must use original image dimensions")
        for finding in self.findings:
            if (
                finding.geometry.image_width_px != self.image_width_px
                or finding.geometry.image_height_px != self.image_height_px
            ):
                raise ValueError("all finding geometry must use original image dimensions")

    @staticmethod
    def _validate_anatomical_region(
        finding: FindingAnnotation,
        visible_by_region: Mapping[FacialRegion, RLEMask],
    ) -> None:
        region_mask = visible_by_region.get(finding.anatomical_region)
        if region_mask is None:
            raise ValueError("finding anatomical_region must be declared as visible")
        if not region_mask.contains_point(finding.center):
            raise ValueError("finding centre must be inside its anatomical-region mask")


def mask_from_foreground_intervals(
    *,
    image_width_px: int,
    image_height_px: int,
    foreground_intervals: Sequence[tuple[int, int]],
) -> RLEMask:
    """Build the one canonical RLE encoding for sorted foreground intervals."""

    _validate_dimensions(image_width_px, image_height_px)
    total = image_width_px * image_height_px
    if not foreground_intervals:
        raise AnnotationContractViolation("foreground_intervals cannot be empty")
    normalised: list[tuple[int, int]] = []
    for raw_start, raw_end in foreground_intervals:
        if (
            not isinstance(raw_start, int)
            or isinstance(raw_start, bool)
            or not isinstance(raw_end, int)
            or isinstance(raw_end, bool)
            or raw_start < 0
            or raw_end <= raw_start
            or raw_end > total
        ):
            raise AnnotationContractViolation(
                "foreground intervals must be integer half-open ranges inside the image"
            )
        if normalised and raw_start < normalised[-1][1]:
            raise AnnotationContractViolation("foreground intervals cannot overlap")
        if normalised and raw_start == normalised[-1][1]:
            normalised[-1] = (normalised[-1][0], raw_end)
        else:
            normalised.append((raw_start, raw_end))

    segments: list[tuple[bool, int]] = []
    cursor = 0
    for start, end in normalised:
        if cursor < start:
            segments.append((False, start - cursor))
        segments.append((True, end - start))
        cursor = end
    if cursor < total:
        segments.append((False, total - cursor))

    return RLEMask(
        image_width_px=image_width_px,
        image_height_px=image_height_px,
        rle_counts=tuple(length for _, length in segments),
        starts_with_foreground=segments[0][0],
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AnnotationContractViolation(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_nonfinite(token: str) -> None:
    raise AnnotationContractViolation(f"non-finite JSON number is forbidden: {token}")


def _decode_json_document(value: str | bytes) -> tuple[str, Any]:
    if isinstance(value, bytes):
        if len(value) > MAX_JSON_DOCUMENT_BYTES:
            raise AnnotationContractViolation("JSON document exceeds its size limit")
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AnnotationContractViolation("annotation JSON must be UTF-8") from exc
    elif isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_JSON_DOCUMENT_BYTES:
            raise AnnotationContractViolation("JSON document exceeds its size limit")
        text = value
    else:
        raise AnnotationContractViolation("annotation JSON must be str or bytes")
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )
    except AnnotationContractViolation:
        raise
    except json.JSONDecodeError as exc:
        raise AnnotationContractViolation("annotation is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise AnnotationContractViolation("annotation root must be a JSON object")
    return text, payload


def parse_image_annotation_json(
    value: str | bytes,
    *,
    canonical_required: bool = True,
) -> ImageAnnotationV2:
    """Validate one JSON record and optionally require its exact byte form."""

    text, _ = _decode_json_document(value)
    try:
        annotation = ImageAnnotationV2.model_validate_json(text)
    except ValidationError as exc:
        raise AnnotationContractViolation(f"annotation contract violation: {exc}") from exc
    if canonical_required and text != annotation.to_json():
        raise AnnotationContractViolation("annotation is not in canonical byte form")
    return annotation


def parse_image_annotation_dict(value: Mapping[str, Any]) -> ImageAnnotationV2:
    """Validate a JSON-like mapping and reject non-canonical collection order."""

    if not isinstance(value, Mapping):
        raise AnnotationContractViolation("annotation must be a mapping")
    try:
        serialized = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise AnnotationContractViolation("annotation mapping is not strict JSON") from exc
    annotation = parse_image_annotation_json(serialized, canonical_required=False)
    if value != annotation.to_dict():
        raise AnnotationContractViolation("annotation mapping is not canonical")
    return annotation


def annotations_to_jsonl(records: Sequence[ImageAnnotationV2]) -> str:
    """Serialize a unique, record-id-sorted annotation collection."""

    if isinstance(records, (str, bytes)):
        raise AnnotationContractViolation("records must be an annotation sequence")
    canonical = tuple(sorted(records, key=lambda item: item.record_id))
    record_ids = [record.record_id for record in canonical]
    if len(record_ids) != len(set(record_ids)):
        raise AnnotationContractViolation("record identifiers must be unique")
    return "".join(f"{record.to_json()}\n" for record in canonical)


def parse_annotations_jsonl(value: str | bytes) -> tuple[ImageAnnotationV2, ...]:
    """Parse canonical JSONL with no blank lines or implicit final record."""

    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AnnotationContractViolation("annotation JSONL must be UTF-8") from exc
    elif isinstance(value, str):
        text = value
    else:
        raise AnnotationContractViolation("annotation JSONL must be str or bytes")
    if not text:
        return ()
    if not text.endswith("\n"):
        raise AnnotationContractViolation("annotation JSONL must end with a newline")
    lines = text[:-1].split("\n")
    if len(lines) > MAX_JSONL_RECORDS:
        raise AnnotationContractViolation("annotation JSONL exceeds its record limit")
    if any(not line for line in lines):
        raise AnnotationContractViolation("annotation JSONL cannot contain blank lines")
    records = tuple(parse_image_annotation_json(line) for line in lines)
    if tuple(record.record_id for record in records) != tuple(
        sorted(record.record_id for record in records)
    ):
        raise AnnotationContractViolation(
            "annotation JSONL records must be canonically ordered by record_id"
        )
    if len({record.record_id for record in records}) != len(records):
        raise AnnotationContractViolation("annotation JSONL record identifiers must be unique")
    return records
