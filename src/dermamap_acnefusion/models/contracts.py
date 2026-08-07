"""Tensor-only contracts for the untrained clean-room hybrid architecture.

The objects in this module describe raw neural-network evidence.  Logits and
scores are deliberately not called probabilities or clinical confidence.  The
contracts contain no treatment output and no metric-depth output.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Final

import torch
from torch import Tensor

STATE_ORDER: Final = (
    "active_acne",
    "resolving_lesion",
    "post_inflammatory_change",
    "scar",
    "mimic_or_nonacne",
    "uncertain",
)
ACTIVE_TYPE_ORDER: Final = (
    "open_comedone",
    "closed_comedone",
    "comedone_unspecified",
    "papule",
    "pustule",
    "deep_inflammatory_suspect",
    "confluent_deep_suspect",
)
POST_INFLAMMATORY_TYPE_ORDER: Final = (
    "hyperpigmented_macule",
    "erythematous_or_violaceous_macule",
    "post_inflammatory_unspecified",
)
SCAR_TYPE_ORDER: Final = (
    "icepick",
    "boxcar",
    "rolling",
    "atrophic_untyped",
    "hypertrophic",
    "keloid",
    "raised_untyped",
)
HARD_NEGATIVE_TYPE_ORDER: Final = (
    "pore_or_follicle",
    "beard_or_hair",
    "freckle_or_nevus",
    "glare_or_shadow",
    "text_or_ui",
    "jewellery_or_bindi",
    "normal_structure",
    "crust_or_excoriation",
    "possible_mimic",
)
REGION_ORDER: Final = (
    "post_inflammatory_change",
    "scar",
    "confluent_active_suspect",
)
UNCERTAINTY_REASON_ORDER: Final = (
    "insufficient_resolution",
    "out_of_focus",
    "occluded",
    "glare_or_shadow",
    "colour_unreliable",
    "ambiguous_morphology",
    "overlapping_findings",
    "possible_mimic",
    "partial_view",
    "other",
)


class TensorContractError(ValueError):
    """Raised when a tensor crosses a model boundary with an invalid contract."""


def _require_tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TensorContractError(f"{name} must be a torch.Tensor")
    return value


def _require_shape(value: Tensor, expected: tuple[int | None, ...], name: str) -> None:
    if value.ndim != len(expected):
        raise TensorContractError(
            f"{name} must have rank {len(expected)}, received shape {tuple(value.shape)}"
        )
    for index, (actual, wanted) in enumerate(zip(value.shape, expected, strict=True)):
        if wanted is not None and actual != wanted:
            raise TensorContractError(
                f"{name} dimension {index} must be {wanted}, received {actual}"
            )


def _require_float(value: Tensor, name: str) -> None:
    if not value.is_floating_point():
        raise TensorContractError(f"{name} must be floating point")


def _require_finite(value: Tensor, name: str) -> None:
    if value.numel() and not bool(torch.isfinite(value).all()):
        raise TensorContractError(f"{name} must contain only finite values")


def _require_bool(value: Tensor, name: str) -> None:
    if value.dtype is not torch.bool:
        raise TensorContractError(f"{name} must have dtype torch.bool")


def _require_int64(value: Tensor, name: str) -> None:
    if value.dtype is not torch.int64:
        raise TensorContractError(f"{name} must have dtype torch.int64")


def assert_finite_tensors(value: object, *, path: str = "output") -> None:
    """Recursively reject non-finite floating tensors in a dataclass output."""

    if isinstance(value, Tensor):
        if value.is_floating_point():
            _require_finite(value, path)
        return
    if is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            assert_finite_tensors(getattr(value, item.name), path=f"{path}.{item.name}")


@dataclass(frozen=True, slots=True)
class HybridInputBatch:
    """Packed full-image and native-tile inputs.

    Coordinates in ``tile_boxes_normalized`` are ``x0, y0, x1, y1`` fractions
    of the corresponding source image, using values in ``[0, 1]``.
    """

    global_rgb: Tensor
    global_valid_mask: Tensor
    tile_rgb: Tensor
    tile_valid_mask: Tensor
    tile_source_index: Tensor
    tile_boxes_normalized: Tensor

    def validate(self) -> None:
        global_rgb = _require_tensor(self.global_rgb, "global_rgb")
        global_valid = _require_tensor(self.global_valid_mask, "global_valid_mask")
        tile_rgb = _require_tensor(self.tile_rgb, "tile_rgb")
        tile_valid = _require_tensor(self.tile_valid_mask, "tile_valid_mask")
        source_index = _require_tensor(self.tile_source_index, "tile_source_index")
        boxes = _require_tensor(self.tile_boxes_normalized, "tile_boxes_normalized")

        _require_shape(global_rgb, (None, 3, None, None), "global_rgb")
        _require_shape(
            global_valid,
            (global_rgb.shape[0], 1, global_rgb.shape[2], global_rgb.shape[3]),
            "global_valid_mask",
        )
        _require_shape(tile_rgb, (None, 3, None, None), "tile_rgb")
        if tile_rgb.shape[-2:] != (tile_rgb.shape[-1], tile_rgb.shape[-1]):
            raise TensorContractError("tile_rgb must contain square tiles")
        if tile_rgb.shape[-1] % 16:
            raise TensorContractError("tile side must be divisible by 16")
        _require_shape(
            tile_valid,
            (tile_rgb.shape[0], 1, tile_rgb.shape[2], tile_rgb.shape[3]),
            "tile_valid_mask",
        )
        _require_shape(source_index, (tile_rgb.shape[0],), "tile_source_index")
        _require_shape(boxes, (tile_rgb.shape[0], 4), "tile_boxes_normalized")

        _require_float(global_rgb, "global_rgb")
        _require_float(tile_rgb, "tile_rgb")
        _require_float(boxes, "tile_boxes_normalized")
        _require_bool(global_valid, "global_valid_mask")
        _require_bool(tile_valid, "tile_valid_mask")
        _require_int64(source_index, "tile_source_index")
        for name, tensor in (
            ("global_rgb", global_rgb),
            ("tile_rgb", tile_rgb),
            ("tile_boxes_normalized", boxes),
        ):
            _require_finite(tensor, name)
        for name, tensor in (("global_rgb", global_rgb), ("tile_rgb", tile_rgb)):
            if tensor.numel() and (bool((tensor < 0).any()) or bool((tensor > 1).any())):
                raise TensorContractError(f"{name} must contain sRGB values in [0, 1]")
        if source_index.numel() and (
            int(source_index.min()) < 0 or int(source_index.max()) >= global_rgb.shape[0]
        ):
            raise TensorContractError("tile_source_index references a missing source image")
        if boxes.numel():
            if bool((boxes < 0).any()) or bool((boxes > 1).any()):
                raise TensorContractError("tile_boxes_normalized must remain in [0, 1]")
            if bool((boxes[:, 2:] <= boxes[:, :2]).any()):
                raise TensorContractError("tile boxes must have positive width and height")


@dataclass(frozen=True, slots=True)
class CandidateSites:
    """Candidate sampling sites supplied by a decoder or supervised target path."""

    tile_index: Tensor
    xy_normalized: Tensor

    def validate(self, *, tile_count: int) -> None:
        _require_shape(self.tile_index, (None,), "candidate tile_index")
        _require_shape(
            self.xy_normalized,
            (self.tile_index.shape[0], 2),
            "candidate xy_normalized",
        )
        _require_int64(self.tile_index, "candidate tile_index")
        _require_float(self.xy_normalized, "candidate xy_normalized")
        _require_finite(self.xy_normalized, "candidate xy_normalized")
        if self.tile_index.numel() and (
            int(self.tile_index.min()) < 0 or int(self.tile_index.max()) >= tile_count
        ):
            raise TensorContractError("candidate tile_index is outside the packed tile batch")
        if self.xy_normalized.numel() and (
            bool((self.xy_normalized < 0).any()) or bool((self.xy_normalized > 1).any())
        ):
            raise TensorContractError("candidate xy_normalized must remain in [0, 1]")


@dataclass(frozen=True, slots=True)
class GlobalFeatures:
    spatial: Tensor
    pooled: Tensor
    valid: Tensor

    def validate(self, *, batch_size: int | None = None) -> None:
        _require_shape(self.spatial, (batch_size, None, None, None), "global spatial")
        _require_shape(
            self.pooled,
            (self.spatial.shape[0], self.spatial.shape[1]),
            "global pooled",
        )
        _require_shape(
            self.valid,
            (self.spatial.shape[0], 1, self.spatial.shape[2], self.spatial.shape[3]),
            "global feature valid",
        )
        _require_float(self.spatial, "global spatial")
        _require_float(self.pooled, "global pooled")
        _require_bool(self.valid, "global feature valid")
        assert_finite_tensors(self, path="global_features")


@dataclass(frozen=True, slots=True)
class FeaturePyramid:
    s4: Tensor
    s8: Tensor
    s16: Tensor
    valid_s4: Tensor
    valid_s8: Tensor
    valid_s16: Tensor

    def validate(self, *, tile_count: int | None = None) -> None:
        for stride, feature, valid in (
            (4, self.s4, self.valid_s4),
            (8, self.s8, self.valid_s8),
            (16, self.s16, self.valid_s16),
        ):
            _require_shape(feature, (tile_count, None, None, None), f"s{stride}")
            _require_shape(
                valid,
                (feature.shape[0], 1, feature.shape[2], feature.shape[3]),
                f"valid_s{stride}",
            )
            _require_float(feature, f"s{stride}")
            _require_bool(valid, f"valid_s{stride}")
        if self.s4.shape[-2] != self.s8.shape[-2] * 2:
            raise TensorContractError("s4 and s8 heights must differ by exactly two")
        if self.s4.shape[-1] != self.s8.shape[-1] * 2:
            raise TensorContractError("s4 and s8 widths must differ by exactly two")
        if self.s8.shape[-2] != self.s16.shape[-2] * 2:
            raise TensorContractError("s8 and s16 heights must differ by exactly two")
        if self.s8.shape[-1] != self.s16.shape[-1] * 2:
            raise TensorContractError("s8 and s16 widths must differ by exactly two")
        assert_finite_tensors(self, path="feature_pyramid")


@dataclass(frozen=True, slots=True)
class ProposalMaps:
    center_logits: Tensor
    center_offsets: Tensor
    log_radii: Tensor
    rotation_vector: Tensor
    annotation_unit_logits: Tensor


@dataclass(frozen=True, slots=True)
class SubtypeLogits:
    active: Tensor
    post_inflammatory: Tensor
    scar: Tensor
    hard_negative: Tensor


@dataclass(frozen=True, slots=True)
class AttributeLogits:
    follicular_plug: Tensor
    pus: Tensor
    relative_inflammation: Tensor
    relative_colour: Tensor
    surface_elevation: Tensor
    deep_lesion_suspicion: Tensor
    extent: Tensor
    visibility: Tensor
    occlusion_raw: Tensor


@dataclass(frozen=True, slots=True)
class RawUncertaintyEvidence:
    image_ood_score: Tensor
    image_quality_logits: Tensor
    candidate_log_variance: Tensor
    candidate_embeddings: Tensor


@dataclass(frozen=True, slots=True)
class CandidateHeadOutput:
    state_logits: Tensor
    subtypes: SubtypeLogits
    attributes: AttributeLogits


@dataclass(frozen=True, slots=True)
class HybridRawOutput:
    proposals: ProposalMaps
    assessable_skin_roi_logits: Tensor
    region_logits: Tensor
    candidates: CandidateHeadOutput
    uncertainty: RawUncertaintyEvidence

    def validate(self, *, tile_count: int, batch_size: int, candidate_count: int) -> None:
        proposal_shape = self.proposals.center_logits.shape
        _require_shape(
            self.proposals.center_logits,
            (tile_count, 1, None, None),
            "center_logits",
        )
        for name, value, channels in (
            ("center_offsets", self.proposals.center_offsets, 2),
            ("log_radii", self.proposals.log_radii, 2),
            ("rotation_vector", self.proposals.rotation_vector, 2),
            ("annotation_unit_logits", self.proposals.annotation_unit_logits, 2),
        ):
            _require_shape(
                value,
                (tile_count, channels, proposal_shape[2], proposal_shape[3]),
                name,
            )
        _require_shape(
            self.assessable_skin_roi_logits,
            (tile_count, 1, proposal_shape[2], proposal_shape[3]),
            "assessable_skin_roi_logits",
        )
        _require_shape(
            self.region_logits,
            (tile_count, len(REGION_ORDER), proposal_shape[2], proposal_shape[3]),
            "region_logits",
        )
        _require_shape(
            self.candidates.state_logits,
            (candidate_count, len(STATE_ORDER)),
            "state_logits",
        )
        for name, value, classes in (
            ("active subtype", self.candidates.subtypes.active, len(ACTIVE_TYPE_ORDER)),
            (
                "post-inflammatory subtype",
                self.candidates.subtypes.post_inflammatory,
                len(POST_INFLAMMATORY_TYPE_ORDER),
            ),
            ("scar subtype", self.candidates.subtypes.scar, len(SCAR_TYPE_ORDER)),
            (
                "hard-negative subtype",
                self.candidates.subtypes.hard_negative,
                len(HARD_NEGATIVE_TYPE_ORDER),
            ),
        ):
            _require_shape(value, (candidate_count, classes), name)
        for name, value, classes in (
            ("follicular_plug", self.candidates.attributes.follicular_plug, 4),
            ("pus", self.candidates.attributes.pus, 4),
            (
                "relative_inflammation",
                self.candidates.attributes.relative_inflammation,
                6,
            ),
            ("relative_colour", self.candidates.attributes.relative_colour, 9),
            ("surface_elevation", self.candidates.attributes.surface_elevation, 4),
            (
                "deep_lesion_suspicion",
                self.candidates.attributes.deep_lesion_suspicion,
                3,
            ),
            ("extent", self.candidates.attributes.extent, 3),
            ("visibility", self.candidates.attributes.visibility, 4),
            ("occlusion_raw", self.candidates.attributes.occlusion_raw, 2),
        ):
            _require_shape(value, (candidate_count, classes), name)
        _require_shape(
            self.uncertainty.image_ood_score,
            (batch_size,),
            "image_ood_score",
        )
        _require_shape(
            self.uncertainty.image_quality_logits,
            (batch_size, len(UNCERTAINTY_REASON_ORDER)),
            "image_quality_logits",
        )
        _require_shape(
            self.uncertainty.candidate_log_variance,
            (candidate_count, len(STATE_ORDER)),
            "candidate_log_variance",
        )
        _require_shape(
            self.uncertainty.candidate_embeddings,
            (candidate_count, None),
            "candidate_embeddings",
        )
        assert_finite_tensors(self)


@dataclass(frozen=True, slots=True)
class GatedSubtypeLogits:
    active_candidate_index: Tensor
    active: Tensor
    post_inflammatory_candidate_index: Tensor
    post_inflammatory: Tensor
    scar_candidate_index: Tensor
    scar: Tensor
    hard_negative_candidate_index: Tensor
    hard_negative: Tensor


def gate_subtype_logits(
    subtypes: SubtypeLogits,
    state_index: Tensor,
) -> GatedSubtypeLogits:
    """Select only ontology-compatible subtype rows for an explicit state choice."""

    _require_shape(state_index, (subtypes.active.shape[0],), "state_index")
    _require_int64(state_index, "state_index")
    if state_index.numel() and (
        int(state_index.min()) < 0 or int(state_index.max()) >= len(STATE_ORDER)
    ):
        raise TensorContractError("state_index contains an unsupported state")

    def select(state_name: str, values: Tensor) -> tuple[Tensor, Tensor]:
        index = torch.nonzero(
            state_index == STATE_ORDER.index(state_name),
            as_tuple=False,
        ).flatten()
        return index, values.index_select(0, index)

    active_index, active = select("active_acne", subtypes.active)
    post_index, post = select(
        "post_inflammatory_change",
        subtypes.post_inflammatory,
    )
    scar_index, scar = select("scar", subtypes.scar)
    negative_index, negative = select("mimic_or_nonacne", subtypes.hard_negative)
    return GatedSubtypeLogits(
        active_candidate_index=active_index,
        active=active,
        post_inflammatory_candidate_index=post_index,
        post_inflammatory=post,
        scar_candidate_index=scar_index,
        scar=scar,
        hard_negative_candidate_index=negative_index,
        hard_negative=negative,
    )
