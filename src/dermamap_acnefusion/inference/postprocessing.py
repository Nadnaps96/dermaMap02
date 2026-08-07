"""Deterministic proposal decoding, duplicate suppression, and evidence mapping.

All thresholds in this module come from checksum-bound release artifacts.  Raw
network values are never exposed as clinical probabilities.  The output is a
small JSON-compatible evidence dictionary accepted by ``EngineEvidence``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from torch import Tensor
from torch.nn import functional as F

from dermamap_acnefusion.contracts.ontology import (
    DeepLesionSuspicion,
    FindingState,
    UncertaintyReason,
)
from dermamap_acnefusion.models.contracts import (
    ACTIVE_TYPE_ORDER,
    HARD_NEGATIVE_TYPE_ORDER,
    POST_INFLAMMATORY_TYPE_ORDER,
    SCAR_TYPE_ORDER,
    STATE_ORDER,
    UNCERTAINTY_REASON_ORDER,
    CandidateSites,
    HybridRawOutput,
    gate_subtype_logits,
)
from dermamap_acnefusion.releases.schema import ReleaseCapabilities

from .class_support import ClassPositiveSupervisionCounts
from .intake import DecodedImage
from .preprocessing import (
    PreparedHybridInput,
    source_point_to_most_centered_tile,
)

_DEEP_SUSPICION_ORDER = tuple(item.value for item in DeepLesionSuspicion)


class CalibrationConfig(BaseModel):
    """Frozen validation-fitted transforms for raw model logits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.hybrid-calibration.v1"]
    proposal_temperature: float = Field(gt=0.0, le=100.0)
    proposal_bias: float = Field(ge=-100.0, le=100.0)
    state_temperature: float = Field(gt=0.0, le=100.0)
    state_bias: tuple[float, ...]
    subtype_temperature: float = Field(gt=0.0, le=100.0)
    deep_suspicion_temperature: float = Field(gt=0.0, le=100.0)
    image_ood_temperature: float = Field(gt=0.0, le=100.0)
    image_ood_bias: float = Field(ge=-100.0, le=100.0)
    quality_temperature: float = Field(gt=0.0, le=100.0)
    quality_bias: tuple[float, ...]

    @model_validator(mode="after")
    def validate_vector_lengths(self) -> CalibrationConfig:
        if len(self.state_bias) != len(STATE_ORDER):
            raise ValueError("state_bias must contain one value per finding state")
        if len(self.quality_bias) != len(UNCERTAINTY_REASON_ORDER):
            raise ValueError("quality_bias must contain one value per uncertainty reason")
        if any(not math.isfinite(value) for value in (*self.state_bias, *self.quality_bias)):
            raise ValueError("calibration bias vectors must be finite")
        return self


class PostprocessingConfig(BaseModel):
    """Frozen candidate decoder and duplicate-suppression policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.hybrid-postprocessing.v2"]
    assessable_skin_roi_score_threshold: float = Field(ge=0.0, le=1.0)
    proposal_score_threshold: float = Field(ge=0.0, le=1.0)
    local_maximum_kernel: int = Field(ge=1, le=15)
    min_radius_feature_px: float = Field(gt=0.0, le=128.0)
    max_radius_feature_px: float = Field(gt=0.0, le=256.0)
    max_proposals_per_tile: int = Field(ge=1, le=5_000)
    max_pre_nms_proposals: int = Field(ge=1, le=20_000)
    nms_iou_threshold: float = Field(ge=0.0, le=1.0)
    max_findings: int = Field(ge=1, le=10_000)
    minimum_state_score: float = Field(ge=0.0, le=1.0)
    minimum_subtype_score: float = Field(ge=0.0, le=1.0)
    minimum_finding_score: float = Field(ge=0.0, le=1.0)
    emit_states: tuple[FindingState, ...]

    @model_validator(mode="after")
    def validate_policy(self) -> PostprocessingConfig:
        if self.local_maximum_kernel % 2 == 0:
            raise ValueError("local_maximum_kernel must be odd")
        if self.max_radius_feature_px < self.min_radius_feature_px:
            raise ValueError("maximum radius cannot be smaller than minimum radius")
        if self.max_pre_nms_proposals < self.max_proposals_per_tile:
            raise ValueError("max_pre_nms_proposals cannot be smaller than per-tile maximum")
        if self.max_findings > self.max_pre_nms_proposals:
            raise ValueError("max_findings cannot exceed max_pre_nms_proposals")
        if not self.emit_states or len(self.emit_states) != len(set(self.emit_states)):
            raise ValueError("emit_states must be non-empty and unique")
        return self


class AbstentionConfig(BaseModel):
    """Image and candidate uncertainty policy frozen before locked evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.hybrid-abstention.v1"]
    minimum_short_side_px: int = Field(ge=1, le=12_000)
    maximum_image_ood_score: float = Field(ge=0.0, le=1.0)
    quality_score_thresholds: dict[UncertaintyReason, float]
    maximum_candidate_log_variance: float = Field(ge=-100.0, le=100.0)
    abstain_when_no_candidates: Literal[True] = True

    @field_validator("quality_score_thresholds")
    @classmethod
    def require_every_quality_reason(
        cls,
        value: dict[UncertaintyReason, float],
    ) -> dict[UncertaintyReason, float]:
        if set(value) != set(UncertaintyReason):
            raise ValueError("quality thresholds must cover every uncertainty reason")
        if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in value.values()):
            raise ValueError("quality thresholds must be finite values in [0, 1]")
        return value


@dataclass(frozen=True, slots=True)
class DecodedProposal:
    """One proposal retained before candidate classification."""

    tile_index: int
    feature_row: int
    feature_column: int
    local_xy_normalized: tuple[float, float]
    source_xy_normalized: tuple[float, float]
    source_box_normalized: tuple[float, float, float, float]
    proposal_score: float


def _calibrated_sigmoid(logits: Tensor, *, temperature: float, bias: float) -> Tensor:
    return torch.sigmoid(logits / temperature + bias)


def _iou(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def decode_and_suppress_proposals(
    output: HybridRawOutput,
    prepared: PreparedHybridInput,
    *,
    calibration: CalibrationConfig,
    policy: PostprocessingConfig,
    geometry_mode: str = "fixed_cell_center_min_radius",
) -> tuple[DecodedProposal, ...]:
    """Decode stride-4 maps and apply deterministic source-space NMS.

    ``fixed_cell_center_min_radius`` ignores the geometry heads entirely.
    ``learned_offset_radius_v1`` recovers the sub-cell centre through the same
    sigmoid parameterisation used by the training objective and reads
    axis-aligned radii from the log-radius head; the rotation head remains
    unsupervised and is never consumed.  Unknown modes fail closed.
    """

    if geometry_mode not in {"fixed_cell_center_min_radius", "learned_offset_radius_v1"}:
        raise ValueError(f"unsupported proposal geometry mode: {geometry_mode!r}")
    use_learned_geometry = geometry_mode == "learned_offset_radius_v1"

    tile_count = prepared.batch.tile_rgb.shape[0]
    output.validate(tile_count=tile_count, batch_size=1, candidate_count=0)
    center_logits = output.proposals.center_logits[:, 0]
    center_scores = _calibrated_sigmoid(
        center_logits,
        temperature=calibration.proposal_temperature,
        bias=calibration.proposal_bias,
    )
    roi_scores = torch.sigmoid(output.assessable_skin_roi_logits[:, 0])
    roi_allowed = roi_scores >= policy.assessable_skin_roi_score_threshold
    gated_center_scores = center_scores.masked_fill(~roi_allowed, -1.0)
    pooled = F.max_pool2d(
        gated_center_scores.unsqueeze(1),
        kernel_size=policy.local_maximum_kernel,
        stride=1,
        padding=policy.local_maximum_kernel // 2,
    )[:, 0]
    maxima = (
        roi_allowed
        & (center_scores >= policy.proposal_score_threshold)
        & (gated_center_scores == pooled)
    )
    feature_height, feature_width = center_scores.shape[-2:]

    candidates: list[DecodedProposal] = []
    for tile_index in range(tile_count):
        points = torch.nonzero(maxima[tile_index], as_tuple=False).tolist()
        points.sort(
            key=lambda point: (
                -float(center_scores[tile_index, point[0], point[1]]),
                point[0],
                point[1],
            )
        )
        tile_box = prepared.metadata.tiles[tile_index].source_box_normalized
        tile_width = tile_box[2] - tile_box[0]
        tile_height = tile_box[3] - tile_box[1]
        for row, column in points[: policy.max_proposals_per_tile]:
            if use_learned_geometry:
                # Matches the training parameterisation exactly: the offset
                # head is supervised through sigmoid toward the sub-cell
                # position in [0, 1) measured from the cell's left/top edge.
                offset = torch.sigmoid(output.proposals.center_offsets[tile_index, :, row, column])
                local_x = (column + float(offset[0])) / feature_width
                local_y = (row + float(offset[1])) / feature_height
            else:
                local_x = (column + 0.5) / feature_width
                local_y = (row + 0.5) / feature_height
            local_x = min(1.0, max(0.0, local_x))
            local_y = min(1.0, max(0.0, local_y))

            if use_learned_geometry:
                raw_log_radius = output.proposals.log_radii[tile_index, :, row, column]
                log_min = math.log(policy.min_radius_feature_px)
                log_max = math.log(policy.max_radius_feature_px)
                radii = torch.exp(raw_log_radius.clamp(min=log_min, max=log_max))
                radius_x = float(radii[0]) / feature_width
                radius_y = float(radii[1]) / feature_height
            else:
                radius_x = policy.min_radius_feature_px / feature_width
                radius_y = policy.min_radius_feature_px / feature_height
            half_width = radius_x
            half_height = radius_y
            source_x = tile_box[0] + local_x * tile_width
            source_y = tile_box[1] + local_y * tile_height
            source_half_width = half_width * tile_width
            source_half_height = half_height * tile_height
            source_box = (
                max(0.0, source_x - source_half_width),
                max(0.0, source_y - source_half_height),
                min(1.0, source_x + source_half_width),
                min(1.0, source_y + source_half_height),
            )
            if source_box[2] <= source_box[0] or source_box[3] <= source_box[1]:
                continue
            candidates.append(
                DecodedProposal(
                    tile_index=tile_index,
                    feature_row=row,
                    feature_column=column,
                    local_xy_normalized=(local_x, local_y),
                    source_xy_normalized=(source_x, source_y),
                    source_box_normalized=source_box,
                    proposal_score=float(center_scores[tile_index, row, column]),
                )
            )

    candidates.sort(
        key=lambda candidate: (
            -candidate.proposal_score,
            candidate.tile_index,
            candidate.feature_row,
            candidate.feature_column,
        )
    )
    retained: list[DecodedProposal] = []
    for candidate in candidates[: policy.max_pre_nms_proposals]:
        if all(
            _iou(candidate.source_box_normalized, prior.source_box_normalized)
            <= policy.nms_iou_threshold
            for prior in retained
        ):
            retained.append(candidate)
            if len(retained) >= policy.max_findings:
                break
    return tuple(retained)


def candidate_sites(
    proposals: tuple[DecodedProposal, ...],
    prepared: PreparedHybridInput,
    *,
    device: torch.device,
) -> CandidateSites:
    """Map retained proposals to canonical, source-derived sampling sites.

    A proposal may originate from an overlap edge.  Candidate classification
    always remaps its retained source point to the same most-centred covering
    tile used by supervised training, regardless of the proposal's origin.
    """

    if not proposals:
        return CandidateSites(
            tile_index=torch.empty((0,), dtype=torch.int64, device=device),
            xy_normalized=torch.empty((0, 2), dtype=torch.float32, device=device),
        )
    canonical = tuple(
        source_point_to_most_centered_tile(
            prepared.metadata,
            source_xy_normalized=item.source_xy_normalized,
        )
        for item in proposals
    )
    sites = CandidateSites(
        tile_index=torch.tensor(
            [tile_index for tile_index, _ in canonical],
            dtype=torch.int64,
            device=device,
        ),
        xy_normalized=torch.tensor(
            [local_xy for _, local_xy in canonical],
            dtype=torch.float32,
            device=device,
        ),
    )
    sites.validate(tile_count=prepared.batch.tile_rgb.shape[0])
    return sites


def image_abstention_reasons(
    output: HybridRawOutput,
    decoded: DecodedImage,
    *,
    calibration: CalibrationConfig,
    policy: AbstentionConfig,
    use_neural_ood: bool = True,
    use_neural_quality: bool = True,
) -> tuple[str, ...]:
    """Return stable ontology reasons for a whole-image abstention."""

    reasons: set[str] = set()
    if decoded.short_side_px < policy.minimum_short_side_px:
        reasons.add(UncertaintyReason.INSUFFICIENT_RESOLUTION.value)

    if use_neural_ood:
        ood_score = _calibrated_sigmoid(
            output.uncertainty.image_ood_score[0],
            temperature=calibration.image_ood_temperature,
            bias=calibration.image_ood_bias,
        )
        if float(ood_score) > policy.maximum_image_ood_score:
            reasons.add(UncertaintyReason.POSSIBLE_MIMIC.value)

    if use_neural_quality:
        quality_bias = output.uncertainty.image_quality_logits.new_tensor(calibration.quality_bias)
        quality_scores = torch.sigmoid(
            output.uncertainty.image_quality_logits[0] / calibration.quality_temperature
            + quality_bias
        )
        for index, reason_name in enumerate(UNCERTAINTY_REASON_ORDER):
            reason = UncertaintyReason(reason_name)
            if float(quality_scores[index]) > policy.quality_score_thresholds[reason]:
                reasons.add(reason.value)
    return tuple(name for name in UNCERTAINTY_REASON_ORDER if name in reasons)


def _support_masked_softmax(
    logits: Tensor,
    support_counts: tuple[int, ...],
    *,
    temperature: float,
    bias: Tensor | None = None,
) -> Tensor:
    """Normalize only over classes backed by actual supervised rows."""

    if logits.ndim != 2 or logits.shape[1] != len(support_counts):
        raise ValueError("class support does not match the runtime logit contract")
    supported = torch.tensor(
        [count > 0 for count in support_counts],
        dtype=torch.bool,
        device=logits.device,
    )
    if not bool(supported.any()):
        return torch.zeros_like(logits)
    values = logits / temperature
    if bias is not None:
        values = values + bias
    values = values.masked_fill(~supported.unsqueeze(0), -torch.inf)
    return torch.softmax(values, dim=1)


def _subtype_assignments(
    output: HybridRawOutput,
    state_index: Tensor,
    *,
    calibration: CalibrationConfig,
    policy: PostprocessingConfig,
    capabilities: ReleaseCapabilities,
    supervised_tasks: frozenset[str],
    class_support: ClassPositiveSupervisionCounts | None,
) -> dict[int, tuple[str, str]]:
    gated = gate_subtype_logits(output.candidates.subtypes, state_index)
    assignments: dict[int, tuple[str, str]] = {}
    groups = [
        (
            gated.post_inflammatory_candidate_index,
            gated.post_inflammatory,
            "post_inflammatory_type",
            POST_INFLAMMATORY_TYPE_ORDER,
        ),
        (
            gated.scar_candidate_index,
            gated.scar,
            "scar_type",
            SCAR_TYPE_ORDER,
        ),
        (
            gated.hard_negative_candidate_index,
            gated.hard_negative,
            "hard_negative_type",
            HARD_NEGATIVE_TYPE_ORDER,
        ),
    ]
    if capabilities.active_acne_subtyping:
        groups.insert(
            0,
            (
                gated.active_candidate_index,
                gated.active,
                "active_type",
                ACTIVE_TYPE_ORDER,
            ),
        )
    for indices, logits, field_name, value_order in groups:
        if field_name not in supervised_tasks:
            continue
        if not logits.shape[0]:
            continue
        support_counts = (
            (1,) * len(value_order)
            if class_support is None
            else class_support.counts_for_task(field_name)
        )
        if not any(support_counts):
            continue
        probabilities = _support_masked_softmax(
            logits,
            support_counts,
            temperature=calibration.subtype_temperature,
        )
        scores, choices = probabilities.max(dim=1)
        for row, candidate_index in enumerate(indices.tolist()):
            if float(scores[row]) >= policy.minimum_subtype_score:
                assignments[candidate_index] = (
                    field_name,
                    value_order[int(choices[row])],
                )
    return assignments


def map_candidate_evidence(
    output: HybridRawOutput,
    proposals: tuple[DecodedProposal, ...],
    *,
    image_sha256: str,
    calibration: CalibrationConfig,
    postprocessing: PostprocessingConfig,
    abstention: AbstentionConfig,
    capabilities: ReleaseCapabilities,
    supervised_tasks: frozenset[str] | None = None,
    class_support: ClassPositiveSupervisionCounts | None = None,
    use_candidate_variance: bool = True,
    use_deep_lesion: bool = True,
) -> list[dict[str, object]]:
    """Map candidate tensors into state-gated, JSON-compatible evidence."""

    candidate_count = len(proposals)
    output.validate(
        tile_count=output.proposals.center_logits.shape[0],
        batch_size=1,
        candidate_count=candidate_count,
    )
    if candidate_count == 0:
        return []

    supervised = (
        frozenset(
            {
                "active_type",
                "finding_state",
                "hard_negative_type",
                "post_inflammatory_type",
                "scar_type",
                "trusted_lesion_locations",
            }
        )
        if supervised_tasks is None
        else supervised_tasks
    )
    if "finding_state" not in supervised:
        return []
    state_bias = output.candidates.state_logits.new_tensor(calibration.state_bias)
    state_support = (
        (1,) * len(STATE_ORDER)
        if class_support is None
        else class_support.counts_for_task("finding_state")
    )
    if not any(state_support):
        return []
    state_scores = _support_masked_softmax(
        output.candidates.state_logits,
        state_support,
        temperature=calibration.state_temperature,
        bias=state_bias,
    )
    selected_scores, state_index = state_scores.max(dim=1)
    supported_state = torch.tensor(
        [count > 0 for count in state_support],
        dtype=torch.bool,
        device=state_index.device,
    )
    uncertain_index = STATE_ORDER.index(FindingState.UNCERTAIN.value)
    candidate_emittable = torch.ones(
        (candidate_count,),
        dtype=torch.bool,
        device=state_index.device,
    )
    uncertainty_by_candidate: dict[int, tuple[str, ...]] = {}
    for index in range(candidate_count):
        selected_state = int(state_index[index])
        reasons: list[str] = []
        variance_exceeded = use_candidate_variance and (
            float(output.uncertainty.candidate_log_variance[index, selected_state])
            > abstention.maximum_candidate_log_variance
        )
        if float(selected_scores[index]) < postprocessing.minimum_state_score or variance_exceeded:
            if bool(supported_state[uncertain_index]):
                state_index[index] = uncertain_index
            else:
                candidate_emittable[index] = False
            reasons.append(UncertaintyReason.AMBIGUOUS_MORPHOLOGY.value)
        uncertainty_by_candidate[index] = tuple(reasons)

    subtype_by_candidate = _subtype_assignments(
        output,
        state_index,
        calibration=calibration,
        policy=postprocessing,
        capabilities=capabilities,
        supervised_tasks=supervised,
        class_support=class_support,
    )
    emitted_state_scores = state_scores.gather(1, state_index[:, None]).squeeze(1)
    deep_probabilities = torch.softmax(
        output.candidates.attributes.deep_lesion_suspicion / calibration.deep_suspicion_temperature,
        dim=1,
    )
    deep_choice = deep_probabilities.argmax(dim=1)

    findings: list[dict[str, object]] = []
    for candidate_index, proposal in enumerate(proposals):
        if not bool(candidate_emittable[candidate_index]):
            continue
        state = FindingState(STATE_ORDER[int(state_index[candidate_index])])
        if state not in postprocessing.emit_states:
            continue
        model_score = proposal.proposal_score * float(emitted_state_scores[candidate_index])
        if model_score < postprocessing.minimum_finding_score:
            continue
        x_min, y_min, x_max, y_max = proposal.source_box_normalized
        finding: dict[str, object] = {
            "finding_id": f"finding-{image_sha256[:12]}-{candidate_index + 1:04d}",
            "state": state.value,
            "box": {
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
            },
            "model_score": model_score,
            "deep_lesion_suspicion": DeepLesionSuspicion.UNCERTAIN.value,
            "uncertainty_reasons": list(uncertainty_by_candidate[candidate_index]),
        }
        subtype = subtype_by_candidate.get(candidate_index)
        if subtype is not None:
            finding[subtype[0]] = subtype[1]
        if (
            use_deep_lesion
            and capabilities.visible_attribute_estimation
            and state
            in {
                FindingState.ACTIVE_ACNE,
                FindingState.RESOLVING_LESION,
            }
        ):
            finding["deep_lesion_suspicion"] = _DEEP_SUSPICION_ORDER[
                int(deep_choice[candidate_index])
            ]
        findings.append(finding)
    return findings
