from __future__ import annotations

import math
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from torch import nn

from dermamap_acnefusion.contracts.ontology import FindingState, UncertaintyReason
from dermamap_acnefusion.inference.checkpoint_engine import (
    CheckpointInferenceEngine,
    RuntimeSignalPolicy,
)
from dermamap_acnefusion.inference.class_support import (
    ClassPositiveSupervisionCounts,
)
from dermamap_acnefusion.inference.intake import DecodedImage
from dermamap_acnefusion.inference.postprocessing import (
    AbstentionConfig,
    CalibrationConfig,
    DecodedProposal,
    PostprocessingConfig,
    decode_and_suppress_proposals,
    map_candidate_evidence,
)
from dermamap_acnefusion.inference.preprocessing import (
    CANDIDATE_SAMPLING_MODE,
    PreprocessingConfig,
    prepare_hybrid_input,
)
from dermamap_acnefusion.inference.schemas import FindingEvidence
from dermamap_acnefusion.models.contracts import (
    ACTIVE_TYPE_ORDER,
    HARD_NEGATIVE_TYPE_ORDER,
    POST_INFLAMMATORY_TYPE_ORDER,
    REGION_ORDER,
    SCAR_TYPE_ORDER,
    STATE_ORDER,
    UNCERTAINTY_REASON_ORDER,
    AttributeLogits,
    CandidateHeadOutput,
    HybridRawOutput,
    ProposalMaps,
    RawUncertaintyEvidence,
    SubtypeLogits,
)
from dermamap_acnefusion.releases.runtime import EngineEvidence
from dermamap_acnefusion.releases.schema import ReleaseCapabilities


def _decoded(width: int = 120, height: int = 80) -> DecodedImage:
    rgb = np.full((height, width, 3), (117, 83, 62), dtype=np.uint8)
    rgb.setflags(write=False)
    return DecodedImage(
        rgb=rgb,
        encoded_sha256="a" * 64,
        encoded_bytes=100,
        detected_format="png",
        detected_media_type="image/png",
        original_width_px=width,
        original_height_px=height,
        oriented_width_px=width,
        oriented_height_px=height,
        original_mode="RGB",
        exif_orientation_applied=False,
        source_had_alpha=False,
        source_had_icc_profile=False,
        warnings=(),
    )


def _preprocessing() -> PreprocessingConfig:
    return PreprocessingConfig(
        schema_version="dermamap.hybrid-preprocessing.v1",
        global_side_px=64,
        tile_side_px=64,
        tile_overlap_px=16,
        max_tiles=32,
    )


def _calibration() -> CalibrationConfig:
    return CalibrationConfig(
        schema_version="dermamap.hybrid-calibration.v1",
        proposal_temperature=1.0,
        proposal_bias=0.0,
        state_temperature=1.0,
        state_bias=(0.0,) * len(STATE_ORDER),
        subtype_temperature=1.0,
        deep_suspicion_temperature=1.0,
        image_ood_temperature=1.0,
        image_ood_bias=0.0,
        quality_temperature=1.0,
        quality_bias=(0.0,) * len(UNCERTAINTY_REASON_ORDER),
    )


def _postprocessing() -> PostprocessingConfig:
    return PostprocessingConfig(
        schema_version="dermamap.hybrid-postprocessing.v2",
        assessable_skin_roi_score_threshold=0.5,
        proposal_score_threshold=0.5,
        local_maximum_kernel=1,
        min_radius_feature_px=1.0,
        max_radius_feature_px=8.0,
        max_proposals_per_tile=16,
        max_pre_nms_proposals=32,
        nms_iou_threshold=0.3,
        max_findings=16,
        minimum_state_score=0.5,
        minimum_subtype_score=0.5,
        minimum_finding_score=0.1,
        emit_states=tuple(FindingState),
    )


def _abstention() -> AbstentionConfig:
    return AbstentionConfig(
        schema_version="dermamap.hybrid-abstention.v1",
        minimum_short_side_px=32,
        maximum_image_ood_score=0.9,
        quality_score_thresholds={reason: 0.9 for reason in UncertaintyReason},
        maximum_candidate_log_variance=1.0,
    )


def _raw_output(
    *,
    tile_count: int,
    candidate_count: int,
    proposal_points: tuple[tuple[int, int, int, float], ...] = (),
    roi_default_logit: float = 20.0,
    roi_points: tuple[tuple[int, int, int, float], ...] = (),
    active_candidates: bool = False,
    quality_failure: bool = False,
) -> HybridRawOutput:
    feature_side = 16
    center = torch.full((tile_count, 1, feature_side, feature_side), -20.0)
    roi = torch.full(
        (tile_count, 1, feature_side, feature_side),
        roi_default_logit,
    )
    log_radii = torch.zeros((tile_count, 2, feature_side, feature_side))
    for tile, row, column, logit in proposal_points:
        center[tile, 0, row, column] = logit
        log_radii[tile, :, row, column] = math.log(4.0)
    for tile, row, column, logit in roi_points:
        roi[tile, 0, row, column] = logit

    state_logits = torch.zeros((candidate_count, len(STATE_ORDER)))
    active_logits = torch.zeros((candidate_count, len(ACTIVE_TYPE_ORDER)))
    deep_logits = torch.zeros((candidate_count, 3))
    if active_candidates and candidate_count:
        state_logits[:, STATE_ORDER.index("active_acne")] = 12.0
        active_logits[:, ACTIVE_TYPE_ORDER.index("pustule")] = 12.0
        deep_logits[:, 0] = 12.0
    quality_logits = torch.full((1, len(UNCERTAINTY_REASON_ORDER)), -20.0)
    if quality_failure:
        quality_logits[0, UNCERTAINTY_REASON_ORDER.index("out_of_focus")] = 20.0

    return HybridRawOutput(
        proposals=ProposalMaps(
            center_logits=center,
            center_offsets=torch.zeros((tile_count, 2, feature_side, feature_side)),
            log_radii=log_radii,
            rotation_vector=torch.zeros((tile_count, 2, feature_side, feature_side)),
            annotation_unit_logits=torch.zeros((tile_count, 2, feature_side, feature_side)),
        ),
        assessable_skin_roi_logits=roi,
        region_logits=torch.zeros((tile_count, len(REGION_ORDER), feature_side, feature_side)),
        candidates=CandidateHeadOutput(
            state_logits=state_logits,
            subtypes=SubtypeLogits(
                active=active_logits,
                post_inflammatory=torch.zeros((candidate_count, len(POST_INFLAMMATORY_TYPE_ORDER))),
                scar=torch.zeros((candidate_count, len(SCAR_TYPE_ORDER))),
                hard_negative=torch.zeros((candidate_count, len(HARD_NEGATIVE_TYPE_ORDER))),
            ),
            attributes=AttributeLogits(
                follicular_plug=torch.zeros((candidate_count, 4)),
                pus=torch.zeros((candidate_count, 4)),
                relative_inflammation=torch.zeros((candidate_count, 6)),
                relative_colour=torch.zeros((candidate_count, 9)),
                surface_elevation=torch.zeros((candidate_count, 4)),
                deep_lesion_suspicion=deep_logits,
                extent=torch.zeros((candidate_count, 3)),
                visibility=torch.zeros((candidate_count, 4)),
                occlusion_raw=torch.zeros((candidate_count, 2)),
            ),
        ),
        uncertainty=RawUncertaintyEvidence(
            image_ood_score=torch.tensor([-20.0]),
            image_quality_logits=quality_logits,
            candidate_log_variance=torch.zeros((candidate_count, len(STATE_ORDER))),
            candidate_embeddings=torch.zeros((candidate_count, 4)),
        ),
    )


def _encoded_png(width: int = 64, height: int = 64) -> bytes:
    image = Image.new("RGB", (width, height), (117, 83, 62))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_preprocessing_is_deterministic_and_covers_complete_source() -> None:
    first = prepare_hybrid_input(_decoded(), _preprocessing())
    second = prepare_hybrid_input(_decoded(), _preprocessing())

    assert torch.equal(first.batch.global_rgb, second.batch.global_rgb)
    assert torch.equal(first.batch.tile_rgb, second.batch.tile_rgb)
    assert first.metadata == second.metadata
    assert first.batch.tile_rgb.shape == (6, 3, 64, 64)
    assert first.metadata.tiles[0].source_box_normalized[:2] == (0.0, 0.0)
    assert first.metadata.tiles[-1].source_box_normalized[2:] == (1.0, 1.0)
    assert all(first.batch.tile_valid_mask.flatten())


def test_decoder_deterministically_suppresses_overlapping_candidates() -> None:
    prepared = prepare_hybrid_input(_decoded(64, 64), _preprocessing())
    output = _raw_output(
        tile_count=1,
        candidate_count=0,
        proposal_points=((0, 4, 4, 10.0), (0, 4, 5, 9.0)),
    )

    proposals = decode_and_suppress_proposals(
        output,
        prepared,
        calibration=_calibration(),
        policy=_postprocessing(),
    )

    assert len(proposals) == 1
    assert proposals[0].feature_column == 4
    assert 0.0 <= proposals[0].proposal_score <= 1.0


def test_decoder_rejects_high_proposal_outside_supervised_roi_before_nms() -> None:
    prepared = prepare_hybrid_input(_decoded(64, 64), _preprocessing())
    output = _raw_output(
        tile_count=1,
        candidate_count=0,
        proposal_points=((0, 4, 4, 12.0), (0, 10, 10, 11.0)),
        roi_default_logit=-20.0,
        roi_points=((0, 10, 10, 20.0),),
    )

    proposals = decode_and_suppress_proposals(
        output,
        prepared,
        calibration=_calibration(),
        policy=_postprocessing(),
    )

    assert [(item.feature_row, item.feature_column) for item in proposals] == [(10, 10)]


def test_roi_threshold_edge_is_inclusive_and_receipt_frozen() -> None:
    prepared = prepare_hybrid_input(_decoded(64, 64), _preprocessing())
    output = _raw_output(
        tile_count=1,
        candidate_count=0,
        proposal_points=((0, 3, 3, 12.0),),
        roi_default_logit=-20.0,
        roi_points=((0, 3, 3, 0.0),),
    )

    proposals = decode_and_suppress_proposals(
        output,
        prepared,
        calibration=_calibration(),
        policy=_postprocessing(),
    )

    assert len(proposals) == 1


def test_state_gating_emits_only_compatible_active_subtype() -> None:
    output = _raw_output(
        tile_count=1,
        candidate_count=1,
        active_candidates=True,
    )
    proposal = DecodedProposal(
        tile_index=0,
        feature_row=4,
        feature_column=4,
        local_xy_normalized=(0.3, 0.3),
        source_xy_normalized=(0.3, 0.3),
        source_box_normalized=(0.2, 0.2, 0.4, 0.4),
        proposal_score=0.9,
    )

    findings = map_candidate_evidence(
        output,
        (proposal,),
        image_sha256="b" * 64,
        calibration=_calibration(),
        postprocessing=_postprocessing(),
        abstention=_abstention(),
        capabilities=ReleaseCapabilities(
            lesion_localization=True,
            lesion_state_classification=True,
            active_acne_subtyping=True,
            visible_attribute_estimation=True,
            quality_abstention=True,
        ),
    )

    assert len(findings) == 1
    assert findings[0]["state"] == "active_acne"
    assert findings[0]["active_type"] == "pustule"
    assert "scar_type" not in findings[0]
    assert findings[0]["deep_lesion_suspicion"] == "yes"
    assert 0.0 <= float(findings[0]["model_score"]) <= 1.0


def test_high_state_variance_changes_candidate_to_untyped_uncertain() -> None:
    output = _raw_output(
        tile_count=1,
        candidate_count=1,
        active_candidates=True,
    )
    active_index = STATE_ORDER.index("active_acne")
    output.uncertainty.candidate_log_variance[0, active_index] = 2.0
    proposal = DecodedProposal(
        tile_index=0,
        feature_row=4,
        feature_column=4,
        local_xy_normalized=(0.3, 0.3),
        source_xy_normalized=(0.3, 0.3),
        source_box_normalized=(0.2, 0.2, 0.4, 0.4),
        proposal_score=0.9,
    )
    permissive_display = _postprocessing().model_copy(update={"minimum_finding_score": 0.0})

    findings = map_candidate_evidence(
        output,
        (proposal,),
        image_sha256="b" * 64,
        calibration=_calibration(),
        postprocessing=permissive_display,
        abstention=_abstention(),
        capabilities=ReleaseCapabilities(
            lesion_localization=True,
            lesion_state_classification=True,
            active_acne_subtyping=True,
            quality_abstention=True,
        ),
    )

    assert findings[0]["state"] == "uncertain"
    assert "active_type" not in findings[0]
    assert findings[0]["uncertainty_reasons"] == ["ambiguous_morphology"]


class _ControlledHybrid(nn.Module):
    def __init__(self, *, unsafe_unsupervised_heads: bool = False) -> None:
        super().__init__()
        self.unsafe_unsupervised_heads = unsafe_unsupervised_heads

    def forward(self, batch: object, sites: object = None) -> HybridRawOutput:
        tile_count = batch.tile_rgb.shape[0]  # type: ignore[attr-defined]
        candidate_count = 0 if sites is None else sites.tile_index.shape[0]  # type: ignore[union-attr]
        output = _raw_output(
            tile_count=tile_count,
            candidate_count=candidate_count,
            proposal_points=((0, 4, 4, 10.0),),
            active_candidates=candidate_count > 0,
        )
        if self.unsafe_unsupervised_heads:
            output.proposals.center_offsets.fill_(100.0)
            output.proposals.log_radii.fill_(100.0)
            output.proposals.rotation_vector.fill_(-100.0)
            output.uncertainty.image_ood_score.fill_(100.0)
            output.uncertainty.image_quality_logits.fill_(100.0)
            output.uncertainty.candidate_log_variance.fill_(100.0)
            output.candidates.attributes.deep_lesion_suspicion.fill_(-100.0)
            if candidate_count:
                output.candidates.attributes.deep_lesion_suspicion[:, 0] = 100.0
        return output


def _class_support(
    supervised_tasks: tuple[str, ...],
) -> ClassPositiveSupervisionCounts:
    payload = ClassPositiveSupervisionCounts.zeros().model_dump(mode="json")
    if "finding_state" in supervised_tasks:
        payload["finding_state"]["active_acne"] = 10
        payload["finding_state"]["uncertain"] = 10
    if "active_type" in supervised_tasks:
        payload["active_type"]["pustule"] = 10
    return ClassPositiveSupervisionCounts.model_validate(payload)


def _engine(
    model: nn.Module,
    *,
    supervised_tasks: tuple[str, ...] = (
        "active_type",
        "assessable_skin_roi",
        "finding_state",
        "trusted_lesion_locations",
    ),
) -> CheckpointInferenceEngine:
    return CheckpointInferenceEngine(
        receipt_sha256="c" * 64,
        model=model,
        preprocessing=_preprocessing(),
        postprocessing=_postprocessing(),
        calibration=_calibration(),
        abstention=_abstention(),
        capabilities=ReleaseCapabilities(
            lesion_localization=True,
            lesion_state_classification=True,
            active_acne_subtyping=True,
            visible_attribute_estimation=False,
            quality_abstention=True,
        ),
        runtime_signal_policy=RuntimeSignalPolicy(
            schema_version="dermamap.runtime-signal-policy.v3",
            supervised_tasks=supervised_tasks,
            proposal_geometry_mode="fixed_cell_center_min_radius",
            candidate_sampling_mode=CANDIDATE_SAMPLING_MODE,
            assessable_skin_roi_mode="supervised_stride4_cell_center_threshold",
            assessable_skin_roi_target_geometry="source_mask_cell_center_nearest_binary",
            assessable_skin_roi_loss="masked_binary_cross_entropy_with_logits",
            assessable_skin_roi_positive_supervision_count=10,
            assessable_skin_roi_negative_supervision_count=10,
            class_positive_supervision_counts=_class_support(supervised_tasks),
            image_uncertainty_mode="deterministic_resolution_only",
            candidate_variance_mode="disabled",
            deep_lesion_mode="disabled",
            region_mapping_mode="disabled",
        ),
        max_encoded_bytes=1_000_000,
    )


def test_two_pass_engine_emits_controlled_evidence_and_never_depth() -> None:
    result = _engine(_ControlledHybrid()).analyze(_encoded_png())
    envelope = EngineEvidence.model_validate(result)

    assert envelope.abstained is False
    findings = envelope.findings
    assert isinstance(findings, list) and len(findings) == 1
    public_finding = FindingEvidence.model_validate(findings[0])
    assert public_finding.state is FindingState.ACTIVE_ACNE
    assert public_finding.active_type is not None
    assert public_finding.physical_depth_mm is None


def test_all_unsupervised_heads_are_inert_in_safe_runtime_policy() -> None:
    baseline = _engine(_ControlledHybrid()).analyze(_encoded_png())
    adversarial = _engine(_ControlledHybrid(unsafe_unsupervised_heads=True)).analyze(_encoded_png())

    assert adversarial == baseline
    assert adversarial["abstained"] is False
    assert adversarial["findings"][0]["deep_lesion_suspicion"] == "uncertain"


def test_subtype_head_is_silent_without_actual_task_supervision() -> None:
    result = _engine(
        _ControlledHybrid(),
        supervised_tasks=(
            "assessable_skin_roi",
            "finding_state",
            "trusted_lesion_locations",
        ),
    ).analyze(_encoded_png())

    assert result["abstained"] is False
    assert "active_type" not in result["findings"][0]
