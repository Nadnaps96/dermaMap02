from __future__ import annotations

from dataclasses import fields

import pytest
import torch

from dermamap_acnefusion.models import (
    STATE_ORDER,
    CandidateSites,
    ConvGlobalContextEncoder,
    HybridAcneFusion,
    HybridInputBatch,
    HybridModelConfig,
    TensorContractError,
)
from dermamap_acnefusion.models.contracts import (
    ACTIVE_TYPE_ORDER,
    HARD_NEGATIVE_TYPE_ORDER,
    POST_INFLAMMATORY_TYPE_ORDER,
    REGION_ORDER,
    SCAR_TYPE_ORDER,
    UNCERTAINTY_REASON_ORDER,
)


def _batch() -> HybridInputBatch:
    return HybridInputBatch(
        global_rgb=torch.rand(2, 3, 64, 64),
        global_valid_mask=torch.ones(2, 1, 64, 64, dtype=torch.bool),
        tile_rgb=torch.rand(3, 3, 64, 64),
        tile_valid_mask=torch.ones(3, 1, 64, 64, dtype=torch.bool),
        tile_source_index=torch.tensor([0, 0, 1], dtype=torch.int64),
        tile_boxes_normalized=torch.tensor(
            [
                [0.0, 0.0, 0.75, 0.75],
                [0.25, 0.25, 1.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
            dtype=torch.float32,
        ),
    )


def _model() -> HybridAcneFusion:
    return HybridAcneFusion(
        global_encoder=ConvGlobalContextEncoder(output_channels=32),
        config=HybridModelConfig(
            native_channels=(16, 24, 32),
            fusion_channels=24,
            candidate_hidden_channels=32,
            uncertainty_embedding_channels=12,
        ),
    )


def test_untrained_hybrid_raw_tensor_shapes_and_finite_values() -> None:
    torch.manual_seed(7)
    model = _model().eval()
    batch = _batch()
    candidates = CandidateSites(
        tile_index=torch.tensor([0, 1, 2, 2], dtype=torch.int64),
        xy_normalized=torch.tensor(
            [[0.5, 0.5], [0.25, 0.75], [0.2, 0.3], [0.8, 0.6]],
            dtype=torch.float32,
        ),
    )

    with torch.no_grad():
        output = model(batch, candidates)

    assert output.proposals.center_logits.shape == (3, 1, 16, 16)
    assert output.proposals.center_offsets.shape == (3, 2, 16, 16)
    assert output.proposals.log_radii.shape == (3, 2, 16, 16)
    assert output.proposals.rotation_vector.shape == (3, 2, 16, 16)
    assert output.proposals.annotation_unit_logits.shape == (3, 2, 16, 16)
    assert output.assessable_skin_roi_logits.shape == (3, 1, 16, 16)
    assert output.region_logits.shape == (3, len(REGION_ORDER), 16, 16)
    assert output.candidates.state_logits.shape == (4, len(STATE_ORDER))
    assert output.candidates.subtypes.active.shape == (4, len(ACTIVE_TYPE_ORDER))
    assert output.candidates.subtypes.post_inflammatory.shape == (
        4,
        len(POST_INFLAMMATORY_TYPE_ORDER),
    )
    assert output.candidates.subtypes.scar.shape == (4, len(SCAR_TYPE_ORDER))
    assert output.candidates.subtypes.hard_negative.shape == (
        4,
        len(HARD_NEGATIVE_TYPE_ORDER),
    )
    assert output.uncertainty.image_ood_score.shape == (2,)
    assert output.uncertainty.image_quality_logits.shape == (
        2,
        len(UNCERTAINTY_REASON_ORDER),
    )
    assert output.uncertainty.candidate_log_variance.shape == (4, len(STATE_ORDER))
    assert output.uncertainty.candidate_embeddings.shape == (4, 12)

    for tensor in (
        output.proposals.center_logits,
        output.assessable_skin_roi_logits,
        output.region_logits,
        output.candidates.state_logits,
        output.uncertainty.image_ood_score,
        output.uncertainty.candidate_log_variance,
    ):
        assert torch.isfinite(tensor).all()


def test_no_candidate_sites_produces_empty_not_random_candidate_outputs() -> None:
    model = _model().eval()
    with torch.no_grad():
        output = model(_batch())

    assert output.candidates.state_logits.shape == (0, len(STATE_ORDER))
    assert output.candidates.subtypes.active.shape == (0, len(ACTIVE_TYPE_ORDER))
    assert output.uncertainty.candidate_log_variance.shape == (0, len(STATE_ORDER))
    assert output.uncertainty.candidate_embeddings.shape == (0, 12)


def test_model_has_no_metric_depth_output_or_head() -> None:
    model = _model()
    module_and_parameter_names = [
        name.casefold() for name, _ in list(model.named_modules()) + list(model.named_parameters())
    ]
    forbidden = ("physical_depth", "depth_mm", "metric_depth")
    assert all(marker not in name for name in module_and_parameter_names for marker in forbidden)

    attribute_fields = {
        item.name
        for item in fields(
            __import__(
                "dermamap_acnefusion.models.contracts",
                fromlist=["AttributeLogits"],
            ).AttributeLogits
        )
    }
    assert "physical_depth_mm" not in attribute_fields
    assert "surface_elevation" in attribute_fields
    assert "deep_lesion_suspicion" in attribute_fields


def test_invalid_candidate_in_padding_is_rejected() -> None:
    batch = _batch()
    partial_valid = batch.tile_valid_mask.clone()
    partial_valid[0, :, :, 32:] = False
    partial_batch = HybridInputBatch(
        global_rgb=batch.global_rgb,
        global_valid_mask=batch.global_valid_mask,
        tile_rgb=batch.tile_rgb,
        tile_valid_mask=partial_valid,
        tile_source_index=batch.tile_source_index,
        tile_boxes_normalized=batch.tile_boxes_normalized,
    )
    candidates = CandidateSites(
        tile_index=torch.tensor([0], dtype=torch.int64),
        xy_normalized=torch.tensor([[0.9, 0.5]], dtype=torch.float32),
    )

    with pytest.raises(TensorContractError, match="outside valid tile"):
        _model()(partial_batch, candidates)


def test_input_rejects_out_of_range_srgb() -> None:
    batch = _batch()
    bad = HybridInputBatch(
        global_rgb=batch.global_rgb,
        global_valid_mask=batch.global_valid_mask,
        tile_rgb=batch.tile_rgb.clone(),
        tile_valid_mask=batch.tile_valid_mask,
        tile_source_index=batch.tile_source_index,
        tile_boxes_normalized=batch.tile_boxes_normalized,
    )
    bad.tile_rgb[0, 0, 0, 0] = 1.1
    with pytest.raises(TensorContractError, match=r"in \[0, 1\]"):
        bad.validate()
