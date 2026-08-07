"""Composable untrained global-to-native acne evidence architecture."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from dermamap_acnefusion.models.contracts import (
    CandidateSites,
    HybridInputBatch,
    HybridRawOutput,
)
from dermamap_acnefusion.models.encoders import (
    GlobalContextEncoder,
    NativeTileEncoder,
)
from dermamap_acnefusion.models.fusion import CrossScaleFusion
from dermamap_acnefusion.models.heads import (
    AssessableSkinROIHead,
    CandidateHeads,
    ProposalHead,
    RawUncertaintyHead,
    RegionHead,
    sample_candidate_features,
)


@dataclass(frozen=True, slots=True)
class HybridModelConfig:
    native_channels: tuple[int, int, int] = (48, 96, 192)
    fusion_channels: int = 96
    candidate_hidden_channels: int = 128
    uncertainty_embedding_channels: int = 32

    def __post_init__(self) -> None:
        if len(self.native_channels) != 3 or any(value <= 0 for value in self.native_channels):
            raise ValueError("native_channels must contain three positive integers")
        for name in (
            "fusion_channels",
            "candidate_hidden_channels",
            "uncertainty_embedding_channels",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


class HybridAcneFusion(nn.Module):
    """Raw research architecture with an injectable global encoder.

    Construction initializes random parameters.  This class does not download
    weights and its output is not a diagnosis, probability, severity grade or
    physical-depth measurement.
    """

    def __init__(
        self,
        *,
        global_encoder: GlobalContextEncoder,
        config: HybridModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or HybridModelConfig()
        self.global_encoder = global_encoder
        self.native_encoder = NativeTileEncoder(self.config.native_channels)
        self.fusion = CrossScaleFusion(
            local_channels=self.config.native_channels,
            global_channels=global_encoder.output_channels,
            output_channels=self.config.fusion_channels,
        )
        self.proposal_head = ProposalHead(self.config.fusion_channels)
        self.assessable_skin_roi_head = AssessableSkinROIHead(self.config.fusion_channels)
        self.region_head = RegionHead(self.config.fusion_channels)
        self.candidate_heads = CandidateHeads(
            self.config.fusion_channels,
            self.config.candidate_hidden_channels,
        )
        self.uncertainty_head = RawUncertaintyHead(
            global_channels=global_encoder.output_channels,
            candidate_channels=self.config.fusion_channels,
            embedding_channels=self.config.uncertainty_embedding_channels,
        )

    def forward(
        self,
        batch: HybridInputBatch,
        candidate_sites: CandidateSites | None = None,
    ) -> HybridRawOutput:
        batch.validate()
        global_features = self.global_encoder(
            batch.global_rgb,
            batch.global_valid_mask,
        )
        global_features.validate(batch_size=batch.global_rgb.shape[0])
        native = self.native_encoder(batch.tile_rgb, batch.tile_valid_mask)
        fused = self.fusion(
            native,
            global_features,
            batch.tile_source_index,
            batch.tile_boxes_normalized,
        )
        sites = candidate_sites or CandidateSites(
            tile_index=batch.tile_source_index.new_empty((0,)),
            xy_normalized=batch.tile_rgb.new_empty((0, 2)),
        )
        candidate_features = sample_candidate_features(
            fused.s4,
            fused.valid_s4,
            sites,
        )
        result = HybridRawOutput(
            proposals=self.proposal_head(fused.s4, fused.valid_s4),
            assessable_skin_roi_logits=self.assessable_skin_roi_head(
                fused.s4,
                fused.valid_s4,
            ),
            region_logits=self.region_head(fused.s4, fused.valid_s4),
            candidates=self.candidate_heads(candidate_features),
            uncertainty=self.uncertainty_head(
                global_features.pooled,
                candidate_features,
            ),
        )
        result.validate(
            tile_count=batch.tile_rgb.shape[0],
            batch_size=batch.global_rgb.shape[0],
            candidate_count=sites.tile_index.shape[0],
        )
        return result
