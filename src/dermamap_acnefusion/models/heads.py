"""Raw task heads for observable photographic evidence."""

from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F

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
    CandidateSites,
    ProposalMaps,
    RawUncertaintyEvidence,
    SubtypeLogits,
    TensorContractError,
)
from dermamap_acnefusion.models.encoders import _group_count


class _DenseTower(nn.Sequential):
    def __init__(self, channels: int) -> None:
        super().__init__(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(),
        )


class ProposalHead(nn.Module):
    """Raw stride-4 centre and ellipse parameter maps."""

    def __init__(self, input_channels: int) -> None:
        super().__init__()
        self.tower = _DenseTower(input_channels)
        self.center = nn.Conv2d(input_channels, 1, 1)
        self.offset = nn.Conv2d(input_channels, 2, 1)
        self.log_radii = nn.Conv2d(input_channels, 2, 1)
        self.rotation = nn.Conv2d(input_channels, 2, 1)
        self.annotation_unit = nn.Conv2d(input_channels, 2, 1)

    def forward(self, feature: Tensor, valid: Tensor) -> ProposalMaps:
        if valid.shape != (feature.shape[0], 1, feature.shape[2], feature.shape[3]):
            raise TensorContractError("proposal valid mask does not match feature map")
        masked = feature * valid.to(dtype=feature.dtype)
        hidden = self.tower(masked)
        return ProposalMaps(
            center_logits=self.center(hidden),
            center_offsets=self.offset(hidden),
            log_radii=self.log_radii(hidden),
            rotation_vector=self.rotation(hidden),
            annotation_unit_logits=self.annotation_unit(hidden),
        )


class AssessableSkinROIHead(nn.Module):
    """Dedicated stride-4 logits for the explicitly annotated search ROI.

    This head is independent from lesion proposals and from PI/scar region
    semantics.  A release may consume it only after positive and negative ROI
    supervision has been attested.
    """

    def __init__(self, input_channels: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            _DenseTower(input_channels),
            nn.Conv2d(input_channels, 1, 1),
        )

    def forward(self, feature: Tensor, valid: Tensor) -> Tensor:
        if valid.shape != (feature.shape[0], 1, feature.shape[2], feature.shape[3]):
            raise TensorContractError("ROI valid mask does not match feature map")
        return self.network(feature * valid.to(dtype=feature.dtype))


class RegionHead(nn.Module):
    """Independent raw dense logits for PI change, scar and confluent regions."""

    def __init__(self, input_channels: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            _DenseTower(input_channels),
            nn.Conv2d(input_channels, len(REGION_ORDER), 1),
        )

    def forward(self, feature: Tensor, valid: Tensor) -> Tensor:
        return self.network(feature * valid.to(dtype=feature.dtype))


def sample_candidate_features(
    feature: Tensor,
    valid: Tensor,
    sites: CandidateSites,
) -> Tensor:
    """Bilinearly sample stride-4 features at explicit candidate sites."""

    sites.validate(tile_count=feature.shape[0])
    if valid.shape != (feature.shape[0], 1, feature.shape[2], feature.shape[3]):
        raise TensorContractError("candidate valid mask does not match feature map")
    count = sites.tile_index.shape[0]
    if count == 0:
        return feature.new_empty((0, feature.shape[1]))
    selected = feature.index_select(0, sites.tile_index)
    grid = (sites.xy_normalized * 2 - 1).to(dtype=feature.dtype)[:, None, None, :]
    sampled = F.grid_sample(
        selected,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[:, :, 0, 0]
    sampled_valid = F.grid_sample(
        valid.index_select(0, sites.tile_index).to(dtype=feature.dtype),
        grid,
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    )[:, 0, 0, 0]
    if bool((sampled_valid < 0.5).any()):
        raise TensorContractError("candidate site falls outside valid tile content")
    return sampled


class StateHead(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, len(STATE_ORDER)),
        )

    def forward(self, candidates: Tensor) -> Tensor:
        return self.network(candidates)


class SubtypeHead(nn.Module):
    """Raw state-conditional subtype logits.

    Compatibility is enforced by ``gate_subtype_logits`` at assembly time.
    """

    def __init__(self, input_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_channels, hidden_channels),
            nn.SiLU(),
        )
        self.active = nn.Linear(hidden_channels, len(ACTIVE_TYPE_ORDER))
        self.post_inflammatory = nn.Linear(
            hidden_channels,
            len(POST_INFLAMMATORY_TYPE_ORDER),
        )
        self.scar = nn.Linear(hidden_channels, len(SCAR_TYPE_ORDER))
        self.hard_negative = nn.Linear(hidden_channels, len(HARD_NEGATIVE_TYPE_ORDER))

    def forward(self, candidates: Tensor) -> SubtypeLogits:
        hidden = self.shared(candidates)
        return SubtypeLogits(
            active=self.active(hidden),
            post_inflammatory=self.post_inflammatory(hidden),
            scar=self.scar(hidden),
            hard_negative=self.hard_negative(hidden),
        )


class AttributeHead(nn.Module):
    """Factorized visible-attribute logits; no physical-depth head exists."""

    def __init__(self, input_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_channels, hidden_channels),
            nn.SiLU(),
        )
        self.follicular_plug = nn.Linear(hidden_channels, 4)
        self.pus = nn.Linear(hidden_channels, 4)
        self.relative_inflammation = nn.Linear(hidden_channels, 6)
        self.relative_colour = nn.Linear(hidden_channels, 9)
        self.surface_elevation = nn.Linear(hidden_channels, 4)
        self.deep_lesion_suspicion = nn.Linear(hidden_channels, 3)
        self.extent = nn.Linear(hidden_channels, 3)
        self.visibility = nn.Linear(hidden_channels, 4)
        self.occlusion = nn.Linear(hidden_channels, 2)

    def forward(self, candidates: Tensor) -> AttributeLogits:
        hidden = self.shared(candidates)
        return AttributeLogits(
            follicular_plug=self.follicular_plug(hidden),
            pus=self.pus(hidden),
            relative_inflammation=self.relative_inflammation(hidden),
            relative_colour=self.relative_colour(hidden),
            surface_elevation=self.surface_elevation(hidden),
            deep_lesion_suspicion=self.deep_lesion_suspicion(hidden),
            extent=self.extent(hidden),
            visibility=self.visibility(hidden),
            occlusion_raw=self.occlusion(hidden),
        )


class CandidateHeads(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.state = StateHead(input_channels, hidden_channels)
        self.subtype = SubtypeHead(input_channels, hidden_channels)
        self.attribute = AttributeHead(input_channels, hidden_channels)

    def forward(self, candidates: Tensor) -> CandidateHeadOutput:
        return CandidateHeadOutput(
            state_logits=self.state(candidates),
            subtypes=self.subtype(candidates),
            attributes=self.attribute(candidates),
        )


class RawUncertaintyHead(nn.Module):
    """Emit uncalibrated evidence for later validation-fitted policies."""

    def __init__(
        self,
        *,
        global_channels: int,
        candidate_channels: int,
        embedding_channels: int = 32,
    ) -> None:
        super().__init__()
        if embedding_channels <= 0:
            raise ValueError("embedding_channels must be positive")
        self.image_ood = nn.Linear(global_channels, 1)
        self.image_quality = nn.Linear(
            global_channels,
            len(UNCERTAINTY_REASON_ORDER),
        )
        self.candidate_log_variance = nn.Linear(candidate_channels, len(STATE_ORDER))
        self.candidate_embedding = nn.Linear(candidate_channels, embedding_channels)

    def forward(
        self,
        pooled_global: Tensor,
        candidates: Tensor,
    ) -> RawUncertaintyEvidence:
        return RawUncertaintyEvidence(
            image_ood_score=self.image_ood(pooled_global).squeeze(1),
            image_quality_logits=self.image_quality(pooled_global),
            candidate_log_variance=self.candidate_log_variance(candidates),
            candidate_embeddings=self.candidate_embedding(candidates),
        )
