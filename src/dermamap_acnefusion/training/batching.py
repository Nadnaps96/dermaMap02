"""Deterministic native-tile batching and source-aware target construction."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from dermamap_acnefusion.contracts import (
    AnnotationScope,
    FindingState,
    ImageAnnotationV2,
)
from dermamap_acnefusion.data import GovernedSample
from dermamap_acnefusion.inference.intake import DecodedImage
from dermamap_acnefusion.inference.preprocessing import (
    PreparedHybridInput,
    PreprocessingConfig,
    prepare_hybrid_input,
    source_point_to_most_centered_tile,
)
from dermamap_acnefusion.models import (
    ACTIVE_TYPE_ORDER,
    HARD_NEGATIVE_TYPE_ORDER,
    POST_INFLAMMATORY_TYPE_ORDER,
    SCAR_TYPE_ORDER,
    STATE_ORDER,
    CandidateSites,
)
from dermamap_acnefusion.training.center_targets import (
    ProposalGeometryTargets,
    build_proposal_geometry_targets,
)
from dermamap_acnefusion.training.supervision import (
    CategoricalObservation,
    CategoricalTargets,
    DenseBinaryObservation,
    DenseBinaryTargets,
    SupervisionScope,
    build_categorical_targets,
    build_dense_binary_targets,
)


@dataclass(frozen=True, slots=True)
class PreparedTrainingSample:
    dataset_id: str
    asset_id: str
    patient_group_id: str
    prepared_input: PreparedHybridInput
    candidate_sites: CandidateSites
    assessable_skin_roi: DenseBinaryTargets
    proposal: DenseBinaryTargets
    categorical: dict[str, CategoricalTargets]
    proposal_geometry: ProposalGeometryTargets | None = None

    @property
    def supervised_entries(self) -> int:
        return (
            int(self.assessable_skin_roi.valid.sum())
            + int(self.proposal.valid.sum())
            + sum(int(target.valid.sum()) for target in self.categorical.values())
        )

    @property
    def batch(self):
        """Expose the shared inference batch without duplicating preprocessing."""

        return self.prepared_input.batch


def _scope_value(scope: AnnotationScope) -> SupervisionScope:
    return {
        AnnotationScope.EXHAUSTIVE: SupervisionScope.EXHAUSTIVE,
        AnnotationScope.PARTIAL: SupervisionScope.PARTIAL,
        AnnotationScope.NOT_ASSESSABLE: SupervisionScope.NOT_ASSESSABLE,
    }[scope]


def prepare_training_input(
    decoded: DecodedImage,
    *,
    global_side_px: int,
    tile_side_px: int,
    tile_overlap_px: int,
    max_tiles: int,
    illumination_normalisation: str = "none",
) -> PreparedHybridInput:
    """Use the exact receipt-bound inference transform during training."""

    return prepare_hybrid_input(
        decoded,
        PreprocessingConfig(
            schema_version="dermamap.hybrid-preprocessing.v1",
            illumination_normalisation=illumination_normalisation,
            global_side_px=global_side_px,
            tile_side_px=tile_side_px,
            tile_overlap_px=tile_overlap_px,
            max_tiles=max_tiles,
        ),
    )


def source_point_to_candidate_site(
    prepared: PreparedHybridInput,
    *,
    x_px: float,
    y_px: float,
) -> tuple[int, tuple[float, float]]:
    """Map one original-pixel point through the shared runtime tile geometry."""

    source_x = x_px / prepared.metadata.source_width_px
    source_y = y_px / prepared.metadata.source_height_px
    return source_point_to_most_centered_tile(
        prepared.metadata,
        source_xy_normalized=(source_x, source_y),
    )


def _all_candidate_sites_for_source_point(
    prepared: PreparedHybridInput,
    *,
    x_px: float,
    y_px: float,
) -> tuple[tuple[int, tuple[float, float]], ...]:
    """Map a lesion into every overlapping tile to avoid false-negative duplicates."""

    source_x = x_px / prepared.metadata.source_width_px
    source_y = y_px / prepared.metadata.source_height_px
    sites: list[tuple[int, tuple[float, float]]] = []
    for tile in prepared.metadata.tiles:
        x0, y0, x1, y1 = tile.source_box_normalized
        if x0 <= source_x < x1 and y0 <= source_y < y1:
            sites.append(
                (
                    tile.tile_index,
                    (
                        (source_x - x0) / (x1 - x0),
                        (source_y - y0) / (y1 - y0),
                    ),
                )
            )
    if not sites:
        raise ValueError("annotation centre is not covered by the deterministic tile plan")
    return tuple(sites)


def _assessable_skin_cells(
    annotation: ImageAnnotationV2,
    prepared: PreparedHybridInput,
    *,
    tile_side: int,
) -> Tensor:
    output_side = tile_side // 4
    tile_count = len(prepared.metadata.tiles)
    eligible = torch.zeros((tile_count, 1, output_side, output_side), dtype=torch.bool)
    assessable = annotation.label_scope.assessable_skin_mask
    if assessable is None:
        return eligible
    for tile_index, tile in enumerate(prepared.metadata.tiles):
        x0, y0, x1, y1 = tile.source_box_normalized
        for y in range(output_side):
            source_y = y0 + ((y + 0.5) / output_side) * (y1 - y0)
            source_y_index = min(
                annotation.image_height_px - 1,
                max(0, math.floor(source_y * annotation.image_height_px)),
            )
            for x in range(output_side):
                source_x = x0 + ((x + 0.5) / output_side) * (x1 - x0)
                source_x_index = min(
                    annotation.image_width_px - 1,
                    max(0, math.floor(source_x * annotation.image_width_px)),
                )
                flat_index = source_y_index * annotation.image_width_px + source_x_index
                eligible[tile_index, 0, y, x] = assessable.contains_index(flat_index)
    return eligible


def build_assessable_skin_roi_targets(
    annotation: ImageAnnotationV2,
    prepared: PreparedHybridInput,
    *,
    tile_side: int,
    task_available: bool,
) -> DenseBinaryTargets:
    """Rasterize the explicit source ROI through the runtime tile geometry.

    Cell-centre nearest-binary sampling is deliberate and receipt-bound.  The
    mask is never treated as available merely because an annotation record
    happens to contain it.  Outside-mask cells become negatives only when the
    source explicitly declares this task and the image label scope is
    exhaustive; partial-scope outside cells remain unobserved.
    """

    shape = (
        len(prepared.metadata.tiles),
        1,
        tile_side // 4,
        tile_side // 4,
    )
    positive = torch.zeros(shape, dtype=torch.bool)
    explicit_negative = torch.zeros_like(positive)
    eligible = torch.zeros_like(positive)
    scope = _scope_value(annotation.label_scope.scope)
    if (
        task_available
        and annotation.label_scope.assessable_skin_mask is not None
        and scope is not SupervisionScope.NOT_ASSESSABLE
    ):
        positive = _assessable_skin_cells(
            annotation,
            prepared,
            tile_side=tile_side,
        )
        if scope is SupervisionScope.EXHAUSTIVE:
            eligible.fill_(True)
            explicit_negative = ~positive
        else:
            eligible = positive.clone()

    return build_dense_binary_targets(
        DenseBinaryObservation(
            positive=positive,
            explicit_negative=explicit_negative,
            eligible=eligible,
            scope=torch.full((shape[0],), int(scope), dtype=torch.int64),
            task_available=torch.full(
                (shape[0], 1),
                task_available,
                dtype=torch.bool,
            ),
        )
    )


def _categorical_target(
    *,
    raw_target: list[int],
    present: list[bool],
    scope: SupervisionScope,
    task_available: bool,
) -> CategoricalTargets:
    count = len(raw_target)
    return build_categorical_targets(
        CategoricalObservation(
            target=torch.tensor(raw_target, dtype=torch.int64),
            label_present=torch.tensor(
                [item and task_available for item in present],
                dtype=torch.bool,
            ),
            scope=torch.full((count,), int(scope), dtype=torch.int64),
            task_available=torch.full((count,), task_available, dtype=torch.bool),
        )
    )


def prepare_training_sample(
    sample: GovernedSample,
    *,
    global_side_px: int,
    tile_side_px: int,
    tile_overlap_px: int,
    max_tiles: int,
    illumination_normalisation: str = "none",
    build_geometry_targets: bool = False,
) -> PreparedTrainingSample:
    """Convert one governed image and annotation into model inputs and masks."""

    prepared_input = prepare_training_input(
        sample.decoded,
        global_side_px=global_side_px,
        tile_side_px=tile_side_px,
        tile_overlap_px=tile_overlap_px,
        max_tiles=max_tiles,
        illumination_normalisation=illumination_normalisation,
    )
    tile_count = len(prepared_input.metadata.tiles)

    annotation = sample.annotation
    scope = _scope_value(annotation.label_scope.scope)
    finding_tiles: list[int] = []
    finding_coordinates: list[tuple[float, float]] = []
    for finding in annotation.findings:
        tile_index, coordinates = source_point_to_candidate_site(
            prepared_input,
            x_px=finding.center.x_px,
            y_px=finding.center.y_px,
        )
        finding_tiles.append(tile_index)
        finding_coordinates.append(coordinates)
    candidate_sites = CandidateSites(
        tile_index=torch.tensor(finding_tiles, dtype=torch.int64),
        xy_normalized=torch.tensor(finding_coordinates, dtype=torch.float32).reshape(-1, 2),
    )
    candidate_sites.validate(tile_count=tile_count)

    output_side = tile_side_px // 4
    positive = torch.zeros((tile_count, 1, output_side, output_side), dtype=torch.bool)
    explicit_negative = torch.zeros_like(positive)
    proposal_available = "trusted_lesion_locations" in sample.annotation_scopes
    if proposal_available:
        for finding in annotation.findings:
            for tile_index, coordinates in _all_candidate_sites_for_source_point(
                prepared_input,
                x_px=finding.center.x_px,
                y_px=finding.center.y_px,
            ):
                x = min(output_side - 1, max(0, math.floor(coordinates[0] * output_side)))
                y = min(output_side - 1, max(0, math.floor(coordinates[1] * output_side)))
                if finding.state is FindingState.MIMIC_OR_NONACNE:
                    explicit_negative[tile_index, 0, y, x] = True
                else:
                    positive[tile_index, 0, y, x] = True
        # A positive finding wins if stride-4 quantisation merges it with a
        # nearby hard negative; contradictory supervision is never emitted.
        explicit_negative &= ~positive
    proposal = build_dense_binary_targets(
        DenseBinaryObservation(
            positive=positive,
            explicit_negative=explicit_negative,
            # A contract-valid mimic may be explicitly annotated inside a
            # compatible ignore region outside assessable skin.  Only its
            # exact quantised cell is eligible; the surrounding ignore region
            # remains unobserved for proposal training.
            eligible=(
                _assessable_skin_cells(
                    annotation,
                    prepared_input,
                    tile_side=tile_side_px,
                )
                | explicit_negative
            ),
            scope=torch.full((tile_count,), int(scope), dtype=torch.int64),
            task_available=torch.full(
                (tile_count, 1),
                proposal_available,
                dtype=torch.bool,
            ),
        )
    )
    assessable_skin_roi = build_assessable_skin_roi_targets(
        annotation,
        prepared_input,
        tile_side=tile_side_px,
        task_available="assessable_skin_roi" in sample.annotation_scopes,
    )

    states = [STATE_ORDER.index(finding.state.value) for finding in annotation.findings]
    active_targets = [
        -1 if finding.active_type is None else ACTIVE_TYPE_ORDER.index(finding.active_type.value)
        for finding in annotation.findings
    ]
    post_targets = [
        -1
        if finding.post_inflammatory_type is None
        else POST_INFLAMMATORY_TYPE_ORDER.index(finding.post_inflammatory_type.value)
        for finding in annotation.findings
    ]
    scar_targets = [
        -1 if finding.scar_type is None else SCAR_TYPE_ORDER.index(finding.scar_type.value)
        for finding in annotation.findings
    ]
    negative_targets = [
        -1
        if finding.hard_negative_type is None
        else HARD_NEGATIVE_TYPE_ORDER.index(finding.hard_negative_type.value)
        for finding in annotation.findings
    ]
    scopes = sample.annotation_scopes
    categorical = {
        "finding_state": _categorical_target(
            raw_target=states,
            present=[True] * len(states),
            scope=scope,
            task_available="finding_state" in scopes,
        ),
        "active_type": _categorical_target(
            raw_target=active_targets,
            present=[target >= 0 for target in active_targets],
            scope=scope,
            task_available="active_type" in scopes,
        ),
        "post_inflammatory_type": _categorical_target(
            raw_target=post_targets,
            present=[target >= 0 for target in post_targets],
            scope=scope,
            task_available="post_inflammatory_type" in scopes,
        ),
        "scar_type": _categorical_target(
            raw_target=scar_targets,
            present=[target >= 0 for target in scar_targets],
            scope=scope,
            task_available="scar_type" in scopes,
        ),
        "hard_negative_type": _categorical_target(
            raw_target=negative_targets,
            present=[target >= 0 for target in negative_targets],
            scope=scope,
            task_available="hard_negative_type" in scopes,
        ),
    }
    proposal_geometry: ProposalGeometryTargets | None = None
    if build_geometry_targets:
        proposal_geometry = build_proposal_geometry_targets(
            annotation,
            prepared_input,
            tile_side_px=tile_side_px,
            task_available=proposal_available,
        )
    return PreparedTrainingSample(
        dataset_id=sample.dataset_id,
        asset_id=sample.asset.asset_id,
        patient_group_id=sample.asset.patient_group_id,
        prepared_input=prepared_input,
        candidate_sites=candidate_sites,
        assessable_skin_roi=assessable_skin_roi,
        proposal=proposal,
        categorical=categorical,
        proposal_geometry=proposal_geometry,
    )
