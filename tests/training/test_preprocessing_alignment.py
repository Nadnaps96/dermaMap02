from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from dermamap_acnefusion.contracts import (
    AnnotationScope,
    EllipseGeometry,
    FacialRegion,
    FindingState,
    HardNegativeType,
    IgnoreRegion,
    IgnoreRegionType,
    ImageLabelScope,
    PointGeometry,
    UncertaintyReason,
    VisibleFacialRegion,
    mask_from_foreground_intervals,
)
from dermamap_acnefusion.data import (
    DataOperation,
    GovernedSample,
    load_governed_dataset,
    load_protected_identities,
)
from dermamap_acnefusion.inference.intake import DecodedImage
from dermamap_acnefusion.inference.preprocessing import (
    PreprocessingConfig,
    prepare_hybrid_input,
)
from dermamap_acnefusion.training import (
    load_training_run_config,
    prepare_training_sample,
    write_software_fixture,
)
from dermamap_acnefusion.training.batching import (
    build_assessable_skin_roi_targets,
    prepare_training_input,
    source_point_to_candidate_site,
)
from dermamap_acnefusion.training.trainer import _build_model, _losses

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTECTED_REGISTRY = PROJECT_ROOT / "governance" / "protected_challenge_images.v1.json"


def _decoded(width: int, height: int) -> DecodedImage:
    y, x = np.mgrid[0:height, 0:width]
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[..., 0] = (x * 3 + 17) % 255
    rgb[..., 1] = (y * 5 + 29) % 255
    rgb[..., 2] = (x + y + 41) % 255
    rgb.setflags(write=False)
    return DecodedImage(
        rgb=rgb,
        encoded_sha256="a" * 64,
        encoded_bytes=width * height * 3,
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


@pytest.mark.parametrize(
    ("width", "height"),
    ((48, 96), (96, 48), (24, 20)),
    ids=("portrait", "landscape", "sub-tile"),
)
def test_training_reuses_exact_runtime_preprocessing_and_coordinates(
    width: int,
    height: int,
) -> None:
    decoded = _decoded(width, height)
    config = PreprocessingConfig(
        schema_version="dermamap.hybrid-preprocessing.v1",
        global_side_px=64,
        tile_side_px=64,
        tile_overlap_px=16,
        max_tiles=32,
    )

    runtime = prepare_hybrid_input(decoded, config)
    training = prepare_training_input(
        decoded,
        global_side_px=64,
        tile_side_px=64,
        tile_overlap_px=16,
        max_tiles=32,
    )

    assert training.metadata == runtime.metadata
    for field in (
        "global_rgb",
        "global_valid_mask",
        "tile_rgb",
        "tile_valid_mask",
        "tile_source_index",
        "tile_boxes_normalized",
    ):
        torch.testing.assert_close(
            getattr(training.batch, field),
            getattr(runtime.batch, field),
            rtol=0,
            atol=0,
        )

    x_px = width * 0.53
    y_px = height * 0.47
    tile_index, (local_x, local_y) = source_point_to_candidate_site(
        training,
        x_px=x_px,
        y_px=y_px,
    )
    x0, y0, x1, y1 = runtime.metadata.tiles[tile_index].source_box_normalized
    assert x0 + local_x * (x1 - x0) == pytest.approx(x_px / width)
    assert y0 + local_y * (y1 - y0) == pytest.approx(y_px / height)


def test_overlap_lesion_is_positive_in_every_covering_tile(tmp_path: Path) -> None:
    config_path = write_software_fixture(
        tmp_path / "fixture",
        protected_identity_registry=PROTECTED_REGISTRY,
    )
    source = load_training_run_config(config_path).config.datasets[0]
    protected, _ = load_protected_identities(PROTECTED_REGISTRY)
    dataset = load_governed_dataset(
        root=source.root,
        manifest_path=source.manifest,
        asset_index_path=source.asset_index,
        annotations_path=source.annotations,
        operation=DataOperation.SUPERVISED_TRAIN,
        protected_identities=protected,
    )
    original = dataset[0]
    width, height = 96, 64
    mask = mask_from_foreground_intervals(
        image_width_px=width,
        image_height_px=height,
        foreground_intervals=((0, width * height),),
    )
    original_finding = original.annotation.findings[0]
    finding = original_finding.model_copy(
        update={
            "center": PointGeometry(x_px=48.0, y_px=32.0),
            "geometry": EllipseGeometry(
                image_width_px=width,
                image_height_px=height,
                center_x_px=48.0,
                center_y_px=32.0,
                radius_x_px=2.0,
                radius_y_px=2.0,
            ),
        }
    )
    annotation = original.annotation.model_copy(
        update={
            "image_width_px": width,
            "image_height_px": height,
            "label_scope": ImageLabelScope(
                scope=original.annotation.label_scope.scope,
                assessable_skin_mask=mask,
                ignore_regions=(),
                visible_regions=(
                    VisibleFacialRegion(
                        region=FacialRegion.LEFT_CHEEK,
                        mask=mask,
                    ),
                ),
            ),
            "findings": (finding,),
        }
    )
    sample = GovernedSample(
        dataset_id=original.dataset_id,
        asset=original.asset,
        annotation=annotation,
        decoded=_decoded(width, height),
        annotation_scopes=original.annotation_scopes,
    )

    prepared = prepare_training_sample(
        sample,
        global_side_px=64,
        tile_side_px=64,
        tile_overlap_px=32,
        max_tiles=8,
    )

    positive_by_tile = (
        ((prepared.proposal.target > 0.5) & prepared.proposal.valid).flatten(1).sum(dim=1)
    )
    assert prepared.batch.tile_rgb.shape[0] == 2
    assert positive_by_tile.tolist() == [1, 1]


@pytest.mark.parametrize(
    ("width", "height"),
    ((96, 64), (64, 96)),
    ids=("landscape-overlap", "profile-portrait-overlap"),
)
def test_roi_targets_follow_exact_shared_tile_geometry(
    tmp_path: Path,
    width: int,
    height: int,
) -> None:
    config_path = write_software_fixture(
        tmp_path / "fixture",
        protected_identity_registry=PROTECTED_REGISTRY,
    )
    source = load_training_run_config(config_path).config.datasets[0]
    protected, _ = load_protected_identities(PROTECTED_REGISTRY)
    original = load_governed_dataset(
        root=source.root,
        manifest_path=source.manifest,
        asset_index_path=source.asset_index,
        annotations_path=source.annotations,
        operation=DataOperation.SUPERVISED_TRAIN,
        protected_identities=protected,
    )[0]
    roi_mask = mask_from_foreground_intervals(
        image_width_px=width,
        image_height_px=height,
        foreground_intervals=tuple(
            (row * width + width // 4, row * width + (3 * width) // 4)
            for row in range(height // 4, (3 * height) // 4)
        ),
    )
    finding = original.annotation.findings[0].model_copy(
        update={
            "center": PointGeometry(x_px=width / 2, y_px=height / 2),
            "geometry": EllipseGeometry(
                image_width_px=width,
                image_height_px=height,
                center_x_px=width / 2,
                center_y_px=height / 2,
                radius_x_px=2.0,
                radius_y_px=2.0,
            ),
        }
    )
    annotation = original.annotation.model_copy(
        update={
            "image_width_px": width,
            "image_height_px": height,
            "label_scope": ImageLabelScope(
                scope=AnnotationScope.EXHAUSTIVE,
                assessable_skin_mask=roi_mask,
                ignore_regions=(),
                visible_regions=(
                    VisibleFacialRegion(
                        region=FacialRegion.LEFT_CHEEK,
                        mask=roi_mask,
                    ),
                ),
            ),
            "findings": (finding,),
        }
    )
    prepared = prepare_training_input(
        _decoded(width, height),
        global_side_px=64,
        tile_side_px=64,
        tile_overlap_px=32,
        max_tiles=8,
    )

    targets = build_assessable_skin_roi_targets(
        annotation,
        prepared,
        tile_side=64,
        task_available=True,
    )

    assert bool(targets.valid.all())
    assert bool((targets.target > 0.5).any())
    assert bool((targets.target < 0.5).any())
    output_side = 16
    for tile_index, tile in enumerate(prepared.metadata.tiles):
        x0, y0, x1, y1 = tile.source_box_normalized
        for row in range(output_side):
            source_y = y0 + ((row + 0.5) / output_side) * (y1 - y0)
            source_y_index = min(height - 1, int(source_y * height))
            for column in range(output_side):
                source_x = x0 + ((column + 0.5) / output_side) * (x1 - x0)
                source_x_index = min(width - 1, int(source_x * width))
                expected = roi_mask.contains_index(source_y_index * width + source_x_index)
                assert bool(targets.target[tile_index, 0, row, column] > 0.5) is expected


def test_missing_roi_task_never_infers_supervision_from_present_mask(
    tmp_path: Path,
) -> None:
    config_path = write_software_fixture(
        tmp_path / "fixture",
        protected_identity_registry=PROTECTED_REGISTRY,
    )
    source = load_training_run_config(config_path).config.datasets[0]
    protected, _ = load_protected_identities(PROTECTED_REGISTRY)
    sample = load_governed_dataset(
        root=source.root,
        manifest_path=source.manifest,
        asset_index_path=source.asset_index,
        annotations_path=source.annotations,
        operation=DataOperation.SUPERVISED_TRAIN,
        protected_identities=protected,
    )[0]
    without_roi = GovernedSample(
        dataset_id=sample.dataset_id,
        asset=sample.asset,
        annotation=sample.annotation,
        decoded=sample.decoded,
        annotation_scopes=frozenset(
            item for item in sample.annotation_scopes if item != "assessable_skin_roi"
        ),
    )

    prepared = prepare_training_sample(
        without_roi,
        global_side_px=32,
        tile_side_px=32,
        tile_overlap_px=8,
        max_tiles=1,
    )

    assert not bool(prepared.assessable_skin_roi.valid.any())
    assert not bool((prepared.assessable_skin_roi.target > 0.5).any())

    model = _build_model(load_training_run_config(config_path).config)
    output = model(prepared.batch, prepared.candidate_sites)
    roi_loss = _losses(
        output,
        prepared,
        load_training_run_config(config_path).config,
    )["assessable_skin_roi"]
    assert float(roi_loss.detach()) == 0.0
    roi_loss.backward()
    assert all(
        parameter.grad is not None and not bool((parameter.grad != 0).any())
        for parameter in model.assessable_skin_roi_head.parameters()
    )


def test_partial_roi_does_not_turn_outside_mask_into_negative_supervision(
    tmp_path: Path,
) -> None:
    config_path = write_software_fixture(
        tmp_path / "fixture",
        protected_identity_registry=PROTECTED_REGISTRY,
    )
    source = load_training_run_config(config_path).config.datasets[0]
    protected, _ = load_protected_identities(PROTECTED_REGISTRY)
    sample = load_governed_dataset(
        root=source.root,
        manifest_path=source.manifest,
        asset_index_path=source.asset_index,
        annotations_path=source.annotations,
        operation=DataOperation.SUPERVISED_TRAIN,
        protected_identities=protected,
    )[0]
    partial_scope = sample.annotation.label_scope.model_copy(
        update={
            "scope": AnnotationScope.PARTIAL,
            "reason_codes": (UncertaintyReason.PARTIAL_VIEW,),
        }
    )
    partial = sample.annotation.model_copy(update={"label_scope": partial_scope})
    prepared_input = prepare_training_input(
        sample.decoded,
        global_side_px=32,
        tile_side_px=32,
        tile_overlap_px=8,
        max_tiles=1,
    )

    targets = build_assessable_skin_roi_targets(
        partial,
        prepared_input,
        tile_side=32,
        task_available=True,
    )

    assert bool(targets.valid.any())
    assert not bool((targets.valid & (targets.target < 0.5)).any())


def test_compatible_ignore_region_mimic_is_exact_proposal_negative_and_roi_negative(
    tmp_path: Path,
) -> None:
    config_path = write_software_fixture(
        tmp_path / "fixture",
        protected_identity_registry=PROTECTED_REGISTRY,
    )
    source = load_training_run_config(config_path).config.datasets[0]
    protected, _ = load_protected_identities(PROTECTED_REGISTRY)
    sample = load_governed_dataset(
        root=source.root,
        manifest_path=source.manifest,
        asset_index_path=source.asset_index,
        annotations_path=source.annotations,
        operation=DataOperation.SUPERVISED_TRAIN,
        protected_identities=protected,
    )[0]
    ignore_mask = mask_from_foreground_intervals(
        image_width_px=32,
        image_height_px=32,
        foreground_intervals=tuple((row * 32 + 12, row * 32 + 21) for row in range(2, 7)),
    )
    mimic = sample.annotation.findings[0].model_copy(
        update={
            "finding_id": "abstract-ui-negative-001",
            "center": PointGeometry(x_px=16.0, y_px=4.0),
            "geometry": EllipseGeometry(
                image_width_px=32,
                image_height_px=32,
                center_x_px=16.0,
                center_y_px=4.0,
                radius_x_px=1.0,
                radius_y_px=1.0,
            ),
            "state": FindingState.MIMIC_OR_NONACNE,
            "active_type": None,
            "hard_negative_type": HardNegativeType.TEXT_OR_UI,
            "anatomical_region": FacialRegion.OTHER,
        }
    )
    scope = sample.annotation.label_scope.model_copy(
        update={
            "ignore_regions": (
                IgnoreRegion(
                    region_id="ui-overlay",
                    reason=IgnoreRegionType.TEXT_OR_UI,
                    mask=ignore_mask,
                ),
            )
        }
    )
    annotation = sample.annotation.__class__.model_validate(
        {
            **sample.annotation.model_dump(mode="python"),
            "label_scope": scope,
            "findings": (*sample.annotation.findings, mimic),
        }
    )
    governed = GovernedSample(
        dataset_id=sample.dataset_id,
        asset=sample.asset,
        annotation=annotation,
        decoded=sample.decoded,
        annotation_scopes=sample.annotation_scopes | {"hard_negative_type"},
    )

    prepared = prepare_training_sample(
        governed,
        global_side_px=32,
        tile_side_px=32,
        tile_overlap_px=8,
        max_tiles=1,
    )
    _, (local_x, local_y) = source_point_to_candidate_site(
        prepared.prepared_input,
        x_px=16.0,
        y_px=4.0,
    )
    column = min(7, int(local_x * 8))
    row = min(7, int(local_y * 8))

    assert bool(prepared.proposal.valid[0, 0, row, column])
    assert float(prepared.proposal.target[0, 0, row, column]) == 0.0
    assert bool(prepared.assessable_skin_roi.valid[0, 0, row, column])
    assert float(prepared.assessable_skin_roi.target[0, 0, row, column]) == 0.0


def test_incompatible_ignore_region_cannot_create_mimic_training_label(
    tmp_path: Path,
) -> None:
    config_path = write_software_fixture(
        tmp_path / "fixture",
        protected_identity_registry=PROTECTED_REGISTRY,
    )
    source = load_training_run_config(config_path).config.datasets[0]
    protected, _ = load_protected_identities(PROTECTED_REGISTRY)
    sample = load_governed_dataset(
        root=source.root,
        manifest_path=source.manifest,
        asset_index_path=source.asset_index,
        annotations_path=source.annotations,
        operation=DataOperation.SUPERVISED_TRAIN,
        protected_identities=protected,
    )[0]
    ignore_mask = mask_from_foreground_intervals(
        image_width_px=32,
        image_height_px=32,
        foreground_intervals=tuple((row * 32 + 12, row * 32 + 21) for row in range(2, 7)),
    )
    mimic = sample.annotation.findings[0].model_copy(
        update={
            "finding_id": "abstract-invalid-negative-001",
            "center": PointGeometry(x_px=16.0, y_px=4.0),
            "geometry": EllipseGeometry(
                image_width_px=32,
                image_height_px=32,
                center_x_px=16.0,
                center_y_px=4.0,
                radius_x_px=1.0,
                radius_y_px=1.0,
            ),
            "state": FindingState.MIMIC_OR_NONACNE,
            "active_type": None,
            "hard_negative_type": HardNegativeType.TEXT_OR_UI,
            "anatomical_region": FacialRegion.OTHER,
        }
    )
    incompatible_scope = sample.annotation.label_scope.model_copy(
        update={
            "ignore_regions": (
                IgnoreRegion(
                    region_id="hair-only",
                    reason=IgnoreRegionType.HAIR,
                    mask=ignore_mask,
                ),
            )
        }
    )

    with pytest.raises(ValidationError, match="compatible ignore region"):
        sample.annotation.__class__.model_validate(
            {
                **sample.annotation.model_dump(mode="python"),
                "label_scope": incompatible_scope,
                "findings": (*sample.annotation.findings, mimic),
            }
        )
