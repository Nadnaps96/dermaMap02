"""Generate a non-human, test-only admitted fixture outside the source tree."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from dermamap_acnefusion.contracts import (
    ActiveLesionType,
    AnnotationConfidence,
    AnnotationProvenance,
    AnnotationScope,
    AnnotationUnit,
    DataRole,
    DeepLesionSuspicion,
    EllipseGeometry,
    FacialRegion,
    FindingAnnotation,
    FindingState,
    ImageAnnotationV2,
    ImageLabelScope,
    LabelOrigin,
    LesionExtent,
    ObservationState,
    PhotographDepthAssessment,
    PointGeometry,
    RelativeColour,
    RelativeInflammation,
    ReviewStatus,
    SourceProvenance,
    SurfaceElevation,
    Visibility,
    VisibleFacialRegion,
    VisibleMorphology,
    annotations_to_jsonl,
    mask_from_foreground_intervals,
)
from dermamap_acnefusion.data import (
    AdmittedTrainingManifest,
    DataOperation,
    DatasetAssetRecord,
    DatasetRole,
    assets_to_jsonl,
    canonical_manifest_bytes,
    canonical_pixel_sha256,
)
from dermamap_acnefusion.inference.intake import decode_image_bytes
from dermamap_acnefusion.training.config import (
    DatasetSourceConfig,
    LossWeights,
    TrainingModelConfig,
    TrainingRunConfig,
)


class SoftwareFixtureError(ValueError):
    """Raised when the isolated software fixture cannot be created safely."""


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _image_payload() -> bytes:
    """Create a deterministic abstract RGB pattern, not a face photograph."""

    side = 32
    y, x = np.mgrid[0:side, 0:side]
    rgb = np.zeros((side, side, 3), dtype=np.uint8)
    rgb[..., 0] = 72 + x * 3
    rgb[..., 1] = 52 + y * 2
    rgb[..., 2] = 40 + ((x + y) % 8) * 2
    lesion = (x - 16) ** 2 + (y - 16) ** 2 <= 9
    rgb[lesion] = np.array([218, 72, 74], dtype=np.uint8)
    stream = BytesIO()
    Image.fromarray(rgb, mode="RGB").save(
        stream,
        format="PNG",
        optimize=False,
        compress_level=9,
    )
    return stream.getvalue()


def write_software_fixture(
    output_directory: Path,
    *,
    protected_identity_registry: Path,
    seed: int = 17,
) -> Path:
    """Create a one-step governed run fixture and return its config path."""

    if output_directory.is_symlink():
        raise SoftwareFixtureError("fixture output directory cannot be a symlink")
    if output_directory.exists() and any(output_directory.iterdir()):
        raise SoftwareFixtureError("fixture output directory must be empty")
    output_directory.mkdir(parents=True, exist_ok=True)
    dataset_root = output_directory / "dataset"
    dataset_root.mkdir()

    payload = _image_payload()
    image_path = dataset_root / "fixture.png"
    image_path.write_bytes(payload)
    decoded = decode_image_bytes(payload, declared_media_type="image/png")
    encoded_sha256 = decoded.encoded_sha256
    pixel_sha256 = canonical_pixel_sha256(decoded.rgb)
    dataset_id = "software-fixture-acne-v1"
    asset_id = "abstract-image-001"
    record_id = "abstract-record-001"
    patient_group_id = "nonhuman-fixture-001"
    rights_decision_id = "fixture-rights-v1"
    rights_sha256 = _hash(
        "generated abstract non-human software fixture; testing only; no clinical use"
    )

    asset = DatasetAssetRecord(
        dataset_id=dataset_id,
        asset_id=asset_id,
        relative_image_path="fixture.png",
        encoded_sha256=encoded_sha256,
        canonical_pixel_sha256=pixel_sha256,
        annotation_record_id=record_id,
        patient_group_id=patient_group_id,
        declared_media_type="image/png",
    )
    asset_jsonl = assets_to_jsonl((asset,))
    asset_index_sha256 = hashlib.sha256(asset_jsonl.encode()).hexdigest()
    roi_mask = mask_from_foreground_intervals(
        image_width_px=32,
        image_height_px=32,
        foreground_intervals=tuple((row * 32 + 8, row * 32 + 24) for row in range(8, 24)),
    )
    annotation = ImageAnnotationV2(
        record_id=record_id,
        image_id=asset_id,
        image_width_px=32,
        image_height_px=32,
        source=SourceProvenance(
            source_id=dataset_id,
            source_revision="software-fixture-v1",
            asset_id=asset_id,
            data_role=DataRole.COMMERCIAL_TRAIN,
            encoded_sha256=encoded_sha256,
            canonical_pixel_sha256=pixel_sha256,
            source_manifest_sha256=asset_index_sha256,
            rights_decision_id=rights_decision_id,
            rights_decision_sha256=rights_sha256,
            patient_group_id=patient_group_id,
        ),
        annotation=AnnotationProvenance(
            reviewer_ids=("fixture-generator",),
            review_status=ReviewStatus.SINGLE_REVIEW,
            label_origin=LabelOrigin.HUMAN_PRIMARY,
            annotation_guide_version="fixture-guide-v1",
            annotation_guide_sha256=_hash("fixture-guide-v1"),
            annotation_tool_version="fixture-generator-v1",
        ),
        label_scope=ImageLabelScope(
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
        findings=(
            FindingAnnotation(
                finding_id="abstract-finding-001",
                annotation_unit=AnnotationUnit.INDIVIDUAL,
                center=PointGeometry(x_px=16.0, y_px=16.0),
                geometry=EllipseGeometry(
                    image_width_px=32,
                    image_height_px=32,
                    center_x_px=16.0,
                    center_y_px=16.0,
                    radius_x_px=2.5,
                    radius_y_px=2.5,
                ),
                state=FindingState.ACTIVE_ACNE,
                active_type=ActiveLesionType.PAPULE,
                post_inflammatory_type=None,
                scar_type=None,
                hard_negative_type=None,
                morphology=VisibleMorphology(
                    follicular_plug=ObservationState.ABSENT,
                    pus=ObservationState.ABSENT,
                    relative_inflammation=RelativeInflammation.MODERATE,
                    relative_colour=RelativeColour.ERYTHEMATOUS,
                    extent=LesionExtent.DISCRETE,
                    visibility=Visibility.CLEAR,
                    occlusion_fraction=0.0,
                ),
                photograph_depth=PhotographDepthAssessment(
                    surface_elevation=SurfaceElevation.RAISED,
                    deep_lesion_suspected=DeepLesionSuspicion.NO,
                ),
                anatomical_region=FacialRegion.LEFT_CHEEK,
                count_interval=None,
                confidence=AnnotationConfidence.HIGH,
            ),
        ),
    )
    annotation_jsonl = annotations_to_jsonl((annotation,))
    annotation_sha256 = hashlib.sha256(annotation_jsonl.encode()).hexdigest()
    manifest = AdmittedTrainingManifest(
        dataset_id=dataset_id,
        role=DatasetRole.TRAIN,
        image_count=1,
        file_manifest_sha256=asset_index_sha256,
        source_revision="software-fixture-v1",
        rights_decision_id=rights_decision_id,
        production_approved=True,
        patient_grouped=True,
        annotation_scopes=(
            "active_type",
            "assessable_skin_roi",
            "finding_state",
            "trusted_lesion_locations",
        ),
        permitted_operations=frozenset({DataOperation.SUPERVISED_TRAIN}),
        annotations_sha256=annotation_sha256,
        rights_decision_sha256=rights_sha256,
        admission_decision_sha256=_hash("software fixture admission v1; execution testing only"),
        software_fixture_only=True,
    )

    asset_index_path = output_directory / "assets.jsonl"
    annotations_path = output_directory / "annotations.jsonl"
    manifest_path = output_directory / "manifest.json"
    asset_index_path.write_text(asset_jsonl, encoding="utf-8")
    annotations_path.write_text(annotation_jsonl, encoding="utf-8")
    manifest_path.write_bytes(canonical_manifest_bytes(manifest))

    config = TrainingRunConfig(
        run_id="software-fixture-run",
        purpose="software_fixture",
        seed=seed,
        epochs=1,
        learning_rate=0.001,
        weight_decay=0.0,
        max_gradient_norm=5.0,
        global_side_px=32,
        tile_side_px=32,
        tile_overlap_px=8,
        max_tiles=1,
        max_encoded_bytes=1024 * 1024,
        enabled_tasks=(
            "active_type",
            "assessable_skin_roi",
            "finding_state",
            "trusted_lesion_locations",
        ),
        datasets=(
            DatasetSourceConfig(
                root=dataset_root.resolve(),
                manifest=manifest_path.resolve(),
                asset_index=asset_index_path.resolve(),
                annotations=annotations_path.resolve(),
                operation=DataOperation.SUPERVISED_TRAIN,
            ),
        ),
        protected_identity_registry=protected_identity_registry.resolve(),
        checkpoint_output=(output_directory / "fixture-checkpoint.pt").resolve(),
        training_state_output=(output_directory / "fixture-state.pt").resolve(),
        receipt_output=(output_directory / "fixture-receipt.json").resolve(),
        model=TrainingModelConfig(
            global_output_channels=8,
            native_channels=(8, 8, 8),
            fusion_channels=8,
            candidate_hidden_channels=8,
            uncertainty_embedding_channels=4,
        ),
        loss_weights=LossWeights(
            assessable_skin_roi=1.0,
            proposal=1.0,
            finding_state=1.0,
            active_type=0.5,
            post_inflammatory_type=0.0,
            scar_type=0.0,
            hard_negative_type=0.0,
        ),
    )
    config_path = output_directory / "run.json"
    config_path.write_text(f"{config.canonical_json()}\n", encoding="utf-8")
    return config_path
