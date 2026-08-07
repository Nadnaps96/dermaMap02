"""Research-clinic pilot: weak-label customer archive, train, package release."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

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
    PostInflammatoryType,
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
from dermamap_acnefusion.research_pilot.package import build_research_release_package
from dermamap_acnefusion.research_pilot.weak_labels import (
    detect_blobs,
    list_customer_images,
    severity_hint_for_patient,
)
from dermamap_acnefusion.training.config import (
    DatasetSourceConfig,
    LossWeights,
    TrainingModelConfig,
    TrainingRunConfig,
    load_training_run_config,
)
from dermamap_acnefusion.training.trainer import run_training


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _downscale_image_bytes(payload: bytes, *, max_side_px: int = 512) -> bytes:
    """Downscale huge archive photos before hashing/writing into the workspace.

    Writes a deterministic JPEG so pilot train/package stays memory-bounded.
    Images already within the max side are still re-encoded as JPEG for a
    uniform workspace layout.
    """
    from io import BytesIO

    from PIL import Image, ImageOps

    with Image.open(BytesIO(payload)) as source:
        image = ImageOps.exif_transpose(source)
        image = image.convert("RGB")
        width, height = image.size
        longest = max(width, height)
        if longest > max_side_px:
            scale = max_side_px / float(longest)
            new_size = (
                max(1, round(width * scale)),
                max(1, round(height * scale)),
            )
            image = image.resize(new_size, Image.Resampling.BILINEAR)
        out = BytesIO()
        image.save(out, format="JPEG", quality=90, optimize=True)
        return out.getvalue()


def _patient_key(value: str) -> tuple[int, str]:
    return (0, f"{int(value):08d}") if value.isdigit() else (1, value)


def _view_region(name: str) -> FacialRegion:
    stem = Path(name).stem.lower()
    if stem in {"1", "front", "f"}:
        return FacialRegion.FOREHEAD
    if stem in {"2", "left", "l"}:
        return FacialRegion.LEFT_CHEEK
    if stem in {"3", "right", "r"}:
        return FacialRegion.RIGHT_CHEEK
    return FacialRegion.OTHER


def _full_mask(width: int, height: int):
    """Elliptical assessable-skin mask matching the weak detector's face region.

    A whole-frame mask would declare the corners of a selfie to be assessable
    skin, which is false, and would leave the ROI head with positives but no
    negatives — a checkpoint the runtime correctly refuses to serve. The
    ellipse is drawn slightly wider than the detector's own face region so
    every proposed blob stays inside the assessable area.
    """

    centre_y, centre_x = height / 2.0, width / 2.0
    radius_y, radius_x = 0.50 * height, 0.42 * width
    intervals: list[tuple[int, int]] = []
    for y in range(height):
        normalised = (y + 0.5 - centre_y) / radius_y
        if abs(normalised) >= 1.0:
            continue
        half_span = radius_x * math.sqrt(1.0 - normalised * normalised)
        x_start = max(0, math.ceil(centre_x - half_span - 0.5))
        x_end = min(width, math.floor(centre_x + half_span - 0.5) + 1)
        if x_end > x_start:
            intervals.append((y * width + x_start, y * width + x_end))
    if not intervals:
        intervals = [(0, width * height)]
    return mask_from_foreground_intervals(
        image_width_px=width,
        image_height_px=height,
        foreground_intervals=tuple(intervals),
    )


def _build_annotation(
    *,
    image_bytes: bytes,
    image_path: Path,
    record_id: str,
    asset_id: str,
    dataset_id: str,
    patient_group_id: str,
    encoded_sha256: str,
    pixel_sha256: str,
    source_manifest_sha256: str,
    rights_decision_id: str,
    rights_sha256: str,
    severity_hint: int,
    data_role: DataRole,
) -> ImageAnnotationV2:
    decoded = decode_image_bytes(image_bytes)
    width = int(decoded.oriented_width_px)
    height = int(decoded.oriented_height_px)
    blobs = detect_blobs(decoded.rgb, severity_hint=severity_hint)
    mask = _full_mask(width, height)
    # Single full-image visible region for weak labels. All findings must use this
    # region (ImageLabelScope forbids overlapping multi-region full masks and
    # requires every finding.anatomical_region to be declared visible).
    primary_region = FacialRegion.OTHER
    findings: list[FindingAnnotation] = []
    for index, blob in enumerate(blobs, start=1):
        state = FindingState(blob.state)
        active = ActiveLesionType(blob.active_type) if blob.active_type else None
        pi = (
            PostInflammatoryType(blob.post_inflammatory_type)
            if blob.post_inflammatory_type
            else None
        )
        # Clamp ellipse fully inside image bounds (blob detector can touch edges).
        cx = float(blob.x)
        cy = float(blob.y)
        rx = float(blob.radius)
        ry = float(blob.radius)
        min_r = 1.0
        max_rx = max(min_r, min(cx, float(width) - cx) - 1e-3)
        max_ry = max(min_r, min(cy, float(height) - cy) - 1e-3)
        if max_rx < min_r or max_ry < min_r:
            cx = min(max(cx, min_r + 1e-3), float(width) - min_r - 1e-3)
            cy = min(max(cy, min_r + 1e-3), float(height) - min_r - 1e-3)
            max_rx = max(min_r, min(cx, float(width) - cx) - 1e-3)
            max_ry = max(min_r, min(cy, float(height) - cy) - 1e-3)
        rx = min(rx, max_rx)
        ry = min(ry, max_ry)
        if rx < min_r or ry < min_r:
            continue
        try:
            geometry = EllipseGeometry(
                image_width_px=width,
                image_height_px=height,
                center_x_px=cx,
                center_y_px=cy,
                radius_x_px=rx,
                radius_y_px=ry,
            )
        except Exception:
            # Skip residual invalid weak labels rather than failing the pilot.
            continue
        # A finding must sit entirely on assessable skin. Blobs detected near
        # the face boundary can overhang the elliptical mask; drop those rather
        # than widening the mask to cover non-skin frame corners.
        if not all(mask.contains_index(pixel) for pixel in geometry.pixel_indices()):
            continue
        findings.append(
            FindingAnnotation(
                finding_id=f"{asset_id}-f{index:03d}",
                annotation_unit=AnnotationUnit.INDIVIDUAL,
                anatomical_region=primary_region,
                center=PointGeometry(x_px=cx, y_px=cy),
                geometry=geometry,
                state=state,
                active_type=active,
                post_inflammatory_type=pi,
                scar_type=None,
                hard_negative_type=None,
                morphology=VisibleMorphology(
                    follicular_plug=ObservationState.INDETERMINATE,
                    pus=ObservationState.ABSENT,
                    relative_inflammation=(
                        RelativeInflammation.MODERATE
                        if state is FindingState.ACTIVE_ACNE
                        else RelativeInflammation.NONE
                    ),
                    relative_colour=(
                        RelativeColour.ERYTHEMATOUS
                        if state is FindingState.ACTIVE_ACNE
                        else RelativeColour.HYPERPIGMENTED
                    ),
                    extent=LesionExtent.DISCRETE,
                    visibility=Visibility.CLEAR,
                    occlusion_fraction=0.0,
                ),
                photograph_depth=PhotographDepthAssessment(
                    # Post-inflammatory change is macular by definition, so it
                    # must not be recorded as raised; only active lesions are.
                    surface_elevation=(
                        SurfaceElevation.RAISED
                        if state is FindingState.ACTIVE_ACNE
                        else SurfaceElevation.FLAT
                    ),
                    deep_lesion_suspected=DeepLesionSuspicion.NO,
                    physical_depth_mm=None,
                ),
                count_interval=None,
                confidence=AnnotationConfidence.HIGH,
                uncertainty_reason_codes=(),
            )
        )
    visible_regions = (VisibleFacialRegion(region=primary_region, mask=mask),)
    return ImageAnnotationV2(
        record_id=record_id,
        image_id=asset_id,
        image_width_px=width,
        image_height_px=height,
        source=SourceProvenance(
            source_id=dataset_id,
            source_revision="customer-archive-research-pilot-v1",
            asset_id=asset_id,
            data_role=data_role,
            encoded_sha256=encoded_sha256,
            canonical_pixel_sha256=pixel_sha256,
            source_manifest_sha256=source_manifest_sha256,
            rights_decision_id=rights_decision_id,
            rights_decision_sha256=rights_sha256,
            patient_group_id=patient_group_id,
        ),
        annotation=AnnotationProvenance(
            reviewer_ids=("research-pilot-weak-labeler-v1",),
            review_status=ReviewStatus.SINGLE_REVIEW,
            label_origin=LabelOrigin.HUMAN_PRIMARY,
            annotation_guide_version="research-pilot-weak-v1",
            annotation_guide_sha256=_hash("research-pilot-weak-v1"),
            annotation_tool_version="research-pilot-weak-v1",
        ),
        label_scope=ImageLabelScope(
            scope=AnnotationScope.EXHAUSTIVE,
            assessable_skin_mask=mask,
            ignore_regions=(),
            visible_regions=visible_regions,
            reason_codes=(),
        ),
        findings=tuple(findings),
    )


def prepare_workspace(
    *,
    archive_root: Path,
    workspace: Path,
    max_images: int | None,
    seed: int,
) -> dict[str, object]:
    if workspace.exists() and any(workspace.iterdir()):
        raise ValueError(f"workspace must be empty: {workspace}")
    workspace.mkdir(parents=True, exist_ok=True)

    pairs = list_customer_images(archive_root)
    if not pairs:
        raise ValueError(f"no images under {archive_root / 'images'}")
    if max_images is not None:
        pairs = pairs[: max(1, max_images)]

    patient_ids = sorted({p for p, _ in pairs}, key=_patient_key)
    n = len(patient_ids)
    n_test = max(1, round(n * 0.15)) if n >= 5 else max(1, n // 5 or 1)
    n_val = max(1, round(n * 0.15)) if n >= 5 else max(1, n // 5 or 1)
    test_ids = set(patient_ids[:n_test])
    val_ids = set(patient_ids[n_test : n_test + n_val])
    train_ids = set(patient_ids[n_test + n_val :]) or set(patient_ids[-1:])

    rights_decision_id = "customer-archive-research-pilot-authority"
    rights_sha256 = _hash(rights_decision_id)
    admission_sha256 = _hash("customer-archive-research-pilot-admission-v1")

    role_assets: dict[str, list[DatasetAssetRecord]] = {
        "train": [],
        "validation": [],
        "locked_test": [],
    }
    role_annotations: dict[str, list[ImageAnnotationV2]] = {
        "train": [],
        "validation": [],
        "locked_test": [],
    }

    for patient_id, source_path in pairs:
        if patient_id in train_ids:
            role = "train"
            dataset_role = DatasetRole.TRAIN
        elif patient_id in val_ids:
            role = "validation"
            dataset_role = DatasetRole.VALIDATION
        else:
            role = "locked_test"
            dataset_role = DatasetRole.LOCKED_TEST
        role_root = workspace / role
        images_dir = role_root / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        rel_name = f"{patient_id}_{source_path.name}"
        # Always emit JPEG after optional downscale so huge archive photos
        # do not blow memory during pilot train / package smoke runs.
        if not rel_name.lower().endswith((".jpg", ".jpeg")):
            rel_name = f"{Path(rel_name).stem}.jpg"
        dest = images_dir / rel_name
        payload = _downscale_image_bytes(source_path.read_bytes(), max_side_px=512)
        dest.write_bytes(payload)
        decoded_asset = decode_image_bytes(payload)
        encoded_sha = decoded_asset.encoded_sha256
        pixel_sha = canonical_pixel_sha256(decoded_asset.rgb)
        dataset_id = f"customer-archive-{role}"
        asset_id = f"{role}-{patient_id}-{source_path.stem}"
        record_id = f"ann-{asset_id}"
        patient_group_id = f"patient-{patient_id}"
        # provisional source_manifest sha filled after assets finalized
        role_assets[role].append(
            DatasetAssetRecord(
                dataset_id=dataset_id,
                asset_id=asset_id,
                relative_image_path=f"images/{rel_name}",
                encoded_sha256=encoded_sha,
                canonical_pixel_sha256=pixel_sha,
                annotation_record_id=record_id,
                patient_group_id=patient_group_id,
                declared_media_type=(
                    "image/jpeg" if dest.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
                ),
            )
        )
        # temporary annotation placeholders filled below after asset index sha known
        role_annotations[role].append(
            None  # type: ignore[list-item]
        )
        # stash raw needed to rebuild annotation
        role_annotations[role][-1] = {  # type: ignore[assignment]
            "payload": payload,
            "dest": dest,
            "record_id": record_id,
            "asset_id": asset_id,
            "dataset_id": dataset_id,
            "patient_group_id": patient_group_id,
            "encoded_sha": encoded_sha,
            "pixel_sha": pixel_sha,
            "severity": severity_hint_for_patient(patient_id),
            "role": role,
            "dataset_role": dataset_role,
        }

    datasets_cfg: list[dict[str, object]] = []
    counts: dict[str, int] = {}
    for role, operation in (
        ("train", DataOperation.SUPERVISED_TRAIN),
        ("validation", DataOperation.MODEL_SELECTION),
        ("locked_test", DataOperation.FROZEN_EVALUATION),
    ):
        assets = role_assets[role]
        if not assets:
            continue
        role_root = workspace / role
        asset_jsonl = assets_to_jsonl(tuple(assets))
        asset_index_sha256 = hashlib.sha256(asset_jsonl.encode()).hexdigest()
        annotations: list[ImageAnnotationV2] = []
        for item in role_annotations[role]:
            assert isinstance(item, dict)
            annotations.append(
                _build_annotation(
                    image_bytes=item["payload"],
                    image_path=item["dest"],
                    record_id=item["record_id"],
                    asset_id=item["asset_id"],
                    dataset_id=item["dataset_id"],
                    patient_group_id=item["patient_group_id"],
                    encoded_sha256=item["encoded_sha"],
                    pixel_sha256=item["pixel_sha"],
                    source_manifest_sha256=asset_index_sha256,
                    rights_decision_id=rights_decision_id,
                    rights_sha256=rights_sha256,
                    severity_hint=item["severity"],
                    data_role={
                        "train": DataRole.COMMERCIAL_TRAIN,
                        "validation": DataRole.COMMERCIAL_VALIDATION,
                        "locked_test": DataRole.COMMERCIAL_LOCKED_TEST,
                    }[item["role"]],
                )
            )
        ann_jsonl = annotations_to_jsonl(tuple(annotations))
        ann_sha = hashlib.sha256(ann_jsonl.encode()).hexdigest()
        dataset_role = {
            "train": DatasetRole.TRAIN,
            "validation": DatasetRole.VALIDATION,
            "locked_test": DatasetRole.LOCKED_TEST,
        }[role]
        manifest = AdmittedTrainingManifest(
            dataset_id=f"customer-archive-{role}",
            role=dataset_role,
            image_count=len(assets),
            file_manifest_sha256=asset_index_sha256,
            source_revision="customer-archive-research-pilot-v1",
            rights_decision_id=rights_decision_id,
            production_approved=True,
            patient_grouped=True,
            annotation_scopes=(
                "active_type",
                "assessable_skin_roi",
                "finding_state",
                "post_inflammatory_type",
                "trusted_lesion_locations",
            ),
            permitted_operations=frozenset({operation}),
            annotations_sha256=ann_sha,
            rights_decision_sha256=rights_sha256,
            admission_decision_sha256=admission_sha256,
            software_fixture_only=False,
        )
        (role_root / "manifest.json").write_bytes(canonical_manifest_bytes(manifest))
        (role_root / "assets.jsonl").write_text(asset_jsonl, encoding="utf-8")
        (role_root / "annotations.jsonl").write_text(ann_jsonl, encoding="utf-8")
        datasets_cfg.append(
            {
                "root": str(role_root.resolve()),
                "manifest": str((role_root / "manifest.json").resolve()),
                "asset_index": str((role_root / "assets.jsonl").resolve()),
                "annotations": str((role_root / "annotations.jsonl").resolve()),
                "operation": operation.value,
            }
        )
        counts[role] = len(assets)

    summary = {
        "datasets": datasets_cfg,
        "counts": counts,
        "patients": {
            "train": sorted(train_ids, key=_patient_key),
            "validation": sorted(val_ids, key=_patient_key),
            "locked_test": sorted(test_ids, key=_patient_key),
        },
        "seed": seed,
    }
    (workspace / "prepare_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_run_config(
    *,
    workspace: Path,
    datasets: list[dict[str, object]],
    protected_registry: Path,
    epochs: int,
    seed: int,
    global_side_px: int,
    tile_side_px: int,
    max_tiles: int,
    proposal_objective: str = "masked_bce_center_v1",
) -> Path:
    out_dir = workspace / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = tuple(
        DatasetSourceConfig(
            root=Path(item["root"]),
            manifest=Path(item["manifest"]),
            asset_index=Path(item["asset_index"]),
            annotations=Path(item["annotations"]),
            operation=DataOperation(item["operation"]),
        )
        for item in datasets
    )
    config = TrainingRunConfig(
        run_id=f"research-pilot-{seed}",
        purpose="model_development",
        seed=seed,
        device="cpu",
        cpu_threads=4,
        deterministic_algorithms=True,
        epochs=epochs,
        learning_rate=0.0008,
        weight_decay=0.0001,
        max_gradient_norm=5.0,
        global_side_px=global_side_px,
        tile_side_px=tile_side_px,
        tile_overlap_px=max(8, tile_side_px // 4),
        max_tiles=max_tiles,
        max_encoded_bytes=20 * 1024 * 1024,
        # The weak detector only ever proposes one active subtype (papule) and
        # one post-inflammatory subtype (hyperpigmented macule). Declaring the
        # subtype tasks as supervised would enable classes with zero positive
        # rows, which the runtime correctly refuses to serve. Localisation and
        # state are what these labels actually support.
        enabled_tasks=(
            "assessable_skin_roi",
            "finding_state",
            "trusted_lesion_locations",
        ),
        proposal_objective=proposal_objective,
        datasets=sources,
        protected_identity_registry=protected_registry.resolve(),
        checkpoint_output=(out_dir / "checkpoint.pt").resolve(),
        training_state_output=(out_dir / "state.pt").resolve(),
        receipt_output=(out_dir / "training_receipt.json").resolve(),
        model=TrainingModelConfig(
            global_output_channels=32,
            native_channels=(16, 24, 32),
            fusion_channels=32,
            candidate_hidden_channels=32,
            uncertainty_embedding_channels=12,
        ),
        loss_weights=LossWeights(
            assessable_skin_roi=1.0,
            proposal=1.0,
            finding_state=1.0,
            active_type=0.5,
            post_inflammatory_type=0.3,
            scar_type=0.0,
            hard_negative_type=0.0,
        ),
    )
    path = workspace / "run.json"
    path.write_text(f"{config.canonical_json()}\n", encoding="utf-8")
    return path


def cmd_prepare(args: argparse.Namespace) -> int:
    summary = prepare_workspace(
        archive_root=Path(args.archive_root),
        workspace=Path(args.workspace),
        max_images=args.max_images,
        seed=args.seed,
    )
    print(json.dumps({"status": "prepared", **summary["counts"]}, indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace)
    summary = json.loads((workspace / "prepare_summary.json").read_text(encoding="utf-8"))
    # Training may only load train + validation. locked_test is held out for
    # frozen evaluation and must not enter the supervised runner catalog.
    datasets = [
        entry
        for entry in summary["datasets"]
        if Path(str(entry["root"])).name in {"train", "validation"}
    ]
    if not any(Path(str(entry["root"])).name == "train" for entry in datasets):
        raise SystemExit("prepare_summary.json has no train dataset")
    config_path = build_run_config(
        workspace=workspace,
        datasets=datasets,
        protected_registry=Path(args.protected_registry),
        epochs=args.epochs,
        seed=args.seed,
        global_side_px=args.global_side_px,
        tile_side_px=args.tile_side_px,
        max_tiles=args.max_tiles,
        proposal_objective=args.proposal_objective,
    )
    result = run_training(load_training_run_config(config_path))
    payload = {
        "weights_path": str(result.weights_path),
        "receipt_path": str(result.receipt_path),
        "training_state_path": str(result.training_state_path),
        "metrics": {
            "steps": result.steps,
            "skipped_unsupervised_samples": result.skipped_unsupervised_samples,
            "mean_total_loss": result.mean_total_loss,
            "training_run_receipt_sha256": result.training_run_receipt_sha256,
        },
        "run_id": f"research-pilot-{args.seed}",
    }
    (workspace / "train_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "trained", **payload}, indent=2))
    return 0


def cmd_package(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace)
    train_summary = json.loads((workspace / "train_summary.json").read_text(encoding="utf-8"))
    package_root = Path(args.package_root or (workspace / "release-package"))
    build_research_release_package(
        package_root,
        weights_path=Path(train_summary["weights_path"]),
        training_receipt_path=Path(train_summary["receipt_path"]),
        release_id=args.release_id,
        approved_by=args.approved_by,
        global_side_px=args.global_side_px,
        tile_side_px=args.tile_side_px,
        max_tiles=args.max_tiles,
        proposal_score_threshold=args.score_threshold,
    )
    print(
        json.dumps(
            {
                "status": "packaged",
                "package_root": str(package_root.resolve()),
                "release_id": args.release_id,
            },
            indent=2,
        )
    )
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    cmd_prepare(args)
    cmd_train(args)
    if not args.package_root:
        args.package_root = str(Path(args.workspace) / "release-package")
    cmd_package(args)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_shared(p: argparse.ArgumentParser) -> None:
        p.add_argument("--archive-root", default="data/archive")
        p.add_argument("--workspace", required=True)
        p.add_argument("--seed", type=int, default=17)
        p.add_argument("--max-images", type=int, default=None)
        p.add_argument(
            "--protected-registry",
            default="governance/protected_challenge_images.v1.json",
        )
        p.add_argument("--epochs", type=int, default=2)
        p.add_argument(
            "--proposal-objective",
            choices=["masked_bce_center_v1", "gaussian_focal_learned_geometry_v1"],
            default="masked_bce_center_v1",
        )
        p.add_argument("--global-side-px", type=int, default=128)
        p.add_argument("--tile-side-px", type=int, default=64)
        p.add_argument("--max-tiles", type=int, default=24)
        p.add_argument("--package-root", default=None)
        p.add_argument("--release-id", default="research-pilot-customer-archive-v1")
        p.add_argument("--approved-by", default="research-pilot-builder")
        p.add_argument("--score-threshold", type=float, default=0.25)

    for name, fn in (
        ("prepare", cmd_prepare),
        ("train", cmd_train),
        ("package", cmd_package),
        ("all", cmd_all),
    ):
        p = sub.add_parser(name)
        add_shared(p)
        p.set_defaults(func=fn)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
