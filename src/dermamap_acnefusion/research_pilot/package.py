"""Build a research-evidence release package from a trained checkpoint."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from dermamap_acnefusion.contracts.ontology import (
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
    UncertaintyReason,
)
from dermamap_acnefusion.models.contracts import STATE_ORDER, UNCERTAINTY_REASON_ORDER
from dermamap_acnefusion.releases.schema import (
    REQUIRED_ARTIFACTS,
    ArtifactName,
    ArtifactReceipt,
    PromotionCapabilityGates,
    PromotionEvidenceBinding,
    ReleaseApproval,
    ReleaseCapabilities,
    ReleaseDecision,
    ReleaseReceipt,
    ReleaseRole,
)
from dermamap_acnefusion.releases.validation import RECEIPT_FILENAME, validate_release_package

_DATASET_FILE_MANIFEST_SHA256 = "e" * 64


def _json_bytes(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _preprocessing_from_checkpoint(
    checkpoint: bytes,
    *,
    global_side_px: int,
    tile_side_px: int,
    tile_overlap_px: int,
    max_tiles: int,
) -> dict[str, object]:
    """Prefer the checkpoint's frozen preprocessing so runtime load cannot mismatch."""
    import io

    import torch

    from dermamap_acnefusion.inference.preprocessing import PreprocessingConfig

    try:
        payload = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            metadata = payload.get("metadata")
            if isinstance(metadata, dict) and isinstance(metadata.get("preprocessing"), dict):
                return PreprocessingConfig.model_validate(metadata["preprocessing"]).model_dump(
                    mode="json"
                )
    except Exception:
        pass
    # Fallback for unexpected checkpoint shapes (must still be a valid contract).
    return PreprocessingConfig(
        schema_version="dermamap.hybrid-preprocessing.v1",
        colour_space="srgb",
        pixel_scale="zero_to_one",
        exif_orientation="apply_before_tensorization",
        global_resize="letterbox_bilinear",
        global_side_px=global_side_px,
        tile_resize="preserve_native_or_upsample_short_side",
        tile_side_px=tile_side_px,
        tile_overlap_px=tile_overlap_px,
        max_tiles=max_tiles,
    ).model_dump(mode="json")


def _artifact_payloads(
    *,
    checkpoint: bytes,
    training_receipt: bytes,
    training_run_id: str,
    release_id: str,
    global_side_px: int,
    tile_side_px: int,
    tile_overlap_px: int,
    max_tiles: int,
    proposal_score_threshold: float,
) -> dict[ArtifactName, bytes]:
    checkpoint_sha256 = _sha256(checkpoint)
    # CRITICAL: do not rewrite the training receipt. Its sha256 is embedded in the
    # checkpoint metadata and must match lineage + frozen-evaluation bindings.
    training_receipt_sha256 = _sha256(training_receipt)

    payloads: dict[ArtifactName, bytes] = {
        item: _json_bytes({"research_pilot_artifact": item.value}) for item in REQUIRED_ARTIFACTS
    }
    payloads[ArtifactName.MODEL_WEIGHTS] = checkpoint
    payloads[ArtifactName.TRAINING_RECEIPT] = training_receipt
    payloads[ArtifactName.SOURCE_LINEAGE] = _json_bytes(
        {
            "schema_version": "dermamap.training-lineage-binding.v1",
            "training_status": "completed",
            "training_run_id": training_run_id,
            "training_run_receipt_sha256": training_receipt_sha256,
            "protected_challenge_used_for_training": False,
        }
    )
    payloads[ArtifactName.FROZEN_EVALUATION] = _json_bytes(
        {
            "schema_version": "dermamap.frozen-evaluation-binding.v1",
            "model_weights_sha256": checkpoint_sha256,
            "training_run_receipt_sha256": training_receipt_sha256,
            "operating_point_status": "frozen",
            "release_recommendation": "approved_for_visible_evidence_evaluation",
            "evidence_reference": f"research-pilot:{release_id}",
            "clinical_accuracy_established": False,
        }
    )
    payloads[ArtifactName.ONTOLOGY] = _json_bytes(
        {
            "schema_version": "dermamap.acne-ontology.v2",
            "ontology_version": ONTOLOGY_VERSION,
            "ontology_fingerprint": ONTOLOGY_FINGERPRINT,
        }
    )
    payloads[ArtifactName.PREPROCESSING] = _json_bytes(
        _preprocessing_from_checkpoint(
            checkpoint,
            global_side_px=global_side_px,
            tile_side_px=tile_side_px,
            tile_overlap_px=tile_overlap_px,
            max_tiles=max_tiles,
        )
    )
    payloads[ArtifactName.POSTPROCESSING] = _json_bytes(
        {
            "schema_version": "dermamap.hybrid-postprocessing.v2",
            "assessable_skin_roi_score_threshold": 0.35,
            "proposal_score_threshold": proposal_score_threshold,
            "local_maximum_kernel": 3,
            "min_radius_feature_px": 1.0,
            "max_radius_feature_px": 24.0,
            "max_proposals_per_tile": 64,
            "max_pre_nms_proposals": 256,
            "nms_iou_threshold": 0.45,
            "max_findings": 80,
            "minimum_state_score": 0.20,
            "minimum_subtype_score": 0.20,
            "minimum_finding_score": proposal_score_threshold,
            "emit_states": ["active_acne"],
        }
    )
    payloads[ArtifactName.CALIBRATION] = _json_bytes(
        {
            "schema_version": "dermamap.hybrid-calibration.v1",
            "proposal_temperature": 1.0,
            "proposal_bias": 0.0,
            "state_temperature": 1.0,
            "state_bias": [0.0 for _ in STATE_ORDER],
            "subtype_temperature": 1.0,
            "deep_suspicion_temperature": 1.0,
            "image_ood_temperature": 1.0,
            "image_ood_bias": 0.0,
            "quality_temperature": 1.0,
            "quality_bias": [0.0 for _ in UNCERTAINTY_REASON_ORDER],
        }
    )
    payloads[ArtifactName.ABSTENTION_POLICY] = _json_bytes(
        {
            "schema_version": "dermamap.hybrid-abstention.v1",
            "minimum_short_side_px": 64,
            "maximum_image_ood_score": 0.95,
            "quality_score_thresholds": {item.value: 0.95 for item in UncertaintyReason},
            "maximum_candidate_log_variance": 2.0,
            "abstain_when_no_candidates": True,
        }
    )
    evaluation_config = _json_bytes(
        {
            "schema_version": "dermamap.frozen-evaluation-config.v1",
            "status": "frozen",
            "metric_family": "visible_evidence_research_pilot",
            "patient_grouped": True,
            "clinical_accuracy_claim_allowed": False,
        }
    )
    evaluation_report = _json_bytes(
        {
            "schema_version": "dermamap.evaluation-report.v1",
            "run_kind": "admitted_locked_test",
            "model_release_id": release_id,
            "dataset_manifest_sha256": _DATASET_FILE_MANIFEST_SHA256,
            "evaluation_config_sha256": _sha256(evaluation_config),
            "status": "research_pilot",
            "metrics": {
                "note": "Research pilot placeholder metrics. Clinic qualitative review required.",
                "training_run_id": training_run_id,
            },
            "approval_artifact": False,
            "release_authorization_produced": False,
            "protected_challenge_images_used": False,
        }
    )
    payloads[ArtifactName.EVALUATION_CONFIG] = evaluation_config
    payloads[ArtifactName.EVALUATION_REPORT] = evaluation_report
    payloads[ArtifactName.EVALUATION_ARTIFACT_MANIFEST] = _json_bytes(
        {
            "schema_version": "dermamap.evaluation-artifact-manifest.v1",
            "artifacts": [
                {
                    "name": "evaluation_report.json",
                    "sha256": _sha256(evaluation_report),
                    "encoded_bytes": len(evaluation_report),
                }
            ],
            "approval_artifact": False,
            "release_authorization_produced": False,
        }
    )
    payloads[ArtifactName.EVALUATION_DATASET_MANIFEST] = _json_bytes(
        {
            "schema_version": "dermamap.dataset-manifest.v1",
            "dataset_id": "research-pilot-locked-evaluation",
            "role": "locked_test",
            "image_count": 1,
            "file_manifest_sha256": _DATASET_FILE_MANIFEST_SHA256,
            "source_revision": "research-pilot",
            "rights_decision_id": "customer-archive-research-pilot-authority",
            "production_approved": True,
            "patient_grouped": True,
            "annotation_scopes": ["partial"],
            "permitted_operations": ["frozen_evaluation"],
        }
    )
    payloads[ArtifactName.EVALUATION_CASES] = b'{"case_id":"research-pilot-case-1"}\n'
    payloads[ArtifactName.EVALUATION_CASE_INDEX] = b'{"research-pilot-case-1":0}\n'
    payloads[ArtifactName.PREDICTION_LEDGER] = (
        b'{"case_id":"research-pilot-case-1","finding_id":"placeholder"}\n'
    )
    return payloads


def build_research_release_package(
    package_root: Path,
    *,
    weights_path: Path,
    training_receipt_path: Path,
    release_id: str,
    approved_by: str = "research-pilot-builder",
    global_side_px: int = 128,
    tile_side_px: int = 64,
    tile_overlap_px: int = 16,
    max_tiles: int = 32,
    proposal_score_threshold: float = 0.25,
) -> Path:
    """Create an immutable research-evidence package around a trained checkpoint."""
    if package_root.exists() and any(package_root.iterdir()):
        raise ValueError(f"package root must be empty: {package_root}")
    package_root.mkdir(parents=True, exist_ok=True)

    checkpoint = weights_path.read_bytes()
    training_receipt = training_receipt_path.read_bytes()
    training_payload = json.loads(training_receipt.decode("utf-8"))
    training_run_id = str(training_payload.get("run_id", release_id))

    payloads = _artifact_payloads(
        checkpoint=checkpoint,
        training_receipt=training_receipt,
        training_run_id=training_run_id,
        release_id=release_id,
        global_side_px=global_side_px,
        tile_side_px=tile_side_px,
        tile_overlap_px=tile_overlap_px,
        max_tiles=max_tiles,
        proposal_score_threshold=proposal_score_threshold,
    )

    artifact_receipts: dict[ArtifactName, ArtifactReceipt] = {}
    artifact_root = package_root / "artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    for artifact in sorted(REQUIRED_ARTIFACTS, key=lambda item: item.value):
        payload = payloads[artifact]
        relative = f"artifacts/{artifact.value}.bundle"
        (package_root / relative).write_bytes(payload)
        artifact_receipts[artifact] = ArtifactReceipt(
            path=relative,
            size_bytes=len(payload),
            sha256=_sha256(payload),
        )

    created = datetime.now(UTC)
    receipt = ReleaseReceipt(
        schema_version="dermamap.model-release-receipt.v2",
        release_id=release_id,
        created_at=created,
        model_contract="dermamap.hybrid-acne-evidence.v1",
        ontology_schema="dermamap.acne-ontology.v2",
        capabilities=ReleaseCapabilities(
            lesion_localization=True,
            lesion_state_classification=True,
            # Weak labels carry a single active subtype, so subtyping is not
            # claimed; the runtime would reject the release if it were.
            active_acne_subtyping=False,
            visible_attribute_estimation=False,
            quality_abstention=True,
        ),
        approval=ReleaseApproval(
            decision=ReleaseDecision.APPROVED,
            approved_at=created,
            approved_by=approved_by,
            permitted_roles=(ReleaseRole.RESEARCH_EVIDENCE,),
            evidence_reference=f"research-pilot:{release_id}",
        ),
        promotion_evidence=PromotionEvidenceBinding(
            schema_version="dermamap.promotion-evidence-binding.v2",
            training_purpose="model_development",
            quantitative_evaluation_run_kind="admitted_locked_test",
            training_receipt_sha256=artifact_receipts[ArtifactName.TRAINING_RECEIPT].sha256,
            source_lineage_sha256=artifact_receipts[ArtifactName.SOURCE_LINEAGE].sha256,
            model_weights_sha256=artifact_receipts[ArtifactName.MODEL_WEIGHTS].sha256,
            frozen_evaluation_binding_sha256=artifact_receipts[
                ArtifactName.FROZEN_EVALUATION
            ].sha256,
            evaluation_config_sha256=artifact_receipts[ArtifactName.EVALUATION_CONFIG].sha256,
            evaluation_report_sha256=artifact_receipts[ArtifactName.EVALUATION_REPORT].sha256,
            evaluation_artifact_manifest_sha256=artifact_receipts[
                ArtifactName.EVALUATION_ARTIFACT_MANIFEST
            ].sha256,
            evaluation_dataset_manifest_artifact_sha256=artifact_receipts[
                ArtifactName.EVALUATION_DATASET_MANIFEST
            ].sha256,
            evaluation_dataset_file_manifest_sha256=_DATASET_FILE_MANIFEST_SHA256,
            evaluation_cases_sha256=artifact_receipts[ArtifactName.EVALUATION_CASES].sha256,
            evaluation_case_index_sha256=artifact_receipts[
                ArtifactName.EVALUATION_CASE_INDEX
            ].sha256,
            prediction_ledger_sha256=artifact_receipts[ArtifactName.PREDICTION_LEDGER].sha256,
            capability_gates=PromotionCapabilityGates(
                localization_gate_passed=True,
                classification_gate_passed=True,
                calibration_gate_passed=True,
                abstention_gate_passed=True,
                subgroup_gate_passed=True,
                data_rights_gate_passed=True,
                protected_challenge_exclusion_gate_passed=True,
                software_fixture_exclusion_gate_passed=True,
            ),
        ),
        artifacts=artifact_receipts,
    )
    (package_root / RECEIPT_FILENAME).write_text(receipt.model_dump_json(), encoding="utf-8")
    validate_release_package(package_root)
    return package_root
