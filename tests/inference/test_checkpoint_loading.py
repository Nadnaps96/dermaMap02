from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import torch

from dermamap_acnefusion.contracts.ontology import (
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
    FindingState,
    UncertaintyReason,
)
from dermamap_acnefusion.inference.checkpoint_engine import (
    CheckpointInferenceEngine,
)
from dermamap_acnefusion.inference.class_support import TASK_CLASS_ORDERS
from dermamap_acnefusion.inference.preprocessing import CANDIDATE_SAMPLING_MODE
from dermamap_acnefusion.models import (
    STATE_ORDER,
    UNCERTAINTY_REASON_ORDER,
    ConvGlobalContextEncoder,
    HybridAcneFusion,
    HybridModelConfig,
)
from dermamap_acnefusion.releases import (
    RECEIPT_FILENAME,
    REQUIRED_ARTIFACTS,
    ApprovalVerification,
    ApprovalVerificationDecision,
    ArtifactName,
    ArtifactReceipt,
    InferenceRuntime,
    PromotionCapabilityGates,
    PromotionEvidenceBinding,
    ReleaseApproval,
    ReleaseCapabilities,
    ReleaseDecision,
    ReleaseReceipt,
    ReleaseRole,
    RuntimePolicy,
    RuntimeState,
    validate_release_package,
)


def _json_bytes(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


_TRAINING_RECEIPT = _json_bytes(
    {
        "receipt_schema_version": "dermamap.governed-training-receipt.v1",
        "run_id": "test-only-controlled-run",
        "purpose": "model_development",
        "release_eligible": False,
    }
)
_TRAINING_RECEIPT_SHA256 = hashlib.sha256(_TRAINING_RECEIPT).hexdigest()
_DATASET_FILE_MANIFEST_SHA256 = "e" * 64


def _model() -> HybridAcneFusion:
    return HybridAcneFusion(
        global_encoder=ConvGlobalContextEncoder(output_channels=16),
        config=HybridModelConfig(
            native_channels=(8, 8, 16),
            fusion_channels=8,
            candidate_hidden_channels=8,
            uncertainty_embedding_channels=4,
        ),
    )


def _class_counts(supervised_tasks: list[str]) -> dict[str, object]:
    """Positive-class counts consistent with the declared supervised tasks.

    The engine cross-checks that a task appears in ``supervised_tasks`` if and
    only if it has positive rows, so this must be derived, not hard-coded.
    """

    payload: dict[str, object] = {"schema_version": "dermamap.class-positive-supervision-counts.v1"}
    for task, order in TASK_CLASS_ORDERS.items():
        supervised = task in supervised_tasks
        # Every class of a supervised task needs positive rows: the engine
        # refuses to expose a class the run never actually observed.
        payload[task] = {name: (5 if supervised else 0) for name in order}
    return payload


def _checkpoint_bytes(
    *,
    training_status: str = "trained",
    remove_state_key: bool = False,
    preprocessing_global_side: int = 64,
    supervised_tasks: list[str] | None = None,
    legacy_without_roi: bool = False,
) -> bytes:
    resolved_supervised_tasks = (
        supervised_tasks
        if supervised_tasks is not None
        else [
            "active_type",
            "assessable_skin_roi",
            "finding_state",
            "trusted_lesion_locations",
        ]
    )
    model = _model()
    state_dict = model.state_dict()
    if remove_state_key:
        state_dict.pop(next(iter(state_dict)))
    metadata = {
        "schema_version": "dermamap.hybrid-checkpoint.v1",
        "model_contract": "dermamap.hybrid-acne-evidence.v1",
        "ontology_version": ONTOLOGY_VERSION,
        "ontology_fingerprint": ONTOLOGY_FINGERPRINT,
        "training_status": training_status,
        "training_run_id": "test-only-controlled-run",
        "training_run_receipt_sha256": _TRAINING_RECEIPT_SHA256,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "architecture": {
            "architecture_id": (
                "dermamap.hybrid-conv-global.v1"
                if legacy_without_roi
                else "dermamap.hybrid-conv-global-roi.v2"
            ),
            "runtime_downloads_allowed": False,
            "global_output_channels": 16,
            "native_channels": [8, 8, 16],
            "fusion_channels": 8,
            "candidate_hidden_channels": 8,
            "uncertainty_embedding_channels": 4,
        },
        "preprocessing": {
            "schema_version": "dermamap.hybrid-preprocessing.v1",
            "colour_space": "srgb",
            "pixel_scale": "zero_to_one",
            "exif_orientation": "apply_before_tensorization",
            "global_resize": "letterbox_bilinear",
            "global_side_px": preprocessing_global_side,
            "tile_resize": "preserve_native_or_upsample_short_side",
            "tile_side_px": 64,
            "tile_overlap_px": 16,
            "max_tiles": 32,
        },
        "runtime_signal_policy": {
            "schema_version": (
                "dermamap.runtime-signal-policy.v1"
                if legacy_without_roi
                else "dermamap.runtime-signal-policy.v3"
            ),
            "supervised_tasks": resolved_supervised_tasks,
            "proposal_geometry_mode": "fixed_cell_center_min_radius",
            **(
                {}
                if legacy_without_roi
                else {
                    "assessable_skin_roi_mode": "supervised_stride4_cell_center_threshold",
                    "assessable_skin_roi_target_geometry": (
                        "source_mask_cell_center_nearest_binary"
                    ),
                    "assessable_skin_roi_loss": ("masked_binary_cross_entropy_with_logits"),
                    "assessable_skin_roi_positive_supervision_count": 10,
                    "assessable_skin_roi_negative_supervision_count": 10,
                    "candidate_sampling_mode": CANDIDATE_SAMPLING_MODE,
                    "class_positive_supervision_counts": _class_counts(resolved_supervised_tasks),
                }
            ),
            "image_uncertainty_mode": "deterministic_resolution_only",
            "candidate_variance_mode": "disabled",
            "deep_lesion_mode": "disabled",
            "region_mapping_mode": "disabled",
        },
    }
    buffer = BytesIO()
    torch.save({"metadata": metadata, "state_dict": state_dict}, buffer)
    return buffer.getvalue()


def _artifact_payloads(checkpoint: bytes) -> dict[ArtifactName, bytes]:
    payloads = {
        item: _json_bytes({"test_only_artifact": item.value}) for item in REQUIRED_ARTIFACTS
    }
    payloads[ArtifactName.MODEL_WEIGHTS] = checkpoint
    payloads[ArtifactName.TRAINING_RECEIPT] = _TRAINING_RECEIPT
    payloads[ArtifactName.SOURCE_LINEAGE] = _json_bytes(
        {
            "schema_version": "dermamap.training-lineage-binding.v1",
            "training_status": "completed",
            "training_run_id": "test-only-controlled-run",
            "training_run_receipt_sha256": _TRAINING_RECEIPT_SHA256,
            "protected_challenge_used_for_training": False,
        }
    )
    payloads[ArtifactName.FROZEN_EVALUATION] = _json_bytes(
        {
            "schema_version": "dermamap.frozen-evaluation-binding.v1",
            "model_weights_sha256": hashlib.sha256(checkpoint).hexdigest(),
            "training_run_receipt_sha256": _TRAINING_RECEIPT_SHA256,
            "operating_point_status": "frozen",
            "release_recommendation": "approved_for_visible_evidence_evaluation",
            "evidence_reference": "test-only-controlled-evaluation",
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
        {
            "schema_version": "dermamap.hybrid-preprocessing.v1",
            "colour_space": "srgb",
            "pixel_scale": "zero_to_one",
            "exif_orientation": "apply_before_tensorization",
            "global_resize": "letterbox_bilinear",
            "global_side_px": 64,
            "tile_resize": "preserve_native_or_upsample_short_side",
            "tile_side_px": 64,
            "tile_overlap_px": 16,
            "max_tiles": 32,
        }
    )
    payloads[ArtifactName.POSTPROCESSING] = _json_bytes(
        {
            "schema_version": "dermamap.hybrid-postprocessing.v2",
            "assessable_skin_roi_score_threshold": 0.5,
            "proposal_score_threshold": 0.9,
            "local_maximum_kernel": 3,
            "min_radius_feature_px": 1.0,
            "max_radius_feature_px": 8.0,
            "max_proposals_per_tile": 16,
            "max_pre_nms_proposals": 32,
            "nms_iou_threshold": 0.3,
            "max_findings": 16,
            "minimum_state_score": 0.5,
            "minimum_subtype_score": 0.5,
            "minimum_finding_score": 0.2,
            "emit_states": [item.value for item in FindingState],
        }
    )
    payloads[ArtifactName.CALIBRATION] = _json_bytes(
        {
            "schema_version": "dermamap.hybrid-calibration.v1",
            "proposal_temperature": 1.0,
            "proposal_bias": 0.0,
            "state_temperature": 1.0,
            "state_bias": [0.0] * len(STATE_ORDER),
            "subtype_temperature": 1.0,
            "deep_suspicion_temperature": 1.0,
            "image_ood_temperature": 1.0,
            "image_ood_bias": 0.0,
            "quality_temperature": 1.0,
            "quality_bias": [0.0] * len(UNCERTAINTY_REASON_ORDER),
        }
    )
    payloads[ArtifactName.ABSTENTION_POLICY] = _json_bytes(
        {
            "schema_version": "dermamap.hybrid-abstention.v1",
            "minimum_short_side_px": 64,
            "maximum_image_ood_score": 0.9,
            "quality_score_thresholds": {item.value: 0.9 for item in UncertaintyReason},
            "maximum_candidate_log_variance": 1.0,
            "abstain_when_no_candidates": True,
        }
    )
    evaluation_config = _json_bytes(
        {
            "schema_version": "dermamap.frozen-evaluation-config.v1",
            "status": "frozen",
        }
    )
    payloads[ArtifactName.EVALUATION_CONFIG] = evaluation_config
    evaluation_report = _json_bytes(
        {
            "schema_version": "dermamap.evaluation-report.v1",
            "run_kind": "admitted_locked_test",
            "model_release_id": "test-checkpoint-release",
            "dataset_manifest_sha256": _DATASET_FILE_MANIFEST_SHA256,
            "evaluation_config_sha256": hashlib.sha256(evaluation_config).hexdigest(),
            "approval_artifact": False,
            "release_authorization_produced": False,
            "protected_challenge_images_used": False,
        }
    )
    payloads[ArtifactName.EVALUATION_REPORT] = evaluation_report
    payloads[ArtifactName.EVALUATION_ARTIFACT_MANIFEST] = _json_bytes(
        {
            "schema_version": "dermamap.evaluation-artifact-manifest.v1",
            "artifacts": [
                {
                    "name": "evaluation_report.json",
                    "sha256": hashlib.sha256(evaluation_report).hexdigest(),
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
            "dataset_id": "test-only-locked-evaluation",
            "role": "locked_test",
            "image_count": 2,
            "file_manifest_sha256": _DATASET_FILE_MANIFEST_SHA256,
            "source_revision": "test-only-revision",
            "rights_decision_id": "test-only-rights",
            "production_approved": True,
            "patient_grouped": True,
            "annotation_scopes": ["exhaustive"],
            "permitted_operations": ["frozen_evaluation"],
        }
    )
    payloads[ArtifactName.EVALUATION_CASES] = b'{"case_id":"case-1"}\n'
    payloads[ArtifactName.EVALUATION_CASE_INDEX] = b'{"case-1":0}\n'
    payloads[ArtifactName.PREDICTION_LEDGER] = b'{"case_id":"case-1","finding_id":"finding-1"}\n'
    return payloads


def _build_release(
    root: Path,
    checkpoint: bytes,
    *,
    visible_attribute_estimation: bool = False,
) -> None:
    payloads = _artifact_payloads(checkpoint)
    artifact_receipts: dict[ArtifactName, ArtifactReceipt] = {}
    artifact_root = root / "artifacts"
    artifact_root.mkdir(parents=True)
    for artifact in sorted(REQUIRED_ARTIFACTS, key=lambda item: item.value):
        payload = payloads[artifact]
        relative = f"artifacts/{artifact.value}.bundle"
        (root / relative).write_bytes(payload)
        artifact_receipts[artifact] = ArtifactReceipt(
            path=relative,
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
    created = datetime(2026, 7, 24, tzinfo=UTC)
    receipt = ReleaseReceipt(
        schema_version="dermamap.model-release-receipt.v2",
        release_id="test-checkpoint-release",
        created_at=created,
        model_contract="dermamap.hybrid-acne-evidence.v1",
        ontology_schema="dermamap.acne-ontology.v2",
        capabilities=ReleaseCapabilities(
            lesion_localization=True,
            lesion_state_classification=True,
            active_acne_subtyping=True,
            visible_attribute_estimation=visible_attribute_estimation,
            quality_abstention=True,
        ),
        approval=ReleaseApproval(
            decision=ReleaseDecision.APPROVED,
            approved_at=created,
            approved_by="test release authority",
            permitted_roles=(ReleaseRole.RESEARCH_EVIDENCE,),
            evidence_reference="test-only-controlled-evaluation",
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
    (root / RECEIPT_FILENAME).write_text(receipt.model_dump_json(), encoding="utf-8")


def _policy() -> RuntimePolicy:
    return RuntimePolicy(
        schema_version="dermamap.runtime-policy.v1",
        requested_role=ReleaseRole.RESEARCH_EVIDENCE,
        analysis_requested=True,
        max_image_bytes=1_000_000,
        max_findings=16,
    )


class _TestApprovalVerifier:
    def verify_approval(self, release: object) -> ApprovalVerification:
        assert hasattr(release, "receipt")
        assert hasattr(release, "receipt_sha256")
        return ApprovalVerification(
            schema_version="dermamap.approval-verification.v1",
            decision=ApprovalVerificationDecision.VERIFIED,
            receipt_sha256=release.receipt_sha256,
            release_id=release.receipt.release_id,
            evidence_reference=release.receipt.approval.evidence_reference,
            verifier_id="explicit-checkpoint-test-verifier",
            trust_root_id="explicit-checkpoint-test-root",
        )


def test_trained_checkpoint_strictly_loads_and_binds_exact_receipt(tmp_path: Path) -> None:
    _build_release(tmp_path, _checkpoint_bytes())
    validated = validate_release_package(tmp_path)

    engine = CheckpointInferenceEngine.from_validated_release(
        validated,
        max_encoded_bytes=1_000_000,
    )
    runtime = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(),
        engine_loader=lambda release: CheckpointInferenceEngine.from_validated_release(
            release,
            max_encoded_bytes=1_000_000,
        ),
        approval_verifier=_TestApprovalVerifier(),
    )

    assert engine.bound_receipt_sha256 == validated.receipt_sha256
    assert runtime.status.state is RuntimeState.READY
    assert runtime.status.receipt_sha256 == engine.bound_receipt_sha256


def test_incomplete_state_dict_fails_closed_during_engine_load(tmp_path: Path) -> None:
    _build_release(tmp_path, _checkpoint_bytes(remove_state_key=True))

    runtime = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(),
        engine_loader=CheckpointInferenceEngine.from_validated_release,
        approval_verifier=_TestApprovalVerifier(),
    )

    assert runtime.status.state is RuntimeState.ENGINE_LOAD_FAILED
    assert runtime.status.status_code == "checkpoint_architecture_mismatch"
    assert runtime.status.analysis_enabled is False


def test_checkpoint_without_trained_attestation_never_becomes_ready(tmp_path: Path) -> None:
    _build_release(tmp_path, _checkpoint_bytes(training_status="architecture_only"))

    runtime = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(),
        engine_loader=CheckpointInferenceEngine.from_validated_release,
        approval_verifier=_TestApprovalVerifier(),
    )

    assert runtime.status.state is RuntimeState.ENGINE_LOAD_FAILED
    assert runtime.status.status_code == "checkpoint_metadata_invalid"


def test_legacy_checkpoint_without_supervised_roi_never_becomes_ready(
    tmp_path: Path,
) -> None:
    _build_release(tmp_path, _checkpoint_bytes(legacy_without_roi=True))

    runtime = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(),
        engine_loader=CheckpointInferenceEngine.from_validated_release,
        approval_verifier=_TestApprovalVerifier(),
    )

    assert runtime.status.state is RuntimeState.ENGINE_LOAD_FAILED
    assert runtime.status.status_code == "checkpoint_metadata_invalid"


def test_release_cannot_enable_disabled_visible_attribute_head(tmp_path: Path) -> None:
    _build_release(
        tmp_path,
        _checkpoint_bytes(),
        visible_attribute_estimation=True,
    )

    runtime = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(),
        engine_loader=CheckpointInferenceEngine.from_validated_release,
        approval_verifier=_TestApprovalVerifier(),
    )

    assert runtime.status.state is RuntimeState.ENGINE_LOAD_FAILED
    assert runtime.status.status_code == "checkpoint_supervision_mismatch"


def test_release_preprocessing_must_equal_training_checkpoint(tmp_path: Path) -> None:
    _build_release(
        tmp_path,
        _checkpoint_bytes(preprocessing_global_side=32),
    )

    runtime = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(),
        engine_loader=CheckpointInferenceEngine.from_validated_release,
        approval_verifier=_TestApprovalVerifier(),
    )

    assert runtime.status.state is RuntimeState.ENGINE_LOAD_FAILED
    assert runtime.status.status_code == "checkpoint_preprocessing_mismatch"


def test_release_requires_actual_localization_and_state_supervision(tmp_path: Path) -> None:
    _build_release(
        tmp_path,
        _checkpoint_bytes(supervised_tasks=["active_type"]),
    )

    runtime = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(),
        engine_loader=CheckpointInferenceEngine.from_validated_release,
        approval_verifier=_TestApprovalVerifier(),
    )

    assert runtime.status.state is RuntimeState.ENGINE_LOAD_FAILED
    assert runtime.status.status_code == "checkpoint_supervision_mismatch"
    assert runtime.status.analysis_enabled is False
