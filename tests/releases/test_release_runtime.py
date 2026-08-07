from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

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
    ReleaseValidationError,
    RuntimePolicy,
    RuntimeState,
    RuntimeUnavailableError,
    validate_release_package,
)


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _policy(*, enabled: bool = False, role: ReleaseRole | None = None) -> RuntimePolicy:
    return RuntimePolicy(
        schema_version="dermamap.runtime-policy.v1",
        requested_role=role or ReleaseRole.RESEARCH_EVIDENCE,
        analysis_requested=enabled,
        max_image_bytes=1_024,
        max_findings=50,
    )


def _build_package(
    root: Path,
    *,
    decision: ReleaseDecision = ReleaseDecision.APPROVED,
    roles: tuple[ReleaseRole, ...] = (ReleaseRole.RESEARCH_EVIDENCE,),
    training_purpose: str = "model_development",
    random_promotion_artifacts: bool = False,
) -> ReleaseReceipt:
    release_id = "test-release-001"
    evidence_reference = "test-only-evaluation-receipt"
    weights = b"test-only-model-weights"
    training_receipt = json.dumps(
        {
            "receipt_schema_version": "dermamap.governed-training-receipt.v1",
            "run_id": "test-governed-training-run",
            "purpose": training_purpose,
            "release_eligible": False,
        },
        sort_keys=True,
    ).encode()
    training_receipt_sha256 = _digest(training_receipt)
    evaluation_config = json.dumps(
        {
            "schema_version": "dermamap.frozen-evaluation-config.v1",
            "status": "frozen",
        },
        sort_keys=True,
    ).encode()
    evaluation_config_sha256 = _digest(evaluation_config)
    dataset_file_manifest_sha256 = "d" * 64
    evaluation_report = json.dumps(
        {
            "schema_version": "dermamap.evaluation-report.v1",
            "run_kind": "admitted_locked_test",
            "model_release_id": release_id,
            "dataset_manifest_sha256": dataset_file_manifest_sha256,
            "evaluation_config_sha256": evaluation_config_sha256,
            "approval_artifact": False,
            "release_authorization_produced": False,
            "protected_challenge_images_used": False,
        },
        sort_keys=True,
    ).encode()
    evaluation_report_sha256 = _digest(evaluation_report)
    payloads: dict[ArtifactName, bytes] = {
        name: f"test-only-{name.value}".encode() for name in REQUIRED_ARTIFACTS
    }
    payloads.update(
        {
            ArtifactName.MODEL_WEIGHTS: weights,
            ArtifactName.TRAINING_RECEIPT: training_receipt,
            ArtifactName.SOURCE_LINEAGE: json.dumps(
                {
                    "schema_version": "dermamap.training-lineage-binding.v1",
                    "training_status": "completed",
                    "training_run_id": "test-governed-training-run",
                    "training_run_receipt_sha256": training_receipt_sha256,
                    "protected_challenge_used_for_training": False,
                },
                sort_keys=True,
            ).encode(),
            ArtifactName.FROZEN_EVALUATION: json.dumps(
                {
                    "schema_version": "dermamap.frozen-evaluation-binding.v1",
                    "model_weights_sha256": _digest(weights),
                    "training_run_receipt_sha256": training_receipt_sha256,
                    "operating_point_status": "frozen",
                    "release_recommendation": ("approved_for_visible_evidence_evaluation"),
                    "evidence_reference": evidence_reference,
                    "clinical_accuracy_established": False,
                },
                sort_keys=True,
            ).encode(),
            ArtifactName.EVALUATION_CONFIG: evaluation_config,
            ArtifactName.EVALUATION_REPORT: evaluation_report,
            ArtifactName.EVALUATION_ARTIFACT_MANIFEST: json.dumps(
                {
                    "schema_version": "dermamap.evaluation-artifact-manifest.v1",
                    "artifacts": [
                        {
                            "name": "evaluation_report.json",
                            "sha256": evaluation_report_sha256,
                            "encoded_bytes": len(evaluation_report),
                        }
                    ],
                    "approval_artifact": False,
                    "release_authorization_produced": False,
                },
                sort_keys=True,
            ).encode(),
            ArtifactName.EVALUATION_DATASET_MANIFEST: json.dumps(
                {
                    "schema_version": "dermamap.dataset-manifest.v1",
                    "dataset_id": "test-locked-evaluation",
                    "role": "locked_test",
                    "image_count": 2,
                    "file_manifest_sha256": dataset_file_manifest_sha256,
                    "source_revision": "test-source-revision",
                    "rights_decision_id": "test-rights-decision",
                    "production_approved": True,
                    "patient_grouped": True,
                    "annotation_scopes": ["exhaustive"],
                    "permitted_operations": ["frozen_evaluation"],
                },
                sort_keys=True,
            ).encode(),
            ArtifactName.EVALUATION_CASES: b'{"case_id":"case-1"}\n',
            ArtifactName.EVALUATION_CASE_INDEX: b'{"case-1":0}\n',
            ArtifactName.PREDICTION_LEDGER: b'{"case_id":"case-1","finding_id":"f-1"}\n',
        }
    )
    if random_promotion_artifacts:
        payloads[ArtifactName.TRAINING_RECEIPT] = b"random-checksum-valid-bytes"

    artifacts: dict[ArtifactName, ArtifactReceipt] = {}
    artifact_root = root / "artifacts"
    artifact_root.mkdir(parents=True)
    for name in sorted(REQUIRED_ARTIFACTS, key=lambda item: item.value):
        payload = payloads[name]
        relative_path = f"artifacts/{name.value}.bundle"
        (root / relative_path).write_bytes(payload)
        artifacts[name] = ArtifactReceipt(
            path=relative_path,
            size_bytes=len(payload),
            sha256=_digest(payload),
        )
    receipt = ReleaseReceipt(
        schema_version="dermamap.model-release-receipt.v2",
        release_id=release_id,
        created_at=datetime(2026, 7, 24, tzinfo=UTC),
        model_contract="dermamap.hybrid-acne-evidence.v1",
        ontology_schema="dermamap.acne-ontology.v2",
        capabilities=ReleaseCapabilities(
            lesion_localization=True,
            lesion_state_classification=True,
            quality_abstention=True,
        ),
        approval=ReleaseApproval(
            decision=decision,
            approved_at=datetime(2026, 7, 24, tzinfo=UTC),
            approved_by="test release authority",
            permitted_roles=roles if decision is ReleaseDecision.APPROVED else (),
            evidence_reference=evidence_reference,
        ),
        promotion_evidence=PromotionEvidenceBinding(
            schema_version="dermamap.promotion-evidence-binding.v2",
            training_purpose="model_development",
            quantitative_evaluation_run_kind="admitted_locked_test",
            training_receipt_sha256=artifacts[ArtifactName.TRAINING_RECEIPT].sha256,
            source_lineage_sha256=artifacts[ArtifactName.SOURCE_LINEAGE].sha256,
            model_weights_sha256=artifacts[ArtifactName.MODEL_WEIGHTS].sha256,
            frozen_evaluation_binding_sha256=artifacts[ArtifactName.FROZEN_EVALUATION].sha256,
            evaluation_config_sha256=artifacts[ArtifactName.EVALUATION_CONFIG].sha256,
            evaluation_report_sha256=artifacts[ArtifactName.EVALUATION_REPORT].sha256,
            evaluation_artifact_manifest_sha256=artifacts[
                ArtifactName.EVALUATION_ARTIFACT_MANIFEST
            ].sha256,
            evaluation_dataset_manifest_artifact_sha256=artifacts[
                ArtifactName.EVALUATION_DATASET_MANIFEST
            ].sha256,
            evaluation_dataset_file_manifest_sha256=dataset_file_manifest_sha256,
            evaluation_cases_sha256=artifacts[ArtifactName.EVALUATION_CASES].sha256,
            evaluation_case_index_sha256=artifacts[ArtifactName.EVALUATION_CASE_INDEX].sha256,
            prediction_ledger_sha256=artifacts[ArtifactName.PREDICTION_LEDGER].sha256,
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
        artifacts=artifacts,
    )
    (root / RECEIPT_FILENAME).write_text(
        receipt.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return receipt


class _TestApprovalVerifier:
    """Explicit test double; production has no implicit verifier."""

    def __init__(
        self,
        *,
        decision: ApprovalVerificationDecision = ApprovalVerificationDecision.VERIFIED,
        receipt_sha256: str | None = None,
    ) -> None:
        self._decision = decision
        self._receipt_sha256 = receipt_sha256

    def verify_approval(self, release: object) -> ApprovalVerification:
        assert hasattr(release, "receipt")
        assert hasattr(release, "receipt_sha256")
        return ApprovalVerification(
            schema_version="dermamap.approval-verification.v1",
            decision=self._decision,
            receipt_sha256=self._receipt_sha256 or release.receipt_sha256,
            release_id=release.receipt.release_id,
            evidence_reference=release.receipt.approval.evidence_reference,
            verifier_id=(
                "explicit-test-verifier"
                if self._decision is ApprovalVerificationDecision.VERIFIED
                else None
            ),
            trust_root_id=(
                "explicit-test-trust-root"
                if self._decision is ApprovalVerificationDecision.VERIFIED
                else None
            ),
            reason_code=(
                None
                if self._decision is ApprovalVerificationDecision.VERIFIED
                else "test_verification_refused"
            ),
        )


class _Engine:
    def __init__(self, receipt_sha256: str, result: dict[str, object] | None = None) -> None:
        self._receipt_sha256 = receipt_sha256
        self._result = result or {
            "findings": [{"finding_id": "candidate-1", "state": "uncertain"}],
            "abstained": False,
            "abstention_reasons": [],
        }

    @property
    def bound_receipt_sha256(self) -> str:
        return self._receipt_sha256

    def analyze(self, image_bytes: bytes) -> dict[str, object]:
        assert image_bytes
        return self._result


def test_complete_package_validates_and_artifact_is_reverified(tmp_path: Path) -> None:
    receipt = _build_package(tmp_path)
    release = validate_release_package(tmp_path)

    assert release.receipt.release_id == "test-release-001"
    assert len(release.receipt_sha256) == 64
    expected = (tmp_path / receipt.artifacts[ArtifactName.ONTOLOGY].path).read_bytes()
    assert release.read_verified_artifact(ArtifactName.ONTOLOGY) == expected


def test_point_of_use_read_rejects_same_length_mutation(tmp_path: Path) -> None:
    receipt = _build_package(tmp_path)
    release = validate_release_package(tmp_path)
    artifact = receipt.artifacts[ArtifactName.ONTOLOGY]
    (tmp_path / artifact.path).write_bytes(b"x" * artifact.size_bytes)

    with pytest.raises(ReleaseValidationError) as raised:
        release.read_verified_artifact(ArtifactName.ONTOLOGY)
    assert raised.value.code in {"artifact_checksum_mismatch", "artifact_changed"}


def test_validated_release_uses_frozen_artifact_index(tmp_path: Path) -> None:
    _build_package(tmp_path)
    release = validate_release_package(tmp_path)
    expected = release.read_verified_artifact(ArtifactName.ONTOLOGY)

    release.receipt.artifacts[ArtifactName.ONTOLOGY] = release.receipt.artifacts[
        ArtifactName.SOURCE_CODE
    ]

    assert release.read_verified_artifact(ArtifactName.ONTOLOGY) == expected


def test_checksum_mismatch_fails_closed(tmp_path: Path) -> None:
    receipt = _build_package(tmp_path)
    artifact = tmp_path / receipt.artifacts[ArtifactName.MODEL_WEIGHTS].path
    artifact.write_bytes(b"tampered-but-not-a-model")

    with pytest.raises(ReleaseValidationError) as raised:
        validate_release_package(tmp_path)
    assert raised.value.code in {"artifact_size_mismatch", "artifact_checksum_mismatch"}


def test_undeclared_file_and_symlink_fail_closed(tmp_path: Path) -> None:
    _build_package(tmp_path)
    (tmp_path / "extra.txt").write_text("not receipt bound", encoding="utf-8")
    with pytest.raises(ReleaseValidationError, match="undeclared"):
        validate_release_package(tmp_path)

    (tmp_path / "extra.txt").unlink()
    target = tmp_path / "artifacts" / "ontology.bundle"
    link = tmp_path / "artifact-link"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are not available on this test filesystem")
    with pytest.raises(ReleaseValidationError) as raised:
        validate_release_package(tmp_path)
    assert raised.value.code == "symlink_forbidden"


def test_parent_traversal_path_is_rejected_by_receipt_schema() -> None:
    payload = {
        "path": str(Path("..") / "outside.bundle"),
        "size_bytes": 10,
        "sha256": "0" * 64,
    }
    with pytest.raises(ValueError, match="portable relative"):
        ArtifactReceipt.model_validate(payload)


def test_locked_clinical_capabilities_cannot_be_enabled() -> None:
    with pytest.raises(ValueError, match="metric depth"):
        ReleaseCapabilities(metric_depth=True)
    with pytest.raises(ValueError, match="treatment recommendation"):
        ReleaseCapabilities(treatment_recommendation=True)
    with pytest.raises(ValueError, match="clinical diagnosis"):
        ReleaseCapabilities(clinical_diagnosis=True)


def test_runtime_status_is_frontend_safe_and_policy_defaults_closed(tmp_path: Path) -> None:
    _build_package(tmp_path)
    unverified = InferenceRuntime.from_package(tmp_path, policy=_policy())
    assert unverified.status.state is RuntimeState.APPROVAL_UNVERIFIED
    assert unverified.status.status_code == "approval_verifier_not_configured"
    assert unverified.status.approval_verified is False

    runtime = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(),
        approval_verifier=_TestApprovalVerifier(),
    )
    payload = runtime.status.model_dump(mode="json")

    assert runtime.status.state is RuntimeState.ANALYSIS_DISABLED
    assert payload["release_loaded"] is True
    assert payload["analysis_enabled"] is False
    assert payload["physical_depth_supported"] is False
    assert payload["treatment_recommendation_supported"] is False
    assert payload["approval_verified"] is True
    assert payload["approval_verifier_id"] == "explicit-test-verifier"
    assert payload["approval_trust_root_id"] == "explicit-test-trust-root"
    assert json.dumps(payload, allow_nan=False)
    with pytest.raises(RuntimeUnavailableError):
        runtime.analyze(b"image")


def test_runtime_rejects_unapproved_role_and_receipt_mismatch(tmp_path: Path) -> None:
    _build_package(tmp_path, roles=(ReleaseRole.CUSTOMER_EVALUATION,))
    wrong_role = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(enabled=True),
        approval_verifier=_TestApprovalVerifier(),
    )
    assert wrong_role.status.state is RuntimeState.ROLE_NOT_APPROVED

    release = validate_release_package(tmp_path)
    mismatch = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(enabled=True, role=ReleaseRole.CUSTOMER_EVALUATION),
        engine=_Engine("f" * 64),
        approval_verifier=_TestApprovalVerifier(),
    )
    assert release.receipt_sha256 != "f" * 64
    assert mismatch.status.state is RuntimeState.ENGINE_RECEIPT_MISMATCH
    assert mismatch.status.analysis_enabled is False


def test_ready_runtime_emits_only_receipt_bound_evidence(tmp_path: Path) -> None:
    _build_package(tmp_path)
    release = validate_release_package(tmp_path)
    runtime = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(enabled=True),
        engine=_Engine(release.receipt_sha256),
        approval_verifier=_TestApprovalVerifier(),
    )

    assert runtime.status.state is RuntimeState.READY
    assert runtime.status.analysis_enabled is True
    result = runtime.analyze(b"encoded-image-placeholder")
    assert result.release_id == release.receipt.release_id
    assert result.receipt_sha256 == release.receipt_sha256
    assert result.findings[0]["state"] == "uncertain"
    assert result.physical_depth_mm is None
    assert result.clinical_diagnosis is None
    assert result.treatment_recommendation is None


def test_engine_cannot_smuggle_clinical_or_non_json_fields(tmp_path: Path) -> None:
    _build_package(tmp_path)
    release = validate_release_package(tmp_path)
    unsafe = _Engine(
        release.receipt_sha256,
        {
            "findings": [{"physical_depth_mm": 2.5}],
            "abstained": False,
            "abstention_reasons": [],
        },
    )
    runtime = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(enabled=True),
        engine=unsafe,
        approval_verifier=_TestApprovalVerifier(),
    )
    with pytest.raises(ValueError, match="invalid evidence"):
        runtime.analyze(b"encoded-image-placeholder")


def test_missing_and_rejected_releases_have_stable_status(tmp_path: Path) -> None:
    missing = InferenceRuntime.from_package(None, policy=_policy(enabled=True))
    assert missing.status.state is RuntimeState.RELEASE_NOT_CONFIGURED
    assert missing.status.release_loaded is False

    _build_package(tmp_path, decision=ReleaseDecision.REJECTED, roles=())
    rejected = InferenceRuntime.from_package(tmp_path, policy=_policy(enabled=True))
    assert rejected.status.state is RuntimeState.RELEASE_REJECTED
    assert rejected.status.release_loaded is True
    assert rejected.status.analysis_enabled is False


def test_unverified_or_mismatched_external_approval_never_reaches_ready(
    tmp_path: Path,
) -> None:
    _build_package(tmp_path)
    release = validate_release_package(tmp_path)
    engine = _Engine(release.receipt_sha256)

    refused = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(enabled=True),
        engine=engine,
        approval_verifier=_TestApprovalVerifier(
            decision=ApprovalVerificationDecision.UNVERIFIED,
        ),
    )
    assert refused.status.state is RuntimeState.APPROVAL_UNVERIFIED
    assert refused.status.analysis_enabled is False

    mismatched = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(enabled=True),
        engine=engine,
        approval_verifier=_TestApprovalVerifier(receipt_sha256="f" * 64),
    )
    assert mismatched.status.state is RuntimeState.APPROVAL_UNVERIFIED
    assert mismatched.status.analysis_enabled is False


def test_software_fixture_and_random_promotion_artifacts_fail_before_verifier(
    tmp_path: Path,
) -> None:
    fixture_root = tmp_path / "fixture"
    fixture_root.mkdir()
    _build_package(fixture_root, training_purpose="software_fixture")
    fixture_runtime = InferenceRuntime.from_package(
        fixture_root,
        policy=_policy(enabled=True),
        approval_verifier=_TestApprovalVerifier(),
    )
    assert fixture_runtime.status.state is RuntimeState.RELEASE_INVALID
    assert fixture_runtime.status.status_code == "promotion_binding_mismatch"

    random_root = tmp_path / "random"
    random_root.mkdir()
    _build_package(random_root, random_promotion_artifacts=True)
    random_runtime = InferenceRuntime.from_package(
        random_root,
        policy=_policy(enabled=True),
        approval_verifier=_TestApprovalVerifier(),
    )
    assert random_runtime.status.state is RuntimeState.RELEASE_INVALID
    assert random_runtime.status.status_code == "promotion_artifact_invalid"


def test_weak_v1_release_receipt_is_rejected(tmp_path: Path) -> None:
    receipt = _build_package(tmp_path)
    payload = receipt.model_dump(mode="json")
    payload["schema_version"] = "dermamap.model-release-receipt.v1"
    (tmp_path / RECEIPT_FILENAME).write_text(json.dumps(payload), encoding="utf-8")

    runtime = InferenceRuntime.from_package(
        tmp_path,
        policy=_policy(enabled=True),
        approval_verifier=_TestApprovalVerifier(),
    )
    assert runtime.status.state is RuntimeState.RELEASE_INVALID
    assert runtime.status.status_code == "receipt_invalid"
