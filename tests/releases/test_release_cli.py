from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from dermamap_acnefusion.releases import (
    RECEIPT_FILENAME,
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
    cli,
)


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _build_package(
    root: Path,
    *,
    decision: ReleaseDecision = ReleaseDecision.APPROVED,
) -> None:
    artifact_root = root / "files"
    artifact_root.mkdir()
    artifacts: dict[ArtifactName, ArtifactReceipt] = {}
    for name in sorted(REQUIRED_ARTIFACTS, key=lambda item: item.value):
        payload = (
            b"arbitrary-opaque-bytes-not-a-tensor"
            if name is ArtifactName.MODEL_WEIGHTS
            else f"test-only-{name.value}".encode()
        )
        relative_path = f"files/{name.value}.bundle"
        (root / relative_path).write_bytes(payload)
        artifacts[name] = ArtifactReceipt(
            path=relative_path,
            size_bytes=len(payload),
            sha256=_digest(payload),
        )

    roles = (
        (ReleaseRole.RESEARCH_EVIDENCE, ReleaseRole.CUSTOMER_EVALUATION)
        if decision is ReleaseDecision.APPROVED
        else ()
    )
    receipt = ReleaseReceipt(
        schema_version="dermamap.model-release-receipt.v2",
        release_id="release-cli-test-001",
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
            permitted_roles=roles,
            evidence_reference="test-only-independent-review",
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
            evaluation_dataset_file_manifest_sha256="d" * 64,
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
    (root / RECEIPT_FILENAME).write_text(receipt.model_dump_json(indent=2), encoding="utf-8")


def test_cli_emits_only_safe_integrity_summary_for_opaque_weights(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _build_package(tmp_path)

    assert cli.main([str(tmp_path)]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert captured.err == ""
    assert payload == {
        "approval_decision": "approved",
        "declared_capabilities": {
            "active_acne_subtyping": False,
            "clinical_diagnosis": False,
            "lesion_localization": True,
            "lesion_state_classification": True,
            "metric_depth": False,
            "quality_abstention": True,
            "scar_region_mapping": False,
            "treatment_recommendation": False,
            "visible_attribute_estimation": False,
        },
        "package_valid": True,
        "permitted_roles": ["customer_evaluation", "research_evidence"],
        "receipt_sha256": payload["receipt_sha256"],
        "release_id": "release-cli-test-001",
        "schema_version": "dermamap.release-validation-summary.v1",
        "validation_scope": "receipt_schema_and_package_integrity_only",
    }
    assert len(payload["receipt_sha256"]) == 64
    assert "approved_by" not in payload
    assert "evidence_reference" not in payload


def test_cli_reports_checksum_valid_rejected_package_as_rejected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _build_package(tmp_path, decision=ReleaseDecision.REJECTED)

    assert cli.main([str(tmp_path)]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["package_valid"] is True
    assert payload["approval_decision"] == "rejected"
    assert payload["permitted_roles"] == []


def test_cli_returns_stable_nonzero_json_for_invalid_package(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _build_package(tmp_path)
    (tmp_path / "files" / "model_weights.bundle").write_bytes(b"tampered")

    assert cli.main([str(tmp_path)]) == cli.INVALID_PACKAGE_EXIT
    captured = capsys.readouterr()
    payload = json.loads(captured.err)

    assert captured.out == ""
    assert payload == {
        "error_code": "artifact_size_mismatch",
        "message": "artifact model_weights does not match its byte-length receipt",
        "package_valid": False,
        "schema_version": "dermamap.release-validation-summary.v1",
        "validation_scope": "receipt_schema_and_package_integrity_only",
    }
    assert str(tmp_path) not in captured.err
    assert "Traceback" not in captured.err


def test_cli_hides_unexpected_exception_details(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _explode(_: Path) -> None:
        raise RuntimeError(f"sensitive path: {tmp_path}")

    monkeypatch.setattr(cli, "validate_release_package", _explode)

    assert cli.main([str(tmp_path)]) == cli.INTERNAL_FAILURE_EXIT
    captured = capsys.readouterr()
    payload = json.loads(captured.err)

    assert captured.out == ""
    assert payload["error_code"] == "release_validation_failed"
    assert payload["message"] == "release validation failed closed"
    assert str(tmp_path) not in captured.err
