"""Fail-closed dataset-role gates for quantitative evaluation."""

from __future__ import annotations

from dermamap_acnefusion.data.manifests import (
    DataOperation,
    DatasetManifest,
    DatasetPolicyError,
    DatasetRole,
    assert_operation_allowed,
)

from .config import FrozenEvaluationConfig
from .reporting import EvaluationRunKind


def _require_patient_groups(manifest: DatasetManifest) -> None:
    if not manifest.patient_grouped:
        raise DatasetPolicyError("quantitative evaluation requires patient-grouped data")


def _require_source_manifest_binding(
    manifest: DatasetManifest,
    config: FrozenEvaluationConfig,
) -> None:
    if config.dependency_receipts.get("source_manifests") != manifest.file_manifest_sha256:
        raise DatasetPolicyError(
            "dataset file manifest does not match the frozen source-manifest receipt"
        )


def authorize_calibration_manifest(manifest: DatasetManifest) -> None:
    """Authorize validation-role data for calibration before any data is opened."""

    if manifest.role is not DatasetRole.VALIDATION:
        raise DatasetPolicyError("calibration accepts validation-role data only")
    _require_patient_groups(manifest)
    assert_operation_allowed(manifest, DataOperation.CALIBRATION)


def authorize_report_manifest(
    manifest: DatasetManifest,
    *,
    config: FrozenEvaluationConfig,
    run_kind: EvaluationRunKind,
) -> None:
    """Authorize validation or locked-test reporting before case records open."""

    config.require_frozen()
    _require_patient_groups(manifest)
    if run_kind is EvaluationRunKind.ADMITTED_VALIDATION:
        if manifest.role is not DatasetRole.VALIDATION:
            raise DatasetPolicyError("validation reports require validation-role data")
        assert_operation_allowed(manifest, DataOperation.CALIBRATION)
        _require_source_manifest_binding(manifest, config)
        return
    if run_kind is EvaluationRunKind.ADMITTED_LOCKED_TEST:
        if manifest.role is not DatasetRole.LOCKED_TEST:
            raise DatasetPolicyError("locked reports require locked-test-role data")
        assert_operation_allowed(
            manifest,
            DataOperation.FROZEN_EVALUATION,
            release_frozen=True,
        )
        _require_source_manifest_binding(manifest, config)
        return
    raise DatasetPolicyError("synthetic software checks cannot be run through a data manifest")
