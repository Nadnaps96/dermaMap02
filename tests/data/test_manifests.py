from __future__ import annotations

import pytest

from dermamap_acnefusion.data import (
    DataOperation,
    DatasetManifest,
    DatasetPolicyError,
    DatasetRole,
    assert_operation_allowed,
)


def _manifest(
    role: DatasetRole,
    *operations: DataOperation,
    approved: bool = True,
) -> DatasetManifest:
    return DatasetManifest(
        dataset_id=f"test-{role.value}",
        role=role,
        image_count=2,
        file_manifest_sha256="a" * 64,
        source_revision="immutable-test-fixture",
        rights_decision_id="rights-test-only",
        production_approved=approved,
        patient_grouped=True,
        permitted_operations=frozenset(operations),
    )


def test_train_role_allows_only_declared_training() -> None:
    manifest = _manifest(DatasetRole.TRAIN, DataOperation.SUPERVISED_TRAIN)
    assert_operation_allowed(manifest, DataOperation.SUPERVISED_TRAIN)
    with pytest.raises(DatasetPolicyError):
        assert_operation_allowed(manifest, DataOperation.CALIBRATION)


def test_locked_test_requires_frozen_evaluation() -> None:
    manifest = _manifest(DatasetRole.LOCKED_TEST, DataOperation.FROZEN_EVALUATION)
    with pytest.raises(DatasetPolicyError):
        assert_operation_allowed(manifest, DataOperation.FROZEN_EVALUATION)
    assert_operation_allowed(
        manifest,
        DataOperation.FROZEN_EVALUATION,
        release_frozen=True,
    )


def test_challenge_rejects_training_even_when_declared() -> None:
    manifest = _manifest(
        DatasetRole.CHALLENGE,
        DataOperation.SUPERVISED_TRAIN,
        DataOperation.QUALITATIVE_INFERENCE,
    )
    with pytest.raises(DatasetPolicyError):
        assert_operation_allowed(manifest, DataOperation.SUPERVISED_TRAIN)
    assert_operation_allowed(
        manifest,
        DataOperation.QUALITATIVE_INFERENCE,
        release_frozen=True,
    )


def test_unapproved_data_fails_closed() -> None:
    manifest = _manifest(
        DatasetRole.TRAIN,
        DataOperation.SUPERVISED_TRAIN,
        approved=False,
    )
    with pytest.raises(DatasetPolicyError, match="lacks production approval"):
        assert_operation_allowed(manifest, DataOperation.SUPERVISED_TRAIN)
