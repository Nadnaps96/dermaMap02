"""Fail-closed dataset-role contracts for the clean-room pipeline."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class DatasetPolicyError(ValueError):
    """Raised before a dataset can be used outside its declared role."""


class DatasetRole(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    LOCKED_TEST = "locked_test"
    CHALLENGE = "challenge"
    RESEARCH_RESTRICTED = "research_restricted"
    QUARANTINE = "quarantine"


class DataOperation(StrEnum):
    SELF_SUPERVISED_TRAIN = "self_supervised_train"
    SUPERVISED_TRAIN = "supervised_train"
    HARD_NEGATIVE_MINING = "hard_negative_mining"
    MODEL_SELECTION = "model_selection"
    CALIBRATION = "calibration"
    FROZEN_EVALUATION = "frozen_evaluation"
    QUALITATIVE_INFERENCE = "qualitative_inference"


class DatasetManifest(BaseModel):
    """Minimum immutable decision record required before opening dataset pixels."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "dermamap.dataset-manifest.v1"
    dataset_id: Annotated[str, Field(min_length=1, max_length=128)]
    role: DatasetRole
    image_count: Annotated[int, Field(ge=1)]
    file_manifest_sha256: str
    source_revision: Annotated[str, Field(min_length=1, max_length=256)]
    rights_decision_id: Annotated[str, Field(min_length=1, max_length=256)]
    production_approved: bool
    patient_grouped: bool
    annotation_scopes: tuple[str, ...] = ()
    permitted_operations: frozenset[DataOperation] = frozenset()

    @field_validator("file_manifest_sha256")
    @classmethod
    def _valid_sha256(cls, value: str) -> str:
        if _SHA256.fullmatch(value) is None:
            raise ValueError("file_manifest_sha256 must be a lowercase SHA-256")
        return value

    @field_validator("annotation_scopes")
    @classmethod
    def _unique_scopes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not item or item.strip() != item for item in value):
            raise ValueError("annotation scopes must be non-empty canonical strings")
        if len(value) != len(set(value)):
            raise ValueError("annotation scopes must be unique")
        return value


def assert_operation_allowed(
    manifest: DatasetManifest,
    operation: DataOperation,
    *,
    release_frozen: bool = False,
) -> None:
    """Reject role or rights violations before a caller opens dataset pixels."""

    if operation not in manifest.permitted_operations:
        raise DatasetPolicyError(
            f"{operation.value} is not declared for dataset {manifest.dataset_id}"
        )
    if manifest.role in {DatasetRole.QUARANTINE, DatasetRole.RESEARCH_RESTRICTED}:
        raise DatasetPolicyError(f"{manifest.dataset_id} cannot enter the commercial model lineage")
    if not manifest.production_approved:
        raise DatasetPolicyError(f"{manifest.dataset_id} lacks production approval")

    training_operations = {
        DataOperation.SELF_SUPERVISED_TRAIN,
        DataOperation.SUPERVISED_TRAIN,
        DataOperation.HARD_NEGATIVE_MINING,
    }
    validation_operations = {
        DataOperation.MODEL_SELECTION,
        DataOperation.CALIBRATION,
    }
    if operation in training_operations and manifest.role is not DatasetRole.TRAIN:
        raise DatasetPolicyError("training operations require a train-role dataset")
    if operation in validation_operations and manifest.role is not DatasetRole.VALIDATION:
        raise DatasetPolicyError("selection and calibration require validation-role data")
    if manifest.role is DatasetRole.LOCKED_TEST and (
        operation is not DataOperation.FROZEN_EVALUATION or not release_frozen
    ):
        raise DatasetPolicyError("locked-test data require a frozen evaluation")
    if manifest.role is DatasetRole.CHALLENGE and (
        operation is not DataOperation.QUALITATIVE_INFERENCE or not release_frozen
    ):
        raise DatasetPolicyError(
            "challenge data permit only qualitative inference after release freeze"
        )
