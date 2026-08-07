"""Filesystem validation for checksum-bound release packages."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, cast

from pydantic import ValidationError

from .schema import ArtifactName, ArtifactReceipt, ReleaseReceipt

RECEIPT_FILENAME: Final = "release_receipt.v1.json"
MAX_RECEIPT_BYTES: Final = 1_048_576
MAX_TOTAL_ARTIFACT_BYTES: Final = 68_719_476_736
MAX_PROMOTION_JSON_BYTES: Final = 16_777_216


class ReleaseValidationError(ValueError):
    """A stable, non-sensitive validation failure suitable for runtime status."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _sha256_stream(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ReleaseValidationError(
            "artifact_unreadable",
            "a release artifact could not be read",
        ) from exc
    return digest.hexdigest()


def _require_regular_without_symlinks(root: Path, relative: str) -> Path:
    current = root
    for part in PurePosixPath(relative).parts:
        current = current / part
        try:
            metadata = current.lstat()
        except OSError as exc:
            raise ReleaseValidationError(
                "artifact_missing",
                "a checksum-bound release artifact is missing",
            ) from exc
        if stat.S_ISLNK(metadata.st_mode):
            raise ReleaseValidationError(
                "symlink_forbidden",
                "release packages cannot contain symlinks",
            )
    try:
        metadata = current.stat(follow_symlinks=False)
    except OSError as exc:
        raise ReleaseValidationError(
            "artifact_unavailable",
            "a checksum-bound release artifact is unavailable",
        ) from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise ReleaseValidationError(
            "artifact_not_regular",
            "every checksum-bound artifact must be a regular file",
        )
    return current


def _validate_artifact(
    root: Path,
    logical_name: ArtifactName,
    receipt: ArtifactReceipt,
) -> Path:
    path = _require_regular_without_symlinks(root, receipt.path)
    metadata = path.stat(follow_symlinks=False)
    if metadata.st_size != receipt.size_bytes:
        raise ReleaseValidationError(
            "artifact_size_mismatch",
            f"artifact {logical_name.value} does not match its byte-length receipt",
        )
    if _sha256_stream(path) != receipt.sha256:
        raise ReleaseValidationError(
            "artifact_checksum_mismatch",
            f"artifact {logical_name.value} does not match its checksum receipt",
        )
    return path


def _package_regular_files(root: Path) -> set[str]:
    files: set[str] = set()
    try:
        for directory, directory_names, file_names in os.walk(root, followlinks=False):
            base = Path(directory)
            for name in tuple(directory_names):
                candidate = base / name
                if candidate.is_symlink():
                    raise ReleaseValidationError(
                        "symlink_forbidden",
                        "release packages cannot contain symlinks",
                    )
            for name in file_names:
                candidate = base / name
                if candidate.is_symlink():
                    raise ReleaseValidationError(
                        "symlink_forbidden",
                        "release packages cannot contain symlinks",
                    )
                if not candidate.is_file():
                    raise ReleaseValidationError(
                        "package_entry_not_regular",
                        "release packages may contain only directories and regular files",
                    )
                files.add(candidate.relative_to(root).as_posix())
    except OSError as exc:
        raise ReleaseValidationError(
            "package_unreadable",
            "the release package could not be enumerated",
        ) from exc
    return files


@dataclass(frozen=True, slots=True)
class ValidatedRelease:
    """Validated metadata with re-verifying artifact reads for future loaders."""

    package_root: Path
    receipt: ReleaseReceipt
    receipt_sha256: str
    artifact_receipts: tuple[tuple[ArtifactName, ArtifactReceipt], ...]

    def read_verified_artifact(self, logical_name: ArtifactName) -> bytes:
        """Read one artifact and verify it again at its point of use."""

        artifact_index = dict(self.artifact_receipts)
        try:
            artifact = artifact_index[logical_name]
        except KeyError as exc:
            raise ReleaseValidationError(
                "artifact_not_declared",
                f"artifact {logical_name.value} is not declared by this release",
            ) from exc
        path = _validate_artifact(self.package_root, logical_name, artifact)
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise ReleaseValidationError(
                "artifact_unreadable",
                f"artifact {logical_name.value} could not be read",
            ) from exc
        if len(payload) != artifact.size_bytes:
            raise ReleaseValidationError(
                "artifact_changed",
                f"artifact {logical_name.value} changed after validation",
            )
        if hashlib.sha256(payload).hexdigest() != artifact.sha256:
            raise ReleaseValidationError(
                "artifact_changed",
                f"artifact {logical_name.value} changed after validation",
            )
        return payload


def _promotion_json(
    release: ValidatedRelease,
    logical_name: ArtifactName,
) -> dict[str, object]:
    """Read one small promotion artifact as a strict JSON object."""

    artifact_index = dict(release.artifact_receipts)
    artifact = artifact_index[logical_name]
    if artifact.size_bytes > MAX_PROMOTION_JSON_BYTES:
        raise ReleaseValidationError(
            "promotion_artifact_too_large",
            f"the {logical_name.value} promotion artifact exceeds the JSON limit",
        )
    try:
        raw = json.loads(release.read_verified_artifact(logical_name).decode("utf-8"))
    except ReleaseValidationError:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReleaseValidationError(
            "promotion_artifact_invalid",
            f"the {logical_name.value} promotion artifact is not valid JSON",
        ) from exc
    if not isinstance(raw, dict):
        raise ReleaseValidationError(
            "promotion_artifact_invalid",
            f"the {logical_name.value} promotion artifact must be a JSON object",
        )
    return cast(dict[str, object], raw)


def _require_equal(
    payload: dict[str, object],
    field: str,
    expected: object,
    *,
    artifact: ArtifactName,
) -> None:
    if payload.get(field) != expected:
        raise ReleaseValidationError(
            "promotion_binding_mismatch",
            f"the {artifact.value} artifact does not match the promotion receipt",
        )


def validate_production_promotion(release: ValidatedRelease) -> None:
    """Validate semantic promotion bindings before consulting a trust root.

    Package checksums alone establish integrity, not authority. This function
    verifies that the immutable receipt points to a model-development training
    run and a quantitative locked-test evaluation. A separate
    :class:`ApprovalVerifier` must then authenticate the receipt digest.
    """

    evidence = release.receipt.promotion_evidence

    training = _promotion_json(release, ArtifactName.TRAINING_RECEIPT)
    _require_equal(
        training,
        "receipt_schema_version",
        "dermamap.governed-training-receipt.v1",
        artifact=ArtifactName.TRAINING_RECEIPT,
    )
    _require_equal(
        training,
        "purpose",
        evidence.training_purpose,
        artifact=ArtifactName.TRAINING_RECEIPT,
    )
    # Training execution is never allowed to self-authorize a release.
    _require_equal(
        training,
        "release_eligible",
        False,
        artifact=ArtifactName.TRAINING_RECEIPT,
    )
    training_run_id = training.get("run_id")
    if not isinstance(training_run_id, str) or not training_run_id:
        raise ReleaseValidationError(
            "promotion_artifact_invalid",
            "the training_receipt artifact lacks a governed run identifier",
        )

    lineage = _promotion_json(release, ArtifactName.SOURCE_LINEAGE)
    for field, expected in (
        ("schema_version", "dermamap.training-lineage-binding.v1"),
        ("training_status", "completed"),
        ("training_run_id", training_run_id),
        ("training_run_receipt_sha256", evidence.training_receipt_sha256),
        ("protected_challenge_used_for_training", False),
    ):
        _require_equal(lineage, field, expected, artifact=ArtifactName.SOURCE_LINEAGE)

    frozen_evaluation = _promotion_json(release, ArtifactName.FROZEN_EVALUATION)
    for field, expected in (
        ("schema_version", "dermamap.frozen-evaluation-binding.v1"),
        ("model_weights_sha256", evidence.model_weights_sha256),
        ("training_run_receipt_sha256", evidence.training_receipt_sha256),
        ("operating_point_status", "frozen"),
        ("release_recommendation", "approved_for_visible_evidence_evaluation"),
        ("evidence_reference", release.receipt.approval.evidence_reference),
        ("clinical_accuracy_established", False),
    ):
        _require_equal(
            frozen_evaluation,
            field,
            expected,
            artifact=ArtifactName.FROZEN_EVALUATION,
        )

    evaluation_config = _promotion_json(release, ArtifactName.EVALUATION_CONFIG)
    _require_equal(
        evaluation_config,
        "schema_version",
        "dermamap.frozen-evaluation-config.v1",
        artifact=ArtifactName.EVALUATION_CONFIG,
    )
    _require_equal(
        evaluation_config,
        "status",
        "frozen",
        artifact=ArtifactName.EVALUATION_CONFIG,
    )

    dataset_manifest = _promotion_json(
        release,
        ArtifactName.EVALUATION_DATASET_MANIFEST,
    )
    for field, expected in (
        ("schema_version", "dermamap.dataset-manifest.v1"),
        ("role", "locked_test"),
        ("file_manifest_sha256", evidence.evaluation_dataset_file_manifest_sha256),
        ("production_approved", True),
        ("patient_grouped", True),
    ):
        _require_equal(
            dataset_manifest,
            field,
            expected,
            artifact=ArtifactName.EVALUATION_DATASET_MANIFEST,
        )
    permitted_operations = dataset_manifest.get("permitted_operations")
    if (
        not isinstance(permitted_operations, list)
        or "frozen_evaluation" not in permitted_operations
    ):
        raise ReleaseValidationError(
            "promotion_binding_mismatch",
            "the evaluation_dataset_manifest artifact is not admitted for frozen evaluation",
        )

    report = _promotion_json(release, ArtifactName.EVALUATION_REPORT)
    for field, expected in (
        ("schema_version", "dermamap.evaluation-report.v1"),
        ("run_kind", evidence.quantitative_evaluation_run_kind),
        ("model_release_id", release.receipt.release_id),
        ("dataset_manifest_sha256", evidence.evaluation_dataset_file_manifest_sha256),
        ("evaluation_config_sha256", evidence.evaluation_config_sha256),
        ("approval_artifact", False),
        ("release_authorization_produced", False),
        ("protected_challenge_images_used", False),
    ):
        _require_equal(report, field, expected, artifact=ArtifactName.EVALUATION_REPORT)

    artifact_manifest = _promotion_json(
        release,
        ArtifactName.EVALUATION_ARTIFACT_MANIFEST,
    )
    for field, expected in (
        ("schema_version", "dermamap.evaluation-artifact-manifest.v1"),
        ("approval_artifact", False),
        ("release_authorization_produced", False),
    ):
        _require_equal(
            artifact_manifest,
            field,
            expected,
            artifact=ArtifactName.EVALUATION_ARTIFACT_MANIFEST,
        )
    manifest_items = artifact_manifest.get("artifacts")
    if not isinstance(manifest_items, list) or not any(
        isinstance(item, dict)
        and item.get("name") == "evaluation_report.json"
        and item.get("sha256") == evidence.evaluation_report_sha256
        for item in manifest_items
    ):
        raise ReleaseValidationError(
            "promotion_binding_mismatch",
            "the evaluation artifact manifest does not bind the quantitative report",
        )


def validate_release_package(package_root: str | Path) -> ValidatedRelease:
    """Validate a complete package without deserializing model weights."""

    root = Path(package_root)
    try:
        root_metadata = root.lstat()
    except OSError as exc:
        raise ReleaseValidationError(
            "package_unavailable",
            "the configured release package is unavailable",
        ) from exc
    if stat.S_ISLNK(root_metadata.st_mode) or not stat.S_ISDIR(root_metadata.st_mode):
        raise ReleaseValidationError(
            "package_invalid",
            "the configured release package must be a non-symlink directory",
        )
    root = root.resolve(strict=True)

    receipt_path = _require_regular_without_symlinks(root, RECEIPT_FILENAME)
    receipt_size = receipt_path.stat(follow_symlinks=False).st_size
    if receipt_size < 2 or receipt_size > MAX_RECEIPT_BYTES:
        raise ReleaseValidationError(
            "receipt_size_invalid",
            "the model release receipt has an invalid size",
        )
    try:
        receipt_bytes = receipt_path.read_bytes()
        raw_receipt = json.loads(receipt_bytes.decode("utf-8"))
        receipt = ReleaseReceipt.model_validate(raw_receipt)
    except (OSError, UnicodeError, json.JSONDecodeError, ValidationError) as exc:
        raise ReleaseValidationError(
            "receipt_invalid",
            "the model release receipt is malformed or incomplete",
        ) from exc

    declared_files = {RECEIPT_FILENAME}
    total_size = 0
    for logical_name, artifact in receipt.artifacts.items():
        if artifact.path == RECEIPT_FILENAME:
            raise ReleaseValidationError(
                "receipt_path_reserved",
                "the release receipt cannot also be declared as an artifact",
            )
        _validate_artifact(root, logical_name, artifact)
        declared_files.add(artifact.path)
        total_size += artifact.size_bytes
        if total_size > MAX_TOTAL_ARTIFACT_BYTES:
            raise ReleaseValidationError(
                "package_too_large",
                "the checksum-bound artifact set exceeds the runtime limit",
            )

    if _package_regular_files(root) != declared_files:
        raise ReleaseValidationError(
            "undeclared_package_file",
            "the release package contains an undeclared or missing file",
        )

    return ValidatedRelease(
        package_root=root,
        receipt=receipt,
        receipt_sha256=hashlib.sha256(receipt_bytes).hexdigest(),
        artifact_receipts=tuple(sorted(receipt.artifacts.items(), key=lambda item: item[0].value)),
    )
