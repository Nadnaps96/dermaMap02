"""Cryptographically bound, fail-closed training dataset loading.

The loader accepts image paths only through a canonical asset index whose
exact bytes are bound by an admitted training manifest.  Canonical annotation
JSONL is independently bound by the same manifest.  Every image and annotation
is rechecked before it reaches the model.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from dermamap_acnefusion.contracts import (
    ANNOTATION_SCHEMA_VERSION,
    ONTOLOGY_FINGERPRINT,
    DataRole,
    ImageAnnotationV2,
    parse_annotations_jsonl,
)
from dermamap_acnefusion.inference.intake import (
    HARD_MAX_ENCODED_BYTES,
    DecodedImage,
    ImageIntakePolicy,
    decode_image_bytes,
)

from .manifests import (
    DataOperation,
    DatasetManifest,
    DatasetPolicyError,
    DatasetRole,
    assert_operation_allowed,
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_MAX_CONTROL_BYTES: Final = 64 * 1024 * 1024
_CANONICAL_RGB_DOMAIN: Final = b"dermamap.canonical-rgb8.v1\x00"

SUPPORTED_ANNOTATION_SCOPES: Final = frozenset(
    {
        "assessable_skin_roi",
        "trusted_lesion_locations",
        "finding_state",
        "active_type",
        "post_inflammatory_type",
        "scar_type",
        "hard_negative_type",
    }
)
SUBTYPE_SCOPES: Final = frozenset(
    {
        "active_type",
        "post_inflammatory_type",
        "scar_type",
        "hard_negative_type",
    }
)


class DatasetIndexError(DatasetPolicyError):
    """Raised when admitted dataset bytes do not match their declarations."""


class AdmittedTrainingManifest(DatasetManifest):
    """Training-specific admission record binding assets and gold labels."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal["dermamap.admitted-training-manifest.v1"] = (
        "dermamap.admitted-training-manifest.v1"
    )
    annotations_sha256: str
    rights_decision_sha256: str
    admission_decision_sha256: str
    ontology_fingerprint: Literal[ONTOLOGY_FINGERPRINT] = ONTOLOGY_FINGERPRINT
    annotation_schema_version: Literal[ANNOTATION_SCHEMA_VERSION] = ANNOTATION_SCHEMA_VERSION
    software_fixture_only: bool = False

    @field_validator(
        "annotations_sha256",
        "rights_decision_sha256",
        "admission_decision_sha256",
    )
    @classmethod
    def _valid_additional_hash(cls, value: str) -> str:
        if _SHA256.fullmatch(value) is None:
            raise ValueError("admission hashes must be lowercase SHA-256 values")
        return value

    @model_validator(mode="after")
    def _training_contract(self) -> AdmittedTrainingManifest:
        if tuple(sorted(self.annotation_scopes)) != self.annotation_scopes:
            raise ValueError("annotation_scopes must be lexically sorted")
        unsupported = set(self.annotation_scopes) - SUPPORTED_ANNOTATION_SCOPES
        if unsupported:
            raise ValueError(f"unsupported training annotation scopes: {sorted(unsupported)}")
        if set(self.annotation_scopes) & SUBTYPE_SCOPES and "finding_state" not in set(
            self.annotation_scopes
        ):
            raise ValueError("subtype scopes require finding_state availability")
        if not self.patient_grouped:
            raise ValueError("admitted training manifests must be patient grouped")
        return self


class DatasetAssetRecord(BaseModel):
    """One canonical image identity and annotation join in an asset index."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal["dermamap.dataset-asset.v1"] = "dermamap.dataset-asset.v1"
    dataset_id: Annotated[str, Field(min_length=1, max_length=128)]
    asset_id: Annotated[str, Field(min_length=1, max_length=256)]
    relative_image_path: Annotated[str, Field(min_length=1, max_length=1024)]
    encoded_sha256: str
    canonical_pixel_sha256: str
    annotation_record_id: Annotated[str, Field(min_length=1, max_length=256)]
    patient_group_id: Annotated[str, Field(min_length=1, max_length=256)]
    declared_media_type: Literal["image/jpeg", "image/png", "image/webp"]

    @field_validator("dataset_id", "asset_id", "annotation_record_id", "patient_group_id")
    @classmethod
    def _valid_identifier(cls, value: str) -> str:
        if _IDENTIFIER.fullmatch(value) is None:
            raise ValueError("dataset asset identifiers must use canonical identifier characters")
        return value

    @field_validator("encoded_sha256", "canonical_pixel_sha256")
    @classmethod
    def _valid_hash(cls, value: str) -> str:
        if _SHA256.fullmatch(value) is None:
            raise ValueError("asset hashes must be lowercase SHA-256 values")
        return value

    @field_validator("relative_image_path")
    @classmethod
    def _safe_relative_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or str(path) != value:
            raise ValueError("relative_image_path must be a canonical relative POSIX path")
        if any(part in {"", ".", ".."} for part in path.parts):
            raise ValueError("relative_image_path cannot traverse or contain empty components")
        return value

    def to_json(self) -> str:
        return _canonical_json(self.model_dump(mode="json"))


@dataclass(frozen=True, slots=True)
class DatasetFingerprint:
    dataset_id: str
    role: str
    manifest_sha256: str
    asset_index_sha256: str
    annotations_sha256: str
    rights_decision_sha256: str
    admission_decision_sha256: str
    image_count: int

    def to_dict(self) -> dict[str, str | int]:
        return {
            "admission_decision_sha256": self.admission_decision_sha256,
            "annotations_sha256": self.annotations_sha256,
            "asset_index_sha256": self.asset_index_sha256,
            "dataset_id": self.dataset_id,
            "image_count": self.image_count,
            "manifest_sha256": self.manifest_sha256,
            "rights_decision_sha256": self.rights_decision_sha256,
            "role": self.role,
        }


@dataclass(frozen=True, slots=True)
class GovernedSample:
    dataset_id: str
    asset: DatasetAssetRecord
    annotation: ImageAnnotationV2
    decoded: DecodedImage
    annotation_scopes: frozenset[str]


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def canonical_manifest_bytes(manifest: AdmittedTrainingManifest) -> bytes:
    """Return the only admitted on-disk representation for a manifest."""

    payload = manifest.model_dump(mode="json")
    payload["permitted_operations"] = sorted(
        operation.value for operation in manifest.permitted_operations
    )
    return f"{_canonical_json(payload)}\n".encode()


def assets_to_jsonl(records: Sequence[DatasetAssetRecord]) -> str:
    """Serialize a unique asset-id-sorted canonical asset index."""

    canonical = tuple(sorted(records, key=lambda item: item.asset_id))
    asset_ids = tuple(item.asset_id for item in canonical)
    paths = tuple(item.relative_image_path for item in canonical)
    encoded = tuple(item.encoded_sha256 for item in canonical)
    canonical_pixels = tuple(item.canonical_pixel_sha256 for item in canonical)
    if len(asset_ids) != len(set(asset_ids)):
        raise DatasetIndexError("asset identifiers must be unique")
    if len(paths) != len(set(paths)):
        raise DatasetIndexError("asset paths must be unique")
    if len(encoded) != len(set(encoded)) or len(canonical_pixels) != len(set(canonical_pixels)):
        raise DatasetIndexError("exact duplicate image identities are forbidden")
    return "".join(f"{record.to_json()}\n" for record in canonical)


def parse_assets_jsonl(value: str | bytes) -> tuple[DatasetAssetRecord, ...]:
    """Parse exact canonical asset JSONL and reject ambiguous input."""

    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DatasetIndexError("asset index must be UTF-8") from exc
    elif isinstance(value, str):
        text = value
    else:
        raise DatasetIndexError("asset index must be text or bytes")
    if not text or not text.endswith("\n"):
        raise DatasetIndexError("asset index must contain records and end with a newline")
    raw_lines = text[:-1].split("\n")
    if any(not line for line in raw_lines):
        raise DatasetIndexError("asset index cannot contain blank lines")
    records: list[DatasetAssetRecord] = []
    for line in raw_lines:
        try:
            record = DatasetAssetRecord.model_validate_json(line)
        except ValidationError as exc:
            raise DatasetIndexError(f"invalid asset record: {exc}") from exc
        if line != record.to_json():
            raise DatasetIndexError("asset index records must use canonical JSON bytes")
        records.append(record)
    try:
        canonical = assets_to_jsonl(records)
    except DatasetIndexError:
        raise
    if canonical != text:
        raise DatasetIndexError("asset index must be ordered canonically by asset_id")
    return tuple(records)


def canonical_pixel_sha256(rgb: NDArray[np.uint8]) -> str:
    """Hash oriented RGB8 pixels with dimensions and an algorithm domain tag."""

    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise DatasetIndexError("canonical pixels must be a uint8 NumPy array")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise DatasetIndexError("canonical pixels must have shape [height, width, 3]")
    height, width = rgb.shape[:2]
    digest = hashlib.sha256()
    digest.update(_CANONICAL_RGB_DOMAIN)
    digest.update(width.to_bytes(8, "big"))
    digest.update(height.to_bytes(8, "big"))
    digest.update(np.ascontiguousarray(rgb).tobytes(order="C"))
    return digest.hexdigest()


def _decode_unique_json(payload: bytes, *, name: str) -> Mapping[str, Any]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DatasetIndexError(f"{name} must be UTF-8") from exc

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise DatasetIndexError(f"{name} contains duplicate key {key!r}")
            result[key] = value
        return result

    try:
        value = json.loads(text, object_pairs_hook=reject_duplicates)
    except DatasetIndexError:
        raise
    except json.JSONDecodeError as exc:
        raise DatasetIndexError(f"{name} is not valid JSON") from exc
    if not isinstance(value, Mapping):
        raise DatasetIndexError(f"{name} must be a JSON object")
    return value


def _read_regular(path: Path, *, maximum_bytes: int, name: str) -> bytes:
    if path.is_symlink():
        raise DatasetIndexError(f"{name} cannot be a symlink")
    try:
        metadata = path.stat(follow_symlinks=False)
    except OSError as exc:
        raise DatasetIndexError(f"{name} is unavailable") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise DatasetIndexError(f"{name} must be a regular file")
    if metadata.st_size < 1 or metadata.st_size > maximum_bytes:
        raise DatasetIndexError(f"{name} violates its byte-size envelope")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise DatasetIndexError(f"{name} cannot be read") from exc


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def load_protected_identities(path: Path) -> tuple[frozenset[str], str]:
    """Load the immutable protected-image deny registry and its fingerprint."""

    payload = _read_regular(path, maximum_bytes=_MAX_CONTROL_BYTES, name="protected registry")
    value = _decode_unique_json(payload, name="protected registry")
    images = value.get("images")
    if (
        value.get("schema_version") != "dermamap.protected-challenge-hashes.v1"
        or value.get("policy_status") != "active"
        or not isinstance(images, Sequence)
        or isinstance(images, (str, bytes))
        or value.get("image_count") != len(images)
    ):
        raise DatasetIndexError("protected registry has an invalid header")
    identities: set[str] = set()
    for image in images:
        if not isinstance(image, Mapping) or set(image) != {
            "canonical_sha256",
            "encoded_sha256",
        }:
            raise DatasetIndexError("protected registry image entries must contain hashes only")
        for key in ("canonical_sha256", "encoded_sha256"):
            candidate = image.get(key)
            if not isinstance(candidate, str) or _SHA256.fullmatch(candidate) is None:
                raise DatasetIndexError("protected registry contains an invalid hash")
            if candidate in identities:
                raise DatasetIndexError("protected registry contains duplicate identities")
            identities.add(candidate)
    return frozenset(identities), _sha256(payload)


def load_admitted_manifest(path: Path) -> tuple[AdmittedTrainingManifest, str]:
    """Load an exact canonical admitted-training manifest."""

    payload = _read_regular(path, maximum_bytes=_MAX_CONTROL_BYTES, name="dataset manifest")
    value = _decode_unique_json(payload, name="dataset manifest")
    try:
        manifest = AdmittedTrainingManifest.model_validate_json(_canonical_json(value))
    except ValidationError as exc:
        raise DatasetIndexError(f"dataset manifest contract violation: {exc}") from exc
    if payload != canonical_manifest_bytes(manifest):
        raise DatasetIndexError("dataset manifest must use canonical JSON bytes")
    return manifest, _sha256(payload)


_ROLE_TO_ANNOTATION_ROLE: Final = {
    DatasetRole.TRAIN: DataRole.COMMERCIAL_TRAIN,
    DatasetRole.VALIDATION: DataRole.COMMERCIAL_VALIDATION,
    DatasetRole.LOCKED_TEST: DataRole.COMMERCIAL_LOCKED_TEST,
    DatasetRole.CHALLENGE: DataRole.CHALLENGE_ONLY,
    DatasetRole.RESEARCH_RESTRICTED: DataRole.RESEARCH_ONLY,
    DatasetRole.QUARANTINE: DataRole.QUARANTINE,
}


class GovernedDataset:
    """Validated dataset whose samples can only be resolved from its asset index."""

    def __init__(
        self,
        *,
        root: Path,
        manifest: AdmittedTrainingManifest,
        manifest_sha256: str,
        assets: tuple[DatasetAssetRecord, ...],
        annotations: tuple[ImageAnnotationV2, ...],
        protected_identities: frozenset[str],
        intake_policy: ImageIntakePolicy,
    ) -> None:
        self.root = root
        self.manifest = manifest
        self.manifest_sha256 = manifest_sha256
        self.assets = assets
        self.annotations = annotations
        self.protected_identities = protected_identities
        self.intake_policy = intake_policy
        self._annotation_by_id = {item.record_id: item for item in annotations}
        self._validate_joins()
        self._validate_encoded_files()

    def __len__(self) -> int:
        return len(self.assets)

    @property
    def fingerprint(self) -> DatasetFingerprint:
        return DatasetFingerprint(
            dataset_id=self.manifest.dataset_id,
            role=self.manifest.role.value,
            manifest_sha256=self.manifest_sha256,
            asset_index_sha256=self.manifest.file_manifest_sha256,
            annotations_sha256=self.manifest.annotations_sha256,
            rights_decision_sha256=self.manifest.rights_decision_sha256,
            admission_decision_sha256=self.manifest.admission_decision_sha256,
            image_count=len(self.assets),
        )

    @property
    def patient_groups(self) -> frozenset[str]:
        return frozenset(asset.patient_group_id for asset in self.assets)

    @property
    def image_identities(self) -> frozenset[str]:
        return frozenset(
            identity
            for asset in self.assets
            for identity in (asset.encoded_sha256, asset.canonical_pixel_sha256)
        )

    def _safe_asset_path(self, relative: str) -> Path:
        if self.root.is_symlink():
            raise DatasetIndexError("dataset root cannot be a symlink")
        try:
            root = self.root.resolve(strict=True)
        except OSError as exc:
            raise DatasetIndexError("dataset root is unavailable") from exc
        if not root.is_dir():
            raise DatasetIndexError("dataset root must be a directory")
        path = root.joinpath(*PurePosixPath(relative).parts)
        cursor = root
        for component in PurePosixPath(relative).parts:
            cursor = cursor / component
            if cursor.is_symlink():
                raise DatasetIndexError("asset paths cannot contain symlinks")
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise DatasetIndexError(f"asset is unavailable: {relative}") from exc
        if not resolved.is_relative_to(root):
            raise DatasetIndexError("asset path escaped the admitted dataset root")
        return resolved

    def _validate_joins(self) -> None:
        if len(self.assets) != self.manifest.image_count:
            raise DatasetIndexError("manifest image_count does not match the asset index")
        if len(self.annotations) != len(self.assets):
            raise DatasetIndexError("every admitted asset requires exactly one annotation record")
        if len(self._annotation_by_id) != len(self.annotations):
            raise DatasetIndexError("annotation record identifiers must be unique")
        expected_role = _ROLE_TO_ANNOTATION_ROLE[self.manifest.role]
        asset_ids = {asset.asset_id for asset in self.assets}
        annotation_image_ids = {record.image_id for record in self.annotations}
        if asset_ids != annotation_image_ids:
            raise DatasetIndexError("asset and annotation image identities do not match exactly")

        for asset in self.assets:
            if asset.dataset_id != self.manifest.dataset_id:
                raise DatasetIndexError("asset dataset_id does not match its manifest")
            annotation = self._annotation_by_id.get(asset.annotation_record_id)
            if annotation is None or annotation.image_id != asset.asset_id:
                raise DatasetIndexError("asset annotation_record_id does not resolve exactly")
            source = annotation.source
            if source.source_id != self.manifest.dataset_id:
                raise DatasetIndexError("annotation source_id does not match its dataset")
            if source.source_revision != self.manifest.source_revision:
                raise DatasetIndexError("annotation source revision does not match its manifest")
            if source.data_role is not expected_role:
                raise DatasetIndexError("annotation data role does not match its dataset role")
            if source.source_manifest_sha256 != self.manifest.file_manifest_sha256:
                raise DatasetIndexError("annotation does not bind the admitted asset index")
            if source.rights_decision_id != self.manifest.rights_decision_id:
                raise DatasetIndexError("annotation rights decision id does not match")
            if source.rights_decision_sha256 != self.manifest.rights_decision_sha256:
                raise DatasetIndexError("annotation rights decision hash does not match")
            if source.patient_group_id != asset.patient_group_id:
                raise DatasetIndexError("annotation patient group does not match the asset index")
            if source.encoded_sha256 != asset.encoded_sha256:
                raise DatasetIndexError("annotation encoded hash does not match the asset index")
            if source.canonical_pixel_sha256 != asset.canonical_pixel_sha256:
                raise DatasetIndexError("annotation pixel hash does not match the asset index")
            if asset.encoded_sha256 in self.protected_identities:
                raise DatasetIndexError("asset matches a protected challenge encoded identity")
            if asset.canonical_pixel_sha256 in self.protected_identities:
                raise DatasetIndexError("asset matches a protected challenge pixel identity")

    def _validate_encoded_files(self) -> None:
        for asset in self.assets:
            path = self._safe_asset_path(asset.relative_image_path)
            payload = _read_regular(
                path,
                maximum_bytes=self.intake_policy.max_encoded_bytes,
                name=f"asset {asset.asset_id}",
            )
            if _sha256(payload) != asset.encoded_sha256:
                raise DatasetIndexError(f"encoded hash mismatch for asset {asset.asset_id}")

    def __getitem__(self, index: int) -> GovernedSample:
        asset = self.assets[index]
        path = self._safe_asset_path(asset.relative_image_path)
        payload = _read_regular(
            path,
            maximum_bytes=self.intake_policy.max_encoded_bytes,
            name=f"asset {asset.asset_id}",
        )
        if _sha256(payload) != asset.encoded_sha256:
            raise DatasetIndexError(f"asset changed after admission: {asset.asset_id}")
        decoded = decode_image_bytes(
            payload,
            declared_media_type=asset.declared_media_type,
            policy=self.intake_policy,
        )
        if decoded.encoded_sha256 != asset.encoded_sha256:
            raise DatasetIndexError(f"decoded identity mismatch for asset {asset.asset_id}")
        if canonical_pixel_sha256(decoded.rgb) != asset.canonical_pixel_sha256:
            raise DatasetIndexError(f"canonical pixel mismatch for asset {asset.asset_id}")
        annotation = self._annotation_by_id[asset.annotation_record_id]
        if (
            decoded.oriented_width_px != annotation.image_width_px
            or decoded.oriented_height_px != annotation.image_height_px
        ):
            raise DatasetIndexError(f"annotation dimensions mismatch for asset {asset.asset_id}")
        return GovernedSample(
            dataset_id=self.manifest.dataset_id,
            asset=asset,
            annotation=annotation,
            decoded=decoded,
            annotation_scopes=frozenset(self.manifest.annotation_scopes),
        )


@dataclass(frozen=True, slots=True)
class GovernedDatasetCatalog:
    datasets: tuple[GovernedDataset, ...]
    protected_registry_sha256: str

    def __post_init__(self) -> None:
        if not self.datasets:
            raise DatasetIndexError("the dataset catalog cannot be empty")
        ids = tuple(dataset.manifest.dataset_id for dataset in self.datasets)
        if len(ids) != len(set(ids)):
            raise DatasetIndexError("dataset identifiers must be unique in one run")
        self._assert_disjoint_roles()

    def _assert_disjoint_roles(self) -> None:
        patient_owner: dict[str, DatasetRole] = {}
        image_owner: dict[str, tuple[str, DatasetRole]] = {}
        for dataset in self.datasets:
            role = dataset.manifest.role
            for patient in dataset.patient_groups:
                existing = patient_owner.get(patient)
                if existing is not None and existing is not role:
                    raise DatasetIndexError(
                        f"patient group {patient!r} crosses {existing.value} and {role.value}"
                    )
                patient_owner[patient] = role
            for identity in dataset.image_identities:
                existing_image = image_owner.get(identity)
                if existing_image is not None:
                    owner_id, owner_role = existing_image
                    raise DatasetIndexError(
                        "image identity is duplicated across datasets "
                        f"{owner_id!r} ({owner_role.value}) and "
                        f"{dataset.manifest.dataset_id!r} ({role.value})"
                    )
                image_owner[identity] = (dataset.manifest.dataset_id, role)

    @property
    def train_datasets(self) -> tuple[GovernedDataset, ...]:
        return tuple(
            dataset for dataset in self.datasets if dataset.manifest.role is DatasetRole.TRAIN
        )

    @property
    def data_fingerprint(self) -> str:
        payload = _canonical_json(
            {
                "datasets": [
                    dataset.fingerprint.to_dict()
                    for dataset in sorted(
                        self.datasets,
                        key=lambda item: item.manifest.dataset_id,
                    )
                ],
                "protected_registry_sha256": self.protected_registry_sha256,
                "schema_version": "dermamap.training-data-fingerprint.v1",
            }
        ).encode()
        return _sha256(payload)


def load_governed_dataset(
    *,
    root: Path,
    manifest_path: Path,
    asset_index_path: Path,
    annotations_path: Path,
    operation: DataOperation,
    protected_identities: frozenset[str],
    intake_policy: ImageIntakePolicy | None = None,
) -> GovernedDataset:
    """Load one admitted dataset after rights, role, hash and label validation."""

    manifest, manifest_sha256 = load_admitted_manifest(manifest_path)
    assert_operation_allowed(manifest, operation)
    asset_payload = _read_regular(
        asset_index_path,
        maximum_bytes=_MAX_CONTROL_BYTES,
        name="asset index",
    )
    if _sha256(asset_payload) != manifest.file_manifest_sha256:
        raise DatasetIndexError("asset index hash does not match the admitted manifest")
    assets = parse_assets_jsonl(asset_payload)
    annotation_payload = _read_regular(
        annotations_path,
        maximum_bytes=_MAX_CONTROL_BYTES,
        name="annotation JSONL",
    )
    if _sha256(annotation_payload) != manifest.annotations_sha256:
        raise DatasetIndexError("annotation hash does not match the admitted manifest")
    try:
        annotations = parse_annotations_jsonl(annotation_payload)
    except ValueError as exc:
        raise DatasetIndexError(f"annotation JSONL is not admissible: {exc}") from exc
    return GovernedDataset(
        root=root,
        manifest=manifest,
        manifest_sha256=manifest_sha256,
        assets=assets,
        annotations=annotations,
        protected_identities=protected_identities,
        intake_policy=intake_policy or ImageIntakePolicy(max_encoded_bytes=HARD_MAX_ENCODED_BYTES),
    )


def ensure_checkpoint_target(path: Path) -> None:
    """Reject unsafe checkpoint destinations before any training begins."""

    if path.exists() and path.is_symlink():
        raise DatasetIndexError("checkpoint output cannot be a symlink")
    parent = path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
        mode = parent.stat(follow_symlinks=False).st_mode
    except OSError as exc:
        raise DatasetIndexError("checkpoint output directory is unavailable") from exc
    if parent.is_symlink() or not stat.S_ISDIR(mode):
        raise DatasetIndexError("checkpoint output parent must be a regular directory")
    if not os.access(parent, os.W_OK):
        raise DatasetIndexError("checkpoint output directory is not writable")
