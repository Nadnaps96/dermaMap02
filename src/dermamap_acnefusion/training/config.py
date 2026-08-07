"""Strict configuration contract for governed deterministic training runs."""

from __future__ import annotations

import hashlib
import json
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from dermamap_acnefusion.data import DataOperation

TRAINING_TASKS = frozenset(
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
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_MAX_CONFIG_BYTES = 1024 * 1024


class TrainingConfigError(ValueError):
    """Raised when a training configuration is ambiguous or unsafe."""


class DatasetSourceConfig(BaseModel):
    """Paths and the one policy operation requested for an admitted source."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    root: Path
    manifest: Path
    asset_index: Path
    annotations: Path
    operation: DataOperation

    def resolved(self, base: Path) -> DatasetSourceConfig:
        def resolve(path: Path) -> Path:
            return path if path.is_absolute() else (base / path).resolve()

        return self.model_copy(
            update={
                "root": resolve(self.root),
                "manifest": resolve(self.manifest),
                "asset_index": resolve(self.asset_index),
                "annotations": resolve(self.annotations),
            }
        )


class TrainingModelConfig(BaseModel):
    """Owned architecture sizes; every encoder remains download-free."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    global_encoder_id: Literal["owned_conv_random_init"] = "owned_conv_random_init"
    global_output_channels: Annotated[int, Field(ge=8, le=1024)] = 32
    native_channels: tuple[
        Annotated[int, Field(ge=8, le=1024)],
        Annotated[int, Field(ge=8, le=1024)],
        Annotated[int, Field(ge=8, le=1024)],
    ] = (16, 24, 32)
    fusion_channels: Annotated[int, Field(ge=8, le=1024)] = 24
    candidate_hidden_channels: Annotated[int, Field(ge=8, le=2048)] = 32
    uncertainty_embedding_channels: Annotated[int, Field(ge=4, le=1024)] = 12


class LossWeights(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    assessable_skin_roi: Annotated[float, Field(ge=0, le=100)] = 1.0
    proposal: Annotated[float, Field(ge=0, le=100)] = 1.0
    proposal_offset: Annotated[float, Field(ge=0, le=100)] = 1.0
    proposal_radius: Annotated[float, Field(ge=0, le=100)] = 0.5
    finding_state: Annotated[float, Field(ge=0, le=100)] = 1.0
    active_type: Annotated[float, Field(ge=0, le=100)] = 0.5
    post_inflammatory_type: Annotated[float, Field(ge=0, le=100)] = 0.5
    scar_type: Annotated[float, Field(ge=0, le=100)] = 0.5
    hard_negative_type: Annotated[float, Field(ge=0, le=100)] = 0.5

    @model_validator(mode="after")
    def _nonzero(self) -> LossWeights:
        if not any(value > 0 for value in self.model_dump().values()):
            raise ValueError("at least one loss weight must be positive")
        return self


class TrainingRunConfig(BaseModel):
    """Fully pinned execution config; CPU-only is intentional for reproducibility."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal["dermamap.governed-training-run.v1"] = (
        "dermamap.governed-training-run.v1"
    )
    run_id: Annotated[str, Field(min_length=1, max_length=256)]
    purpose: Literal["software_fixture", "model_development"]
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)]
    deterministic_algorithms: Literal[True] = True
    device: Literal["cpu"] = "cpu"
    cpu_threads: Annotated[int, Field(ge=1, le=16)] = 1
    epochs: Annotated[int, Field(ge=1, le=10_000)] = 1
    learning_rate: Annotated[float, Field(gt=0, le=1)] = 0.001
    weight_decay: Annotated[float, Field(ge=0, le=1)] = 0.0001
    max_gradient_norm: Annotated[float, Field(gt=0, le=10_000)] = 5.0
    global_side_px: Annotated[int, Field(ge=32, le=2048)] = 256
    tile_side_px: Annotated[int, Field(ge=32, le=2048)] = 256
    tile_overlap_px: Annotated[int, Field(ge=0, le=2047)] = 64
    max_tiles: Annotated[int, Field(ge=1, le=4096)] = 4096
    # Measured on this cohort, every available correction degrades tone
    # measurement relative to leaving pixels alone; see
    # ``normalise_illumination_rgb8``. Default off until an estimator beats
    # raw on an ICC-style criterion.
    illumination_normalisation: Literal["none", "skin_grey_world_v1"] = "none"
    proposal_objective: Literal[
        "masked_bce_center_v1",
        "gaussian_focal_learned_geometry_v1",
    ] = "masked_bce_center_v1"
    max_encoded_bytes: Annotated[int, Field(ge=1, le=20 * 1024 * 1024)] = 20 * 1024 * 1024
    enabled_tasks: tuple[str, ...]
    datasets: tuple[DatasetSourceConfig, ...]
    protected_identity_registry: Path
    checkpoint_output: Path
    training_state_output: Path
    receipt_output: Path
    resume_state: Path | None = None
    resume_state_sha256: str | None = None
    model: TrainingModelConfig = TrainingModelConfig()
    loss_weights: LossWeights = LossWeights()

    @field_validator("run_id")
    @classmethod
    def _canonical_run_id(cls, value: str) -> str:
        if _IDENTIFIER.fullmatch(value) is None:
            raise ValueError("run_id must be a canonical identifier")
        return value

    @field_validator("resume_state_sha256")
    @classmethod
    def _resume_hash(cls, value: str | None) -> str | None:
        if value is not None and re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("resume_state_sha256 must be a lowercase SHA-256")
        return value

    @field_validator("enabled_tasks")
    @classmethod
    def _canonical_tasks(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("enabled_tasks cannot be empty")
        if tuple(sorted(value)) != value or len(value) != len(set(value)):
            raise ValueError("enabled_tasks must be unique and lexically sorted")
        unsupported = set(value) - TRAINING_TASKS
        if unsupported:
            raise ValueError(f"unsupported enabled tasks: {sorted(unsupported)}")
        return value

    @field_validator("datasets")
    @classmethod
    def _datasets_present(
        cls,
        value: tuple[DatasetSourceConfig, ...],
    ) -> tuple[DatasetSourceConfig, ...]:
        if not value:
            raise ValueError("at least one admitted dataset is required")
        if not any(item.operation is DataOperation.SUPERVISED_TRAIN for item in value):
            raise ValueError("at least one supervised_train dataset is required")
        return value

    @model_validator(mode="after")
    def _geometry_contract(self) -> TrainingRunConfig:
        if self.global_side_px % 16 or self.tile_side_px % 16:
            raise ValueError("global_side_px and tile_side_px must be divisible by 16")
        if self.tile_overlap_px >= self.tile_side_px:
            raise ValueError("tile_overlap_px must be smaller than tile_side_px")
        outputs = {
            self.checkpoint_output,
            self.training_state_output,
            self.receipt_output,
        }
        if len(outputs) != 3:
            raise ValueError("weights, training state and receipt outputs must be distinct")
        if self.resume_state is not None and self.resume_state in outputs:
            raise ValueError("resume_state must differ from all new output paths")
        if (self.resume_state is None) != (self.resume_state_sha256 is None):
            raise ValueError("resume_state and resume_state_sha256 must be supplied together")
        return self

    def resolved(self, base: Path) -> TrainingRunConfig:
        def resolve(path: Path) -> Path:
            return path if path.is_absolute() else (base / path).resolve()

        return self.model_copy(
            update={
                "datasets": tuple(item.resolved(base) for item in self.datasets),
                "protected_identity_registry": resolve(self.protected_identity_registry),
                "checkpoint_output": resolve(self.checkpoint_output),
                "training_state_output": resolve(self.training_state_output),
                "receipt_output": resolve(self.receipt_output),
                "resume_state": (None if self.resume_state is None else resolve(self.resume_state)),
            }
        )

    def canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    @property
    def semantic_sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    @property
    def resume_compatibility_sha256(self) -> str:
        """Fingerprint immutable run semantics, excluding progress and destinations."""

        payload = self.model_dump(mode="json")
        for field in (
            "checkpoint_output",
            "epochs",
            "receipt_output",
            "resume_state",
            "resume_state_sha256",
            "training_state_output",
        ):
            payload.pop(field)
        canonical = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class LoadedTrainingRunConfig:
    config: TrainingRunConfig
    config_file_sha256: str
    config_semantic_sha256: str
    config_path: Path


def load_training_run_config(path: Path) -> LoadedTrainingRunConfig:
    """Load a unique-key JSON config and resolve all relative paths once."""

    if path.is_symlink():
        raise TrainingConfigError("training config cannot be a symlink")
    try:
        metadata = path.stat(follow_symlinks=False)
    except OSError as exc:
        raise TrainingConfigError("training config is unavailable") from exc
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_size < 1
        or metadata.st_size > _MAX_CONFIG_BYTES
    ):
        raise TrainingConfigError("training config violates its file envelope")
    payload = path.read_bytes()
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TrainingConfigError("training config must be UTF-8") from exc

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise TrainingConfigError(f"training config contains duplicate key {key!r}")
            result[key] = value
        return result

    try:
        raw = json.loads(text, object_pairs_hook=reject_duplicates)
    except TrainingConfigError:
        raise
    except json.JSONDecodeError as exc:
        raise TrainingConfigError("training config is not valid JSON") from exc
    if not isinstance(raw, dict):
        raise TrainingConfigError("training config must be a JSON object")
    try:
        parsed = TrainingRunConfig.model_validate_json(
            json.dumps(
                raw,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        )
    except ValidationError as exc:
        raise TrainingConfigError(f"training config contract violation: {exc}") from exc
    resolved = parsed.resolved(path.parent.resolve())
    return LoadedTrainingRunConfig(
        config=resolved,
        config_file_sha256=hashlib.sha256(payload).hexdigest(),
        config_semantic_sha256=resolved.semantic_sha256,
        config_path=path.resolve(),
    )
