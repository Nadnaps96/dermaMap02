"""Deterministic, receipt-bound execution for the clean hybrid architecture."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from dermamap_acnefusion.contracts import (
    ANNOTATION_SCHEMA_VERSION,
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
)
from dermamap_acnefusion.data import (
    DataOperation,
    DatasetIndexError,
    GovernedDatasetCatalog,
    ensure_checkpoint_target,
    load_governed_dataset,
    load_protected_identities,
)
from dermamap_acnefusion.inference.checkpoint_engine import CheckpointMetadata
from dermamap_acnefusion.inference.class_support import (
    TASK_CLASS_ORDERS,
    ClassPositiveSupervisionCounts,
)
from dermamap_acnefusion.inference.intake import ImageIntakePolicy
from dermamap_acnefusion.inference.preprocessing import CANDIDATE_SAMPLING_MODE
from dermamap_acnefusion.models import (
    ConvGlobalContextEncoder,
    HybridAcneFusion,
    HybridModelConfig,
)
from dermamap_acnefusion.training.batching import (
    PreparedTrainingSample,
    prepare_training_sample,
)
from dermamap_acnefusion.training.config import (
    LoadedTrainingRunConfig,
    TrainingRunConfig,
)
from dermamap_acnefusion.training.losses import (
    masked_binary_cross_entropy_with_logits,
    masked_cross_entropy,
    masked_smooth_l1,
    penalty_reduced_focal_loss,
)


class TrainingExecutionError(RuntimeError):
    """Raised when a governed run cannot produce a valid candidate checkpoint."""


@dataclass(frozen=True, slots=True)
class TrainingRunResult:
    weights_path: Path
    training_state_path: Path
    receipt_path: Path
    config_sha256: str
    data_sha256: str
    model_state_sha256: str
    checkpoint_file_sha256: str
    training_run_receipt_sha256: str
    steps: int
    skipped_unsupervised_samples: int
    mean_total_loss: float

    def to_dict(self) -> dict[str, str | int | float]:
        return {
            "checkpoint_file_sha256": self.checkpoint_file_sha256,
            "config_sha256": self.config_sha256,
            "data_sha256": self.data_sha256,
            "mean_total_loss": self.mean_total_loss,
            "model_state_sha256": self.model_state_sha256,
            "receipt_path": str(self.receipt_path),
            "skipped_unsupervised_samples": self.skipped_unsupervised_samples,
            "steps": self.steps,
            "training_state_path": str(self.training_state_path),
            "training_run_receipt_sha256": self.training_run_receipt_sha256,
            "weights_path": str(self.weights_path),
        }


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _tensor_sha256(value: Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode())
    digest.update(_canonical_json(list(tensor.shape)).encode())
    digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _state_dict_sha256(state_dict: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(b"\x00")
        digest.update(str(tensor.dtype).encode())
        digest.update(b"\x00")
        digest.update(_canonical_json(list(tensor.shape)).encode())
        digest.update(b"\x00")
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _numpy_rng_sha256(state: tuple[Any, ...]) -> str:
    algorithm, values, position, has_gauss, cached_gaussian = state
    digest = hashlib.sha256()
    digest.update(str(algorithm).encode())
    digest.update(np.asarray(values).tobytes(order="C"))
    digest.update(str(position).encode())
    digest.update(str(has_gauss).encode())
    digest.update(repr(cached_gaussian).encode())
    return digest.hexdigest()


def _python_rng_sha256(state: object) -> str:
    return hashlib.sha256(repr(state).encode()).hexdigest()


def _model_config_payload(config: TrainingRunConfig) -> dict[str, Any]:
    return config.model.model_dump(mode="json")


def _build_model(config: TrainingRunConfig) -> HybridAcneFusion:
    return HybridAcneFusion(
        global_encoder=ConvGlobalContextEncoder(
            output_channels=config.model.global_output_channels
        ),
        config=HybridModelConfig(
            native_channels=config.model.native_channels,
            fusion_channels=config.model.fusion_channels,
            candidate_hidden_channels=config.model.candidate_hidden_channels,
            uncertainty_embedding_channels=config.model.uncertainty_embedding_channels,
        ),
    )


def load_training_catalog(
    config: TrainingRunConfig,
) -> GovernedDatasetCatalog:
    """Load every declared role before model construction or RNG consumption."""

    protected, registry_sha256 = load_protected_identities(config.protected_identity_registry)
    policy = ImageIntakePolicy(max_encoded_bytes=config.max_encoded_bytes)
    datasets = tuple(
        load_governed_dataset(
            root=source.root,
            manifest_path=source.manifest,
            asset_index_path=source.asset_index,
            annotations_path=source.annotations,
            operation=source.operation,
            protected_identities=protected,
            intake_policy=policy,
        )
        for source in config.datasets
    )
    catalog = GovernedDatasetCatalog(
        datasets=datasets,
        protected_registry_sha256=registry_sha256,
    )
    for source, dataset in zip(config.datasets, catalog.datasets, strict=True):
        if (
            dataset.manifest.role.value == "train"
            and source.operation is not DataOperation.SUPERVISED_TRAIN
        ):
            raise TrainingExecutionError(
                "every train-role source in this supervised runner must request supervised_train"
            )
    if not catalog.train_datasets:
        raise TrainingExecutionError("no train-role dataset survived policy validation")

    fixture_flags = {dataset.manifest.software_fixture_only for dataset in catalog.train_datasets}
    if config.purpose == "software_fixture" and fixture_flags != {True}:
        raise TrainingExecutionError(
            "software_fixture runs require only fixture-marked train sources"
        )
    if config.purpose == "model_development" and True in fixture_flags:
        raise TrainingExecutionError(
            "fixture-marked data cannot enter a model_development checkpoint"
        )
    scopes = {
        scope for dataset in catalog.train_datasets for scope in dataset.manifest.annotation_scopes
    }
    missing = set(config.enabled_tasks) - scopes
    if missing:
        raise TrainingExecutionError(
            f"enabled tasks have no admitted train-source supervision: {sorted(missing)}"
        )
    return catalog


def _enabled_supervision_count(
    prepared: PreparedTrainingSample,
    config: TrainingRunConfig,
) -> int:
    count = 0
    if "assessable_skin_roi" in config.enabled_tasks:
        count += int(prepared.assessable_skin_roi.valid.sum())
    if "trusted_lesion_locations" in config.enabled_tasks:
        count += int(prepared.proposal.valid.sum())
    for task in config.enabled_tasks:
        if task not in {"assessable_skin_roi", "trusted_lesion_locations"}:
            count += int(prepared.categorical[task].valid.sum())
    return count


def _empty_class_positive_counts() -> dict[str, dict[str, int]]:
    return {
        task: {class_name: 0 for class_name in order} for task, order in TASK_CLASS_ORDERS.items()
    }


def _add_class_positive_counts(
    counts: dict[str, dict[str, int]],
    prepared: PreparedTrainingSample,
    config: TrainingRunConfig,
) -> None:
    """Count only categorical rows whose source-aware mask is valid."""

    for task, order in TASK_CLASS_ORDERS.items():
        if task not in config.enabled_tasks:
            continue
        targets = prepared.categorical[task]
        valid_targets = targets.target[targets.valid]
        for class_index, class_name in enumerate(order):
            counts[task][class_name] += int((valid_targets == class_index).sum())


def _losses(
    model_output: Any,
    prepared: PreparedTrainingSample,
    config: TrainingRunConfig,
) -> dict[str, Tensor]:
    weights = config.loss_weights
    losses: dict[str, Tensor] = {}
    if "assessable_skin_roi" in config.enabled_tasks:
        losses["assessable_skin_roi"] = weights.assessable_skin_roi * (
            masked_binary_cross_entropy_with_logits(
                model_output.assessable_skin_roi_logits,
                prepared.assessable_skin_roi.target,
                prepared.assessable_skin_roi.valid,
            )
        )
    if "trusted_lesion_locations" in config.enabled_tasks:
        if config.proposal_objective == "gaussian_focal_learned_geometry_v1":
            geometry = prepared.proposal_geometry
            if geometry is None:
                raise TrainingExecutionError(
                    "gaussian focal objective requires prepared geometry targets"
                )
            losses["trusted_lesion_locations"] = weights.proposal * penalty_reduced_focal_loss(
                model_output.proposals.center_logits,
                geometry.gaussian,
                geometry.center_positive,
                prepared.proposal.valid,
            )
            losses["proposal_offset"] = weights.proposal_offset * masked_smooth_l1(
                torch.sigmoid(model_output.proposals.center_offsets),
                geometry.offsets,
                geometry.offset_valid,
            )
            losses["proposal_radius"] = weights.proposal_radius * masked_smooth_l1(
                model_output.proposals.log_radii,
                geometry.log_radii,
                geometry.radius_valid,
            )
        else:
            losses["trusted_lesion_locations"] = weights.proposal * (
                masked_binary_cross_entropy_with_logits(
                    model_output.proposals.center_logits,
                    prepared.proposal.target,
                    prepared.proposal.valid,
                )
            )
    categorical_logits = {
        "finding_state": model_output.candidates.state_logits,
        "active_type": model_output.candidates.subtypes.active,
        "post_inflammatory_type": model_output.candidates.subtypes.post_inflammatory,
        "scar_type": model_output.candidates.subtypes.scar,
        "hard_negative_type": model_output.candidates.subtypes.hard_negative,
    }
    categorical_weights = {
        "finding_state": weights.finding_state,
        "active_type": weights.active_type,
        "post_inflammatory_type": weights.post_inflammatory_type,
        "scar_type": weights.scar_type,
        "hard_negative_type": weights.hard_negative_type,
    }
    for task, logits in categorical_logits.items():
        if task not in config.enabled_tasks:
            continue
        targets = prepared.categorical[task]
        losses[task] = categorical_weights[task] * masked_cross_entropy(
            logits,
            targets.target,
            targets.valid,
        )
    return losses


def _require_new_output(path: Path) -> None:
    ensure_checkpoint_target(path)
    if path.exists():
        raise TrainingExecutionError(f"refusing to overwrite immutable run artifact: {path.name}")


def _atomic_torch_artifact(path: Path, artifact: dict[str, Any]) -> None:
    ensure_checkpoint_target(path)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".dermamap-checkpoint-",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
        torch.save(artifact, temporary_path)
        with temporary_path.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary_path.chmod(0o600)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _atomic_json_receipt(path: Path, receipt: dict[str, Any]) -> None:
    ensure_checkpoint_target(path)
    payload = _canonical_json_receipt(receipt)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".dermamap-receipt-",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.chmod(0o400)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _canonical_json_receipt(receipt: dict[str, Any]) -> bytes:
    return f"{_canonical_json(receipt)}\n".encode()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_resume_state(
    path: Path,
    *,
    config: TrainingRunConfig,
    data_sha256: str,
) -> tuple[dict[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise TrainingExecutionError("resume state must be a regular non-symlink file")
    artifact_sha256 = _file_sha256(path)
    if artifact_sha256 != config.resume_state_sha256:
        raise TrainingExecutionError("resume state SHA-256 does not match the pinned config")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise TrainingExecutionError("resume state is not a safe loadable artifact") from exc
    if not isinstance(state, dict):
        raise TrainingExecutionError("resume state root must be a dictionary")
    expected = {
        "checkpoint_schema_version": "dermamap.governed-training-state.v1",
        "config_resume_compatibility_sha256": config.resume_compatibility_sha256,
        "data_sha256": data_sha256,
        "ontology_fingerprint": ONTOLOGY_FINGERPRINT,
        "run_id": config.run_id,
    }
    for key, value in expected.items():
        if state.get(key) != value:
            raise TrainingExecutionError(f"resume state does not match current {key}")
    completed_epochs = state.get("completed_epochs")
    if (
        isinstance(completed_epochs, bool)
        or not isinstance(completed_epochs, int)
        or completed_epochs < 1
        or completed_epochs >= config.epochs
    ):
        raise TrainingExecutionError(
            "resume state completed_epochs must be below the configured target epochs"
        )
    return state, artifact_sha256


def run_training(loaded: LoadedTrainingRunConfig) -> TrainingRunResult:
    """Execute or resume a deterministic run and emit three immutable artifacts."""

    config = loaded.config
    catalog = load_training_catalog(config)
    for output in (
        config.checkpoint_output,
        config.training_state_output,
        config.receipt_output,
    ):
        _require_new_output(output)
    references = tuple(
        (dataset, index)
        for dataset in sorted(
            catalog.train_datasets,
            key=lambda item: item.manifest.dataset_id,
        )
        for index in range(len(dataset))
    )
    if not references:
        raise TrainingExecutionError("no admitted train samples are available")
    resume: dict[str, Any] | None = None
    resume_artifact_sha256: str | None = None
    if config.resume_state is not None:
        resume, resume_artifact_sha256 = _load_resume_state(
            config.resume_state,
            config=config,
            data_sha256=catalog.data_fingerprint,
        )

    prior_python_state = random.getstate()
    prior_numpy_state = np.random.get_state()
    prior_torch_state = torch.get_rng_state()
    prior_deterministic = torch.are_deterministic_algorithms_enabled()
    prior_threads = torch.get_num_threads()
    try:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(config.cpu_threads)

        python_before = random.getstate()
        numpy_before = np.random.get_state()
        torch_before = torch.get_rng_state().clone()
        order_generator = torch.Generator(device="cpu")
        order_generator.manual_seed(config.seed)
        order_before = order_generator.get_state().clone()

        model = _build_model(config).to(config.device)
        initial_model_sha256 = _state_dict_sha256(model.state_dict())
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        start_epoch = 0
        loss_history: list[dict[str, Any]] = []
        valid_counts = {task: 0 for task in config.enabled_tasks}
        class_positive_counts = _empty_class_positive_counts()
        proposal_positive_count = 0
        roi_positive_count = 0
        roi_negative_count = 0
        skipped = 0
        step = 0
        root_rng_hashes = {
            "numpy_initial_state_sha256": _numpy_rng_sha256(numpy_before),
            "order_generator_initial_state_sha256": _tensor_sha256(order_before),
            "python_initial_state_sha256": _python_rng_sha256(python_before),
            "torch_cpu_initial_state_sha256": _tensor_sha256(torch_before),
        }
        if resume is not None:
            try:
                model.load_state_dict(resume["model_state_dict"], strict=True)
                optimizer.load_state_dict(resume["optimizer_state_dict"])
                torch.set_rng_state(resume["torch_cpu_rng_state"])
                order_generator.set_state(resume["order_generator_state"])
                start_epoch = int(resume["completed_epochs"])
                loss_history = list(resume["loss_history"])
                valid_counts = {
                    str(key): int(value)
                    for key, value in dict(resume["valid_supervision_counts"]).items()
                }
                resumed_class_support = ClassPositiveSupervisionCounts.model_validate(
                    resume["class_positive_supervision_counts"]
                )
                class_positive_counts = {
                    task: dict(getattr(resumed_class_support, task)) for task in TASK_CLASS_ORDERS
                }
                proposal_positive_count = int(resume["proposal_positive_supervision_count"])
                roi_positive_count = int(resume["roi_positive_supervision_count"])
                roi_negative_count = int(resume["roi_negative_supervision_count"])
                skipped = int(resume["skipped_unsupervised_samples"])
                step = int(resume["steps"])
                initial_model_sha256 = str(resume["initial_model_state_sha256"])
                root_rng_hashes = {
                    str(key): str(value) for key, value in dict(resume["root_rng_hashes"]).items()
                }
            except (KeyError, TypeError, RuntimeError, ValueError) as exc:
                raise TrainingExecutionError("resume state payload is incomplete") from exc
        model.train()

        resumed_from_step = step
        for epoch in range(start_epoch, config.epochs):
            order = torch.randperm(len(references), generator=order_generator).tolist()
            for order_index in order:
                dataset, sample_index = references[order_index]
                governed_sample = dataset[sample_index]
                prepared = prepare_training_sample(
                    governed_sample,
                    global_side_px=config.global_side_px,
                    tile_side_px=config.tile_side_px,
                    tile_overlap_px=config.tile_overlap_px,
                    max_tiles=config.max_tiles,
                    illumination_normalisation=config.illumination_normalisation,
                    build_geometry_targets=(
                        config.proposal_objective == "gaussian_focal_learned_geometry_v1"
                    ),
                )
                if _enabled_supervision_count(prepared, config) == 0:
                    skipped += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                output = model(prepared.batch, prepared.candidate_sites)
                losses = _losses(output, prepared, config)
                if not losses:
                    raise TrainingExecutionError("no enabled loss was constructed")
                total = torch.stack(tuple(losses.values())).sum()
                if not bool(torch.isfinite(total)):
                    raise TrainingExecutionError("training produced a non-finite loss")
                total.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config.max_gradient_norm,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                step += 1

                if "trusted_lesion_locations" in valid_counts:
                    valid_counts["trusted_lesion_locations"] += int(prepared.proposal.valid.sum())
                    proposal_positive_count += int(
                        (prepared.proposal.valid & (prepared.proposal.target > 0.5)).sum()
                    )
                if "assessable_skin_roi" in valid_counts:
                    roi_valid = prepared.assessable_skin_roi.valid
                    roi_target = prepared.assessable_skin_roi.target > 0.5
                    valid_counts["assessable_skin_roi"] += int(roi_valid.sum())
                    roi_positive_count += int((roi_valid & roi_target).sum())
                    roi_negative_count += int((roi_valid & ~roi_target).sum())
                for task in prepared.categorical:
                    if task in valid_counts:
                        valid_counts[task] += int(prepared.categorical[task].valid.sum())
                _add_class_positive_counts(class_positive_counts, prepared, config)
                loss_history.append(
                    {
                        "asset_id": prepared.asset_id,
                        "dataset_id": prepared.dataset_id,
                        "epoch": epoch,
                        "gradient_norm": float(gradient_norm.detach()),
                        "losses": {
                            name: float(value.detach()) for name, value in sorted(losses.items())
                        },
                        "step": step,
                        "total": float(total.detach()),
                    }
                )

        if step == resumed_from_step:
            raise TrainingExecutionError(
                "all newly scheduled samples were masked; no optimizer step was permitted"
            )
        final_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
        final_model_sha256 = _state_dict_sha256(final_state)
        torch_after = torch.get_rng_state().clone()
        order_after = order_generator.get_state().clone()
        python_after = random.getstate()
        numpy_after = np.random.get_state()

        model_config_payload = _model_config_payload(config)
        model_config_sha256 = hashlib.sha256(
            _canonical_json(model_config_payload).encode()
        ).hexdigest()
        annotation_contract_sha256 = hashlib.sha256(ANNOTATION_SCHEMA_VERSION.encode()).hexdigest()
        mean_total_loss = sum(float(item["total"]) for item in loss_history) / len(loss_history)
        class_support = ClassPositiveSupervisionCounts.model_validate(
            {
                **class_positive_counts,
                "schema_version": "dermamap.class-positive-supervision-counts.v1",
            }
        )
        for task in TASK_CLASS_ORDERS:
            if class_support.total_for_task(task) != valid_counts.get(task, 0):
                raise TrainingExecutionError(
                    f"{task} per-class counts do not match valid supervised rows"
                )
        training_state = {
            "checkpoint_schema_version": "dermamap.governed-training-state.v1",
            "completed_epochs": config.epochs,
            "class_positive_supervision_counts": class_support.model_dump(mode="json"),
            "config_resume_compatibility_sha256": config.resume_compatibility_sha256,
            "data_sha256": catalog.data_fingerprint,
            "initial_model_state_sha256": initial_model_sha256,
            "loss_history": loss_history,
            "model_state_dict": final_state,
            "ontology_fingerprint": ONTOLOGY_FINGERPRINT,
            "optimizer_state_dict": optimizer.state_dict(),
            "order_generator_state": order_after,
            "proposal_positive_supervision_count": proposal_positive_count,
            "roi_positive_supervision_count": roi_positive_count,
            "roi_negative_supervision_count": roi_negative_count,
            "root_rng_hashes": root_rng_hashes,
            "run_id": config.run_id,
            "skipped_unsupervised_samples": skipped,
            "steps": step,
            "torch_cpu_rng_state": torch_after,
            "valid_supervision_counts": valid_counts,
        }
        _atomic_torch_artifact(config.training_state_output, training_state)
        state_file_sha256 = _file_sha256(config.training_state_output)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        architecture_metadata = {
            "architecture_id": "dermamap.hybrid-conv-global-roi.v2",
            "runtime_downloads_allowed": False,
            "global_output_channels": config.model.global_output_channels,
            "native_channels": list(config.model.native_channels),
            "fusion_channels": config.model.fusion_channels,
            "candidate_hidden_channels": config.model.candidate_hidden_channels,
            "uncertainty_embedding_channels": config.model.uncertainty_embedding_channels,
        }
        preprocessing_metadata = {
            "schema_version": "dermamap.hybrid-preprocessing.v1",
            "colour_space": "srgb",
            "pixel_scale": "zero_to_one",
            "exif_orientation": "apply_before_tensorization",
            "illumination_normalisation": config.illumination_normalisation,
            "global_resize": "letterbox_bilinear",
            "global_side_px": config.global_side_px,
            "tile_resize": "preserve_native_or_upsample_short_side",
            "tile_side_px": config.tile_side_px,
            "tile_overlap_px": config.tile_overlap_px,
            "max_tiles": config.max_tiles,
        }
        roi_runtime_ready = roi_positive_count > 0 and roi_negative_count > 0
        supervised_tasks = tuple(
            sorted(
                task
                for task, count in valid_counts.items()
                if count > 0
                and (task != "trusted_lesion_locations" or proposal_positive_count > 0)
                and (task != "assessable_skin_roi" or roi_runtime_ready)
            )
        )
        proposal_geometry_mode = (
            "learned_offset_radius_v1"
            if (
                config.proposal_objective == "gaussian_focal_learned_geometry_v1"
                and "trusted_lesion_locations" in supervised_tasks
            )
            else "fixed_cell_center_min_radius"
        )
        runtime_signal_policy = {
            "schema_version": "dermamap.runtime-signal-policy.v3",
            "supervised_tasks": list(supervised_tasks),
            "proposal_geometry_mode": proposal_geometry_mode,
            "candidate_sampling_mode": CANDIDATE_SAMPLING_MODE,
            "assessable_skin_roi_mode": "supervised_stride4_cell_center_threshold",
            "assessable_skin_roi_target_geometry": "source_mask_cell_center_nearest_binary",
            "assessable_skin_roi_loss": "masked_binary_cross_entropy_with_logits",
            "assessable_skin_roi_positive_supervision_count": roi_positive_count,
            "assessable_skin_roi_negative_supervision_count": roi_negative_count,
            "class_positive_supervision_counts": class_support.model_dump(mode="json"),
            "image_uncertainty_mode": "deterministic_resolution_only",
            "candidate_variance_mode": "disabled",
            "deep_lesion_mode": "disabled",
            "region_mapping_mode": "disabled",
        }
        receipt: dict[str, Any] = {
            "annotation_contract": {
                "schema_version": ANNOTATION_SCHEMA_VERSION,
                "schema_version_sha256": annotation_contract_sha256,
            },
            "artifacts": {
                "training_state": {
                    "filename": config.training_state_output.name,
                    "sha256": state_file_sha256,
                },
                "model_checkpoint": {
                    "checkpoint_schema_version": "dermamap.hybrid-checkpoint.v1",
                    "filename": config.checkpoint_output.name,
                    "state_dict_sha256": final_model_sha256,
                },
            },
            "clinical_accuracy_established": False,
            "config": {
                "file_sha256": loaded.config_file_sha256,
                "resolved_semantic_sha256": loaded.config_semantic_sha256,
                "resume_compatibility_sha256": config.resume_compatibility_sha256,
                "schema_version": config.schema_version,
            },
            "data": {
                "composite_sha256": catalog.data_fingerprint,
                "datasets": [
                    dataset.fingerprint.to_dict()
                    for dataset in sorted(
                        catalog.datasets,
                        key=lambda item: item.manifest.dataset_id,
                    )
                ],
                "protected_registry_sha256": catalog.protected_registry_sha256,
            },
            "execution": {
                "completed_epochs": config.epochs,
                "class_positive_supervision_counts": class_support.model_dump(mode="json"),
                "device": config.device,
                "enabled_tasks": list(config.enabled_tasks),
                "mean_total_loss": mean_total_loss,
                "resume_state_sha256": resume_artifact_sha256,
                "skipped_unsupervised_samples": skipped,
                "steps": step,
                "proposal_positive_supervision_count": proposal_positive_count,
                "roi_positive_supervision_count": roi_positive_count,
                "roi_negative_supervision_count": roi_negative_count,
                "runtime_supervised_tasks": list(supervised_tasks),
                "valid_supervision_counts": valid_counts,
            },
            "model": {
                "architecture": "dermamap.hybrid-conv-global-roi.v2",
                "architecture_metadata": architecture_metadata,
                "config": model_config_payload,
                "config_sha256": model_config_sha256,
                "final_state_sha256": final_model_sha256,
                "foundation_checkpoint": None,
                "initial_state_sha256": initial_model_sha256,
                "parameter_count": parameter_count,
                "preprocessing": preprocessing_metadata,
                "runtime_downloads_used": False,
                "runtime_signal_policy": runtime_signal_policy,
            },
            "ontology": {
                "fingerprint": ONTOLOGY_FINGERPRINT,
                "version": ONTOLOGY_VERSION,
            },
            "purpose": config.purpose,
            "receipt_schema_version": "dermamap.governed-training-receipt.v1",
            "release_eligible": False,
            "rng_provenance": {
                **root_rng_hashes,
                "deterministic_algorithms": True,
                "numpy_final_state_sha256": _numpy_rng_sha256(numpy_after),
                "numpy_version": np.__version__,
                "order_generator_final_state_sha256": _tensor_sha256(order_after),
                "python_final_state_sha256": _python_rng_sha256(python_after),
                "python_version": sys.version.split()[0],
                "seed": config.seed,
                "torch_cpu_final_state_sha256": _tensor_sha256(torch_after),
                "torch_version": str(torch.__version__),
            },
            "run_id": config.run_id,
        }
        receipt_payload = _canonical_json_receipt(receipt)
        training_run_receipt_sha256 = hashlib.sha256(receipt_payload).hexdigest()
        checkpoint_metadata = CheckpointMetadata.model_validate(
            {
                "schema_version": "dermamap.hybrid-checkpoint.v1",
                "model_contract": "dermamap.hybrid-acne-evidence.v1",
                "ontology_version": ONTOLOGY_VERSION,
                "ontology_fingerprint": ONTOLOGY_FINGERPRINT,
                "training_status": "trained",
                "training_run_id": config.run_id,
                "training_run_receipt_sha256": training_run_receipt_sha256,
                "parameter_count": parameter_count,
                "architecture": architecture_metadata,
                "preprocessing": preprocessing_metadata,
                "runtime_signal_policy": runtime_signal_policy,
            }
        )
        checkpoint_artifact = {
            "metadata": checkpoint_metadata.model_dump(mode="json"),
            "state_dict": final_state,
        }
        _atomic_torch_artifact(config.checkpoint_output, checkpoint_artifact)
        checkpoint_file_sha256 = _file_sha256(config.checkpoint_output)
        _atomic_json_receipt(config.receipt_output, receipt)
        return TrainingRunResult(
            weights_path=config.checkpoint_output,
            training_state_path=config.training_state_output,
            receipt_path=config.receipt_output,
            config_sha256=loaded.config_semantic_sha256,
            data_sha256=catalog.data_fingerprint,
            model_state_sha256=final_model_sha256,
            checkpoint_file_sha256=checkpoint_file_sha256,
            training_run_receipt_sha256=training_run_receipt_sha256,
            steps=step,
            skipped_unsupervised_samples=skipped,
            mean_total_loss=mean_total_loss,
        )
    except (DatasetIndexError, RuntimeError, ValueError) as exc:
        if isinstance(exc, TrainingExecutionError):
            raise
        raise TrainingExecutionError(str(exc)) from exc
    finally:
        random.setstate(prior_python_state)
        np.random.set_state(prior_numpy_state)
        torch.set_rng_state(prior_torch_state)
        torch.use_deterministic_algorithms(prior_deterministic)
        torch.set_num_threads(prior_threads)
