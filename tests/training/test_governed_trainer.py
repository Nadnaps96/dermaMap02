from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from dermamap_acnefusion.inference.checkpoint_engine import CheckpointMetadata
from dermamap_acnefusion.training import (
    TrainingExecutionError,
    load_training_run_config,
    run_training,
    write_software_fixture,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTECTED_REGISTRY = PROJECT_ROOT / "governance" / "protected_challenge_images.v1.json"


def _write_config(path: Path, config) -> Path:
    path.write_text(f"{config.canonical_json()}\n", encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_fixture_run_writes_weights_state_and_canonical_receipt(tmp_path: Path) -> None:
    config_path = write_software_fixture(
        tmp_path / "fixture",
        protected_identity_registry=PROTECTED_REGISTRY,
    )

    result = run_training(load_training_run_config(config_path))

    checkpoint = torch.load(result.weights_path, map_location="cpu", weights_only=True)
    state = torch.load(result.training_state_path, map_location="cpu", weights_only=True)
    receipt_text = result.receipt_path.read_text(encoding="utf-8")
    receipt = json.loads(receipt_text)
    assert (
        receipt_text
        == json.dumps(
            receipt,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )
    assert set(checkpoint) == {"metadata", "state_dict"}
    metadata = CheckpointMetadata.model_validate(checkpoint["metadata"])
    assert metadata.schema_version == "dermamap.hybrid-checkpoint.v1"
    assert metadata.model_contract == "dermamap.hybrid-acne-evidence.v1"
    assert metadata.training_status == "trained"
    assert metadata.training_run_id == "software-fixture-run"
    assert metadata.training_run_receipt_sha256 == _sha256(result.receipt_path)
    assert metadata.training_run_receipt_sha256 == result.training_run_receipt_sha256
    assert metadata.architecture.architecture_id == "dermamap.hybrid-conv-global-roi.v2"
    assert metadata.architecture.runtime_downloads_allowed is False
    assert metadata.architecture.global_output_channels >= 8
    assert min(metadata.architecture.native_channels) >= 8
    assert metadata.architecture.fusion_channels >= 8
    assert metadata.architecture.candidate_hidden_channels >= 8
    assert metadata.preprocessing.global_side_px == 32
    assert metadata.preprocessing.tile_side_px == 32
    assert metadata.preprocessing.tile_overlap_px == 8
    assert metadata.preprocessing.max_tiles == 1
    assert metadata.runtime_signal_policy.supervised_tasks == (
        "active_type",
        "assessable_skin_roi",
        "finding_state",
        "trusted_lesion_locations",
    )
    assert metadata.runtime_signal_policy.proposal_geometry_mode == "fixed_cell_center_min_radius"
    assert (
        metadata.runtime_signal_policy.assessable_skin_roi_mode
        == "supervised_stride4_cell_center_threshold"
    )
    assert metadata.runtime_signal_policy.assessable_skin_roi_positive_supervision_count > 0
    assert metadata.runtime_signal_policy.assessable_skin_roi_negative_supervision_count > 0
    assert metadata.runtime_signal_policy.image_uncertainty_mode == "deterministic_resolution_only"
    assert metadata.runtime_signal_policy.candidate_variance_mode == "disabled"
    assert metadata.runtime_signal_policy.deep_lesion_mode == "disabled"
    assert metadata.runtime_signal_policy.region_mapping_mode == "disabled"
    assert metadata.parameter_count > 0
    assert metadata.parameter_count == sum(
        value.numel()
        for name, value in checkpoint["state_dict"].items()
        if name.endswith(".weight") or name.endswith(".bias")
    )
    assert checkpoint["state_dict"] and all(
        isinstance(value, torch.Tensor) for value in checkpoint["state_dict"].values()
    )
    assert state["checkpoint_schema_version"] == "dermamap.governed-training-state.v1"
    assert receipt["receipt_schema_version"] == "dermamap.governed-training-receipt.v1"
    assert receipt["model"]["architecture"] == "dermamap.hybrid-conv-global-roi.v2"
    assert receipt["model"]["foundation_checkpoint"] is None
    assert receipt["model"]["runtime_downloads_used"] is False
    assert receipt["ontology"]["fingerprint"]
    assert receipt["data"]["composite_sha256"] == result.data_sha256
    assert receipt["config"]["resolved_semantic_sha256"] == result.config_sha256
    assert receipt["rng_provenance"]["seed"] == 17
    assert receipt["execution"]["proposal_positive_supervision_count"] == 1
    assert receipt["execution"]["roi_positive_supervision_count"] > 0
    assert receipt["execution"]["roi_negative_supervision_count"] > 0
    assert receipt["artifacts"]["model_checkpoint"]["state_dict_sha256"] == (
        result.model_state_sha256
    )
    assert result.checkpoint_file_sha256 == _sha256(result.weights_path)
    assert receipt["artifacts"]["training_state"]["sha256"] == _sha256(result.training_state_path)
    assert receipt["release_eligible"] is False
    assert receipt["clinical_accuracy_established"] is False


def test_resume_matches_uninterrupted_training_exactly(tmp_path: Path) -> None:
    config_path = write_software_fixture(
        tmp_path / "fixture",
        protected_identity_registry=PROTECTED_REGISTRY,
    )
    first_loaded = load_training_run_config(config_path)
    first = run_training(first_loaded)
    base = first_loaded.config

    resumed_config = base.model_copy(
        update={
            "epochs": 2,
            "resume_state": first.training_state_path,
            "resume_state_sha256": _sha256(first.training_state_path),
            "checkpoint_output": tmp_path / "resumed-weights.pt",
            "training_state_output": tmp_path / "resumed-state.pt",
            "receipt_output": tmp_path / "resumed-receipt.json",
        }
    )
    uninterrupted_config = base.model_copy(
        update={
            "epochs": 2,
            "checkpoint_output": tmp_path / "full-weights.pt",
            "training_state_output": tmp_path / "full-state.pt",
            "receipt_output": tmp_path / "full-receipt.json",
        }
    )
    resumed = run_training(
        load_training_run_config(_write_config(tmp_path / "resumed-run.json", resumed_config))
    )
    uninterrupted = run_training(
        load_training_run_config(_write_config(tmp_path / "full-run.json", uninterrupted_config))
    )

    assert resumed.model_state_sha256 == uninterrupted.model_state_sha256
    assert resumed.steps == uninterrupted.steps == 2
    resumed_receipt = json.loads(resumed.receipt_path.read_text(encoding="utf-8"))
    full_receipt = json.loads(uninterrupted.receipt_path.read_text(encoding="utf-8"))
    assert resumed_receipt["execution"]["resume_state_sha256"] == _sha256(first.training_state_path)
    assert full_receipt["execution"]["resume_state_sha256"] is None
    resumed_checkpoint = torch.load(
        resumed.weights_path,
        map_location="cpu",
        weights_only=True,
    )
    full_checkpoint = torch.load(
        uninterrupted.weights_path,
        map_location="cpu",
        weights_only=True,
    )
    resumed_weights = resumed_checkpoint["state_dict"]
    full_weights = full_checkpoint["state_dict"]
    assert resumed_weights.keys() == full_weights.keys()
    for name in resumed_weights:
        torch.testing.assert_close(resumed_weights[name], full_weights[name], rtol=0, atol=0)


def test_immutable_artifacts_are_never_overwritten(tmp_path: Path) -> None:
    config_path = write_software_fixture(
        tmp_path / "fixture",
        protected_identity_registry=PROTECTED_REGISTRY,
    )
    loaded = load_training_run_config(config_path)
    run_training(loaded)

    with pytest.raises(TrainingExecutionError, match="refusing to overwrite"):
        run_training(loaded)
