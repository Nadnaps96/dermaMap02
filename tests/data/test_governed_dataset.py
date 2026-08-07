from __future__ import annotations

from copy import copy
from pathlib import Path

import pytest

from dermamap_acnefusion.data import (
    DataOperation,
    DatasetIndexError,
    DatasetRole,
    GovernedDatasetCatalog,
    load_governed_dataset,
    load_protected_identities,
)
from dermamap_acnefusion.training import (
    load_training_run_config,
    prepare_training_sample,
    write_software_fixture,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTECTED_REGISTRY = PROJECT_ROOT / "governance" / "protected_challenge_images.v1.json"


def _dataset(tmp_path: Path):
    config_path = write_software_fixture(
        tmp_path / "fixture",
        protected_identity_registry=PROTECTED_REGISTRY,
    )
    loaded = load_training_run_config(config_path)
    source = loaded.config.datasets[0]
    protected, registry_sha256 = load_protected_identities(PROTECTED_REGISTRY)
    dataset = load_governed_dataset(
        root=source.root,
        manifest_path=source.manifest,
        asset_index_path=source.asset_index,
        annotations_path=source.annotations,
        operation=DataOperation.SUPERVISED_TRAIN,
        protected_identities=protected,
    )
    return dataset, registry_sha256


def test_admitted_asset_is_rehashed_decoded_and_joined_to_exact_annotation(
    tmp_path: Path,
) -> None:
    dataset, _ = _dataset(tmp_path)

    sample = dataset[0]

    assert sample.asset.asset_id == sample.annotation.image_id
    assert sample.decoded.encoded_sha256 == sample.asset.encoded_sha256
    assert sample.annotation.source.patient_group_id == sample.asset.patient_group_id
    assert dataset.fingerprint.asset_index_sha256 == dataset.manifest.file_manifest_sha256
    assert dataset.fingerprint.annotations_sha256 == dataset.manifest.annotations_sha256


def test_asset_mutation_after_admission_fails_before_batching(tmp_path: Path) -> None:
    dataset, _ = _dataset(tmp_path)
    asset_path = dataset.root / dataset.assets[0].relative_image_path
    asset_path.write_bytes(asset_path.read_bytes() + b"mutation")

    with pytest.raises(DatasetIndexError, match="changed after admission"):
        dataset[0]


def test_protected_identity_is_rejected_even_from_train_role(tmp_path: Path) -> None:
    dataset, _ = _dataset(tmp_path)
    source = load_training_run_config(tmp_path / "fixture" / "run.json").config.datasets[0]

    with pytest.raises(DatasetIndexError, match="protected challenge encoded"):
        load_governed_dataset(
            root=source.root,
            manifest_path=source.manifest,
            asset_index_path=source.asset_index,
            annotations_path=source.annotations,
            operation=DataOperation.SUPERVISED_TRAIN,
            protected_identities=frozenset({dataset.assets[0].encoded_sha256}),
        )


def test_catalog_rejects_patient_group_crossing_train_and_validation(
    tmp_path: Path,
) -> None:
    train, registry_sha256 = _dataset(tmp_path)
    validation = copy(train)
    validation.manifest = train.manifest.model_copy(
        update={
            "dataset_id": "software-fixture-validation",
            "role": DatasetRole.VALIDATION,
        }
    )

    with pytest.raises(DatasetIndexError, match="crosses train and validation"):
        GovernedDatasetCatalog(
            datasets=(train, validation),
            protected_registry_sha256=registry_sha256,
        )


def test_source_missing_subtype_scope_produces_mask_not_negative(
    tmp_path: Path,
) -> None:
    dataset, _ = _dataset(tmp_path)
    prepared = prepare_training_sample(
        dataset[0],
        global_side_px=32,
        tile_side_px=32,
        tile_overlap_px=8,
        max_tiles=1,
    )

    assert prepared.categorical["active_type"].valid.tolist() == [True]
    assert prepared.categorical["scar_type"].target.tolist() == [-1]
    assert prepared.categorical["scar_type"].valid.tolist() == [False]
    assert prepared.categorical["hard_negative_type"].valid.tolist() == [False]
