from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from tools.verify_clean_room import (
    PROJECT_ROOT,
    GovernanceError,
    load_governance,
    scan_tree,
    verify_project,
)


def _codes(root: Path, **kwargs: object) -> set[str]:
    return {item.code for item in scan_tree(root, **kwargs)}


def test_governance_records_are_valid_and_default_deny() -> None:
    state = load_governance(PROJECT_ROOT)

    assert len(state.protected_encoded_sha256) == 44
    assert len(state.protected_canonical_sha256) == 44
    assert len(state.prohibited_artifact_sha256) == 56


def test_challenge_sentinel_contains_hash_pairs_only() -> None:
    payload = json.loads(
        (PROJECT_ROOT / "governance/protected_challenge_images.v1.json").read_text(encoding="utf-8")
    )

    assert payload["image_count"] == 44
    assert len(payload["images"]) == 44
    assert all(set(item) == {"canonical_sha256", "encoded_sha256"} for item in payload["images"])
    assert len({item["encoded_sha256"] for item in payload["images"]}) == 44
    assert len({item["canonical_sha256"] for item in payload["images"]}) == 44


def test_every_current_source_is_unapproved() -> None:
    payload = json.loads(
        (PROJECT_ROOT / "governance/source_registry.v1.json").read_text(encoding="utf-8")
    )

    assert payload["default_state"] == "quarantined"
    assert payload["sources"]
    assert all(source["production_training_approved"] is False for source in payload["sources"])
    assert all(source["research_training_approved"] is False for source in payload["sources"])


def test_current_project_has_no_boundary_violations() -> None:
    assert verify_project(PROJECT_ROOT) == []


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".webp", ".dcm"])
def test_raster_suffixes_are_rejected(tmp_path: Path, suffix: str) -> None:
    (tmp_path / f"capture{suffix}").write_bytes(b"not-even-an-image")

    assert "raster_file" in _codes(tmp_path)


def test_raster_magic_is_rejected_even_with_renamed_extension(tmp_path: Path) -> None:
    (tmp_path / "renamed.dat").write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 32)

    assert "raster_payload" in _codes(tmp_path)


@pytest.mark.parametrize("suffix", [".pt", ".onnx", ".safetensors", ".npy"])
def test_weight_and_array_suffixes_are_rejected(tmp_path: Path, suffix: str) -> None:
    (tmp_path / f"artifact{suffix}").write_bytes(b"placeholder")

    assert "weight_or_array_file" in _codes(tmp_path)


def test_symlinks_are_rejected_without_following_them(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("safe", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")

    assert "symlink" in _codes(tmp_path)


def test_parent_directory_escape_reference_is_rejected(tmp_path: Path) -> None:
    escape = "." + "." + "/outside.json"
    (tmp_path / "config.json").write_text(
        json.dumps({"input": escape}),
        encoding="utf-8",
    )

    assert "parent_path_escape" in _codes(tmp_path)


def test_legacy_package_import_is_rejected(tmp_path: Path) -> None:
    package = "training" + "_v3"
    (tmp_path / "module.py").write_text(
        f"from {package} import dataset\n",
        encoding="utf-8",
    )

    assert "legacy_import" in _codes(tmp_path)


@pytest.mark.parametrize(
    "invalid_name",
    [
        "engineering_" + "reference.jsonl",
        "identity_" + "split.json",
    ],
)
def test_invalid_historical_reference_is_rejected(
    tmp_path: Path,
    invalid_name: str,
) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"source": invalid_name}),
        encoding="utf-8",
    )

    assert "invalid_reference" in _codes(tmp_path)


def test_legacy_absolute_workspace_reference_is_rejected(tmp_path: Path) -> None:
    legacy_root = "/".join(("", "Users", "siddhishsatapathy", "Documents", "acne"))
    (tmp_path / "config.json").write_text(
        json.dumps({"source": legacy_root}),
        encoding="utf-8",
    )

    assert "legacy_path_reference" in _codes(tmp_path)


def test_known_hash_is_rejected_independently_of_filename(tmp_path: Path) -> None:
    payload = b"known-invalid-artifact"
    observed = hashlib.sha256(payload).hexdigest()
    (tmp_path / "innocent.txt").write_bytes(payload)

    assert "prohibited_legacy_hash" in _codes(
        tmp_path,
        prohibited_artifact_sha256=frozenset({observed}),
    )


def test_exact_protected_bytes_are_rejected_independently_of_filename(
    tmp_path: Path,
) -> None:
    payload = b"protected-exact-image-bytes"
    observed = hashlib.sha256(payload).hexdigest()
    (tmp_path / "renamed.txt").write_bytes(payload)

    assert "protected_challenge_bytes" in _codes(
        tmp_path,
        protected_encoded_sha256=frozenset({observed}),
    )


def test_data_and_artifact_directories_allow_only_boundary_readmes(
    tmp_path: Path,
) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "data/README.md").write_text("boundary", encoding="utf-8")
    (tmp_path / "artifacts/README.md").write_text("boundary", encoding="utf-8")

    assert scan_tree(tmp_path) == []

    (tmp_path / "data/labels.json").write_text("{}", encoding="utf-8")
    (tmp_path / "artifacts/result.json").write_text("{}", encoding="utf-8")
    codes = _codes(tmp_path)
    assert "data_in_repository" in codes
    assert "artifact_in_repository" in codes


def test_missing_governance_records_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(GovernanceError, match="unavailable"):
        load_governance(tmp_path)
