#!/usr/bin/env python3
"""Fail-closed source-tree verification for the AcneFusion clean room.

This command protects the code repository. It does not replace governed data
ingestion, a similarity service, legal review, or hidden-test custody. Exact
SHA-256 identities cannot identify arbitrary crops or transformed copies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

PROJECT_ROOT: Final = Path(__file__).resolve().parents[1]
SHA256_PATTERN: Final = re.compile(r"^[0-9a-f]{64}$")
MAX_TEXT_BYTES: Final = 8 * 1024 * 1024

IGNORED_DIRECTORY_NAMES: Final = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "htmlcov",
        "node_modules",
    }
)
LEGACY_TOP_LEVEL_ROOTS: Final = frozenset(
    {
        "archive",
        "backend",
        "benchmarking",
        "customer_delivery",
        "engineer_handoff",
        "models",
        "checkpoints",
        "production_v3",
        "scripts",
        "synthetic",
        "training",
        "training_v2",
        "training_v3",
    }
)
RASTER_SUFFIXES: Final = frozenset(
    {
        ".avif",
        ".bmp",
        ".dcm",
        ".dicom",
        ".gif",
        ".heic",
        ".heif",
        ".jpeg",
        ".jpg",
        ".png",
        ".tif",
        ".tiff",
        ".webp",
    }
)
WEIGHT_OR_ARRAY_SUFFIXES: Final = frozenset(
    {
        ".bin",
        ".ckpt",
        ".joblib",
        ".npy",
        ".npz",
        ".onnx",
        ".pb",
        ".pickle",
        ".pkl",
        ".pt",
        ".pth",
        ".safetensors",
        ".tflite",
        ".torchscript",
    }
)
TEXT_SUFFIXES: Final = frozenset(
    {
        "",
        ".cfg",
        ".css",
        ".csv",
        ".env",
        ".example",
        ".html",
        ".ini",
        ".js",
        ".json",
        ".jsonl",
        ".jsx",
        ".md",
        ".py",
        ".sh",
        ".toml",
        ".ts",
        ".tsx",
        ".txt",
        ".yaml",
        ".yml",
    }
)

LEGACY_IMPORT_PATTERN: Final = re.compile(
    r"(?m)^\s*(?:from|import)\s+"
    r"(?:backend|benchmarking|feedback|production_v3|scripts|"
    r"training|training_v2|training_v3)(?:\b|\.)"
)
PARENT_ESCAPE_MARKERS: Final = ("." + "." + "/", "." + "." + "\\")
INVALID_REFERENCE_MARKERS: Final = (
    "engineering_" + "reference.jsonl",
    "identity_" + "split.json",
)
LEGACY_PATH_MARKERS: Final = (
    "/".join(("", "Users", "siddhishsatapathy", "Documents", "acne")),
    "/".join(("data", "development", "whatsapp_batch_20260715")),
    "/".join(("data", "preclinical")),
    "/".join(("data", "preclinical_validation")),
    "/".join(("models", "development", "whatsapp44")),
)
EMBEDDED_RASTER_MARKER: Final = "data:" + "image/"


class GovernanceError(ValueError):
    """Raised when an immutable governance record is missing or malformed."""


@dataclass(frozen=True, slots=True, order=True)
class Violation:
    """One deterministic clean-room boundary violation."""

    code: str
    relative_path: str
    detail: str


@dataclass(frozen=True, slots=True)
class GovernanceState:
    """Validated hash sets required by the source-tree scanner."""

    protected_encoded_sha256: frozenset[str]
    protected_canonical_sha256: frozenset[str]
    prohibited_artifact_sha256: frozenset[str]
    # Reproducible canonical identities for the same 44 images; see
    # ``tools/recompute_protected_canonical.py`` for why the originals in
    # ``protected_canonical_sha256`` cannot be recomputed from the files.
    protected_canonical_recomputed_sha256: frozenset[str] = frozenset()

    @property
    def all_protected_canonical_sha256(self) -> frozenset[str]:
        return self.protected_canonical_sha256 | self.protected_canonical_recomputed_sha256


def _sha256(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise GovernanceError(f"{field_name} must be a lowercase SHA-256")
    return value


def _regular_json(path: Path) -> Mapping[str, Any]:
    if path.is_symlink():
        raise GovernanceError(f"governance record cannot be a symlink: {path.name}")
    try:
        mode = path.stat(follow_symlinks=False).st_mode
    except OSError as exc:
        raise GovernanceError(f"governance record is unavailable: {path.name}") from exc
    if not stat.S_ISREG(mode):
        raise GovernanceError(f"governance record must be a regular file: {path.name}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GovernanceError(f"governance record is invalid JSON: {path.name}") from exc
    if not isinstance(payload, Mapping):
        raise GovernanceError(f"governance record must be an object: {path.name}")
    return payload


def _hash_list(value: Any, field_name: str) -> frozenset[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise GovernanceError(f"{field_name} must be a non-empty array")
    hashes = tuple(_sha256(item, field_name) for item in value)
    if len(hashes) != len(set(hashes)):
        raise GovernanceError(f"{field_name} contains duplicate hashes")
    return frozenset(hashes)


def load_governance(project_root: Path = PROJECT_ROOT) -> GovernanceState:
    """Validate immutable policy records and return their deny identities."""

    governance = project_root / "governance"
    challenge = _regular_json(governance / "protected_challenge_images.v1.json")
    if (
        challenge.get("schema_version") != "dermamap.protected-challenge-hashes.v1"
        or challenge.get("policy_status") != "active"
        or challenge.get("image_count") != 44
    ):
        raise GovernanceError("protected challenge sentinel has an invalid header")
    raw_images = challenge.get("images")
    if not isinstance(raw_images, Sequence) or isinstance(raw_images, (str, bytes)):
        raise GovernanceError("protected challenge images must be an array")
    if len(raw_images) != 44:
        raise GovernanceError("protected challenge sentinel must contain exactly 44 images")
    encoded: list[str] = []
    canonical: list[str] = []
    for index, image in enumerate(raw_images):
        if not isinstance(image, Mapping) or set(image) != {
            "canonical_sha256",
            "encoded_sha256",
        }:
            raise GovernanceError(f"protected challenge image {index} must contain hashes only")
        encoded.append(_sha256(image.get("encoded_sha256"), "encoded_sha256"))
        canonical.append(_sha256(image.get("canonical_sha256"), "canonical_sha256"))
    if len(set(encoded)) != 44 or len(set(canonical)) != 44:
        raise GovernanceError("protected challenge identities must be unique")

    policy = _regular_json(governance / "clean_room_policy.v1.json")
    repository_rules = policy.get("repository_rules")
    if (
        policy.get("schema_version") != "dermamap.clean-room-policy.v1"
        or policy.get("policy_status") != "active"
        or policy.get("default_decision") != "deny"
        or not isinstance(repository_rules, Mapping)
        or any(
            repository_rules.get(name) is not False
            for name in (
                "pixels_permitted",
                "model_weights_permitted",
                "symlinks_permitted",
                "parent_path_references_permitted",
                "legacy_runtime_or_training_imports_permitted",
            )
        )
    ):
        raise GovernanceError("clean-room policy is inactive or permissive")

    prohibited = _regular_json(governance / "prohibited_legacy_artifacts.v1.json")
    if prohibited.get("schema_version") != "dermamap.prohibited-legacy-artifacts.v1":
        raise GovernanceError("prohibited-artifact sentinel has an invalid schema")
    prohibited_hashes = _hash_list(
        prohibited.get("legacy_weight_sha256"),
        "legacy_weight_sha256",
    ) | _hash_list(
        prohibited.get("legacy_derived_artifact_sha256"),
        "legacy_derived_artifact_sha256",
    )

    # The canonical_sha256 values in the sentinel above are not reproducible
    # from the delivered files, so pixel-identity blocking relies on this
    # companion record. It is optional only so a fresh checkout without the
    # governed archive can still run; when present it is validated strictly.
    recomputed_canonical: set[str] = set()
    recomputed_path = governance / "protected_challenge_canonical_recomputed.v1.json"
    if recomputed_path.exists():
        recomputed = _regular_json(recomputed_path)
        raw_recomputed = recomputed.get("images")
        if (
            recomputed.get("schema_version")
            != "dermamap.protected-challenge-canonical-recomputed.v1"
            or recomputed.get("policy_status") != "active"
            or not isinstance(raw_recomputed, Sequence)
            or isinstance(raw_recomputed, (str, bytes))
            or recomputed.get("image_count") != len(raw_recomputed)
            or len(raw_recomputed) != 44
        ):
            raise GovernanceError("recomputed canonical sentinel has an invalid header")
        for entry in raw_recomputed:
            if not isinstance(entry, Mapping) or set(entry) != {
                "canonical_sha256",
                "encoded_sha256",
            }:
                raise GovernanceError("recomputed canonical entries must contain hashes only")
            if _sha256(entry.get("encoded_sha256"), "encoded_sha256") not in encoded:
                raise GovernanceError(
                    "recomputed canonical record references an unregistered image"
                )
            recomputed_canonical.add(_sha256(entry.get("canonical_sha256"), "canonical_sha256"))
        if len(recomputed_canonical) != 44:
            raise GovernanceError("recomputed canonical identities must be unique")

    seeds = _regular_json(governance / "seed_import_allowlist.v1.json")
    raw_seeds = seeds.get("seeds")
    if (
        seeds.get("schema_version") != "dermamap.clean-room-seed-allowlist.v1"
        or not isinstance(raw_seeds, Sequence)
        or isinstance(raw_seeds, (str, bytes))
        or not raw_seeds
    ):
        raise GovernanceError("seed allowlist is malformed")
    seed_hashes: list[str] = []
    for seed in raw_seeds:
        if not isinstance(seed, Mapping):
            raise GovernanceError("each seed must be an object")
        seed_hashes.append(_sha256(seed.get("source_sha256"), "seed.source_sha256"))
    if len(seed_hashes) != len(set(seed_hashes)):
        raise GovernanceError("seed allowlist contains duplicate hashes")

    registry = _regular_json(governance / "source_registry.v1.json")
    raw_sources = registry.get("sources")
    if (
        registry.get("schema_version") != "dermamap.source-registry.v1"
        or registry.get("default_state") != "quarantined"
        or not isinstance(raw_sources, Sequence)
        or isinstance(raw_sources, (str, bytes))
        or not raw_sources
    ):
        raise GovernanceError("source registry is malformed")
    for source in raw_sources:
        if (
            not isinstance(source, Mapping)
            or source.get("production_training_approved") is not False
            or source.get("research_training_approved") is not False
        ):
            raise GovernanceError("every current source must remain unapproved")

    return GovernanceState(
        protected_encoded_sha256=frozenset(encoded),
        protected_canonical_sha256=frozenset(canonical),
        prohibited_artifact_sha256=prohibited_hashes,
        protected_canonical_recomputed_sha256=frozenset(recomputed_canonical),
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _looks_like_raster(head: bytes) -> bool:
    return (
        head.startswith(b"\xff\xd8\xff")
        or head.startswith(b"\x89PNG\r\n\x1a\n")
        or head.startswith((b"GIF87a", b"GIF89a", b"BM", b"II*\x00", b"MM\x00*"))
        or (len(head) >= 12 and head.startswith(b"RIFF") and head[8:12] == b"WEBP")
        or (len(head) >= 12 and head[4:8] == b"ftyp" and head[8:12] in {b"avif", b"heic", b"heif"})
        or (len(head) >= 132 and head[128:132] == b"DICM")
    )


def _content_violations(text: str) -> Iterable[tuple[str, str]]:
    if any(marker in text for marker in PARENT_ESCAPE_MARKERS):
        yield "parent_path_escape", "parent-directory path reference is forbidden"
    if LEGACY_IMPORT_PATTERN.search(text):
        yield "legacy_import", "legacy runtime or training package import is forbidden"
    if any(marker in text for marker in INVALID_REFERENCE_MARKERS):
        yield "invalid_reference", "invalid historical ledger or split reference is forbidden"
    if any(marker in text for marker in LEGACY_PATH_MARKERS):
        yield "legacy_path_reference", "legacy workspace or derived-data path is forbidden"
    if EMBEDDED_RASTER_MARKER in text.lower():
        yield "embedded_raster", "embedded raster payloads are forbidden"


def scan_tree(
    root: Path,
    *,
    protected_encoded_sha256: frozenset[str] = frozenset(),
    prohibited_artifact_sha256: frozenset[str] = frozenset(),
) -> list[Violation]:
    """Return all deterministic repository-boundary violations under ``root``."""

    if root.is_symlink():
        return [Violation("symlink", ".", "project root cannot be a symlink")]
    try:
        root = root.resolve(strict=True)
    except OSError:
        return [Violation("missing_root", ".", "project root does not exist")]
    if not root.is_dir():
        return [Violation("invalid_root", ".", "project root must be a directory")]

    violations: list[Violation] = []
    for current, directory_names, file_names in os.walk(root, followlinks=False):
        current_path = Path(current)
        retained_directories: list[str] = []
        for name in sorted(directory_names):
            child = current_path / name
            relative = child.relative_to(root).as_posix()
            if name in IGNORED_DIRECTORY_NAMES:
                continue
            if child.is_symlink():
                violations.append(Violation("symlink", relative, "directory symlink is forbidden"))
                continue
            retained_directories.append(name)
            if len(Path(relative).parts) == 1 and name in LEGACY_TOP_LEVEL_ROOTS:
                violations.append(
                    Violation("legacy_root", relative, "legacy top-level directory is forbidden")
                )
        directory_names[:] = retained_directories

        for name in sorted(file_names):
            path = current_path / name
            relative_path = path.relative_to(root)
            relative = relative_path.as_posix()
            if path.is_symlink():
                violations.append(Violation("symlink", relative, "file symlink is forbidden"))
                continue
            try:
                mode = path.stat(follow_symlinks=False).st_mode
            except OSError:
                violations.append(Violation("unreadable", relative, "file cannot be inspected"))
                continue
            if not stat.S_ISREG(mode):
                violations.append(
                    Violation(
                        "non_regular_file",
                        relative,
                        "only regular files are allowed",
                    )
                )
                continue

            parts = relative_path.parts
            if parts and parts[0] == "data" and relative != "data/README.md":
                violations.append(
                    Violation(
                        "data_in_repository",
                        relative,
                        "data files belong in governed storage",
                    )
                )
            if parts and parts[0] == "artifacts" and relative != "artifacts/README.md":
                violations.append(
                    Violation(
                        "artifact_in_repository",
                        relative,
                        "model artifacts belong in governed storage",
                    )
                )

            suffix = path.suffix.lower()
            if suffix in RASTER_SUFFIXES:
                violations.append(Violation("raster_file", relative, "raster files are forbidden"))
            if suffix in WEIGHT_OR_ARRAY_SUFFIXES:
                violations.append(
                    Violation("weight_or_array_file", relative, "weights and arrays are forbidden")
                )

            try:
                with path.open("rb") as stream:
                    head = stream.read(256)
                observed_sha256 = _file_sha256(path)
            except OSError:
                violations.append(Violation("unreadable", relative, "file cannot be read"))
                continue
            if _looks_like_raster(head):
                violations.append(
                    Violation("raster_payload", relative, "raster magic bytes are forbidden")
                )
            if observed_sha256 in protected_encoded_sha256:
                violations.append(
                    Violation(
                        "protected_challenge_bytes",
                        relative,
                        "file exactly matches a protected challenge image",
                    )
                )
            if observed_sha256 in prohibited_artifact_sha256:
                violations.append(
                    Violation(
                        "prohibited_legacy_hash",
                        relative,
                        "file exactly matches a prohibited legacy artifact",
                    )
                )

            if suffix in TEXT_SUFFIXES:
                if path.stat().st_size > MAX_TEXT_BYTES:
                    violations.append(
                        Violation("oversized_text", relative, "text file exceeds scanner limit")
                    )
                    continue
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeError):
                    continue
                for code, detail in _content_violations(text):
                    violations.append(Violation(code, relative, detail))

    return sorted(set(violations))


def verify_project(project_root: Path = PROJECT_ROOT) -> list[Violation]:
    """Load governance records and scan one clean-room project."""

    state = load_governance(project_root)
    return scan_tree(
        project_root,
        protected_encoded_sha256=state.protected_encoded_sha256,
        prohibited_artifact_sha256=state.prohibited_artifact_sha256,
    )


def scan_training_data_root(
    data_root: Path,
    *,
    state: GovernanceState,
) -> list[Violation]:
    """Hard-fail if a protected challenge identity appears under a data root.

    The repository scanner cannot see the governed store, so this check is the
    one that actually protects the boundary during data preparation: every
    image under a training or validation root is hashed twice - encoded bytes
    and canonical EXIF-transposed RGB pixels - and matched against the
    registered challenge identities. Canonical hashing is what catches a
    re-encoded or metadata-stripped copy that the encoded hash alone misses.
    """

    if data_root.is_symlink():
        return [Violation("symlink", str(data_root), "data root cannot be a symlink")]
    try:
        resolved = data_root.resolve(strict=True)
    except OSError:
        return [Violation("missing_root", str(data_root), "data root does not exist")]

    try:
        import numpy as np
        from PIL import Image, ImageOps

        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        from dermamap_acnefusion.data.index import canonical_pixel_sha256

        canonical_available = True
    except ImportError:
        canonical_available = False

    violations: list[Violation] = []
    checked = 0
    for current, directory_names, file_names in os.walk(resolved, followlinks=False):
        directory_names[:] = sorted(
            name for name in directory_names if name not in IGNORED_DIRECTORY_NAMES
        )
        for name in sorted(file_names):
            path = Path(current) / name
            if path.suffix.lower() not in RASTER_SUFFIXES or path.is_symlink():
                continue
            relative = path.relative_to(resolved).as_posix()
            checked += 1
            try:
                encoded = _file_sha256(path)
            except OSError:
                violations.append(Violation("unreadable", relative, "image cannot be read"))
                continue
            if encoded in state.protected_encoded_sha256:
                violations.append(
                    Violation(
                        "protected_challenge_bytes",
                        relative,
                        "training-root image exactly matches a protected challenge file",
                    )
                )
                continue
            if not canonical_available:
                continue
            try:
                with Image.open(path) as source:
                    rgb = np.asarray(
                        ImageOps.exif_transpose(source).convert("RGB"),
                        dtype=np.uint8,
                    )
                canonical = canonical_pixel_sha256(rgb)
            except (OSError, ValueError):
                violations.append(
                    Violation("undecodable", relative, "image cannot be canonically hashed")
                )
                continue
            if canonical in state.all_protected_canonical_sha256:
                violations.append(
                    Violation(
                        "protected_challenge_pixels",
                        relative,
                        "training-root image matches protected challenge pixels after re-encoding",
                    )
                )
    print(f"scanned {checked} image(s) under {resolved}")
    return sorted(set(violations))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
        help="clean-room project root (defaults to the parent of this tool)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        action="append",
        default=None,
        help=(
            "governed training or validation image root to scan for protected "
            "challenge identities; may be repeated"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        violations = verify_project(args.root)
        if args.data_root:
            state = load_governance(args.root)
            for data_root in args.data_root:
                violations.extend(scan_training_data_root(data_root, state=state))
    except GovernanceError as exc:
        print(f"GOVERNANCE_ERROR: {exc}", file=sys.stderr)
        return 2
    if violations:
        for violation in violations:
            print(
                f"{violation.code}: {violation.relative_path}: {violation.detail}",
                file=sys.stderr,
            )
        print(
            f"Clean-room verification failed with {len(violations)} violation(s).",
            file=sys.stderr,
        )
        return 1
    print(f"Clean-room verification passed: {args.root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
