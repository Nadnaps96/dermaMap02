#!/usr/bin/env python3
"""Freeze patient-level train/validation/locked-test splits for the archive.

All views of one case land in exactly one role.  Assignment is a deterministic
seeded permutation.  Stratification is provisionally random because no grades
exist yet; the plan permits exactly one re-freeze (stratified by grade) before
any real-label training run, and that re-freeze must be recorded in this file's
``revision_history``.

The output binds every case to the encoded SHA-256 of each of its views so a
later archive change cannot silently move a patient across the boundary, and
it audits the assignment against the protected challenge registry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLIT_SCHEMA_VERSION = "dermamap.frozen-patient-splits.v1"
SPLIT_SEED = 20260726
TRAIN_FRACTION = 0.65
VALIDATION_FRACTION = 0.175


def _case_sort_key(case_id: str) -> tuple[int, str]:
    return (0, f"{int(case_id):08d}") if case_id.isdigit() else (1, case_id)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "governance" / "frozen_splits.v1.json",
    )
    parser.add_argument(
        "--protected-registry",
        type=Path,
        default=PROJECT_ROOT / "governance" / "protected_challenge_images.v1.json",
    )
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    if args.output.exists():
        print(
            f"REFUSING: {args.output} already exists. Frozen splits are immutable; "
            "a grade-stratified re-freeze must be a reviewed, recorded revision.",
            file=sys.stderr,
        )
        return 1

    images_root = args.archive_root / "images"
    case_ids = sorted(
        (item.name for item in images_root.iterdir() if item.is_dir()),
        key=_case_sort_key,
    )
    if not case_ids:
        print("ERROR: no cases found", file=sys.stderr)
        return 2

    registry = json.loads(args.protected_registry.read_text(encoding="utf-8"))
    protected = {image["encoded_sha256"] for image in registry["images"]}

    cases: dict[str, dict[str, str]] = {}
    protected_hits: list[str] = []
    for case_id in case_ids:
        views: dict[str, str] = {}
        for image_path in sorted((images_root / case_id).glob("*.jpg")):
            encoded = _sha256_file(image_path)
            views[image_path.name] = encoded
            if encoded in protected:
                protected_hits.append(f"{case_id}/{image_path.name}")
        if not views:
            print(f"ERROR: case {case_id} has no images", file=sys.stderr)
            return 2
        cases[case_id] = views
    if protected_hits:
        print(
            f"FATAL: protected challenge identities in archive: {protected_hits}", file=sys.stderr
        )
        return 1

    total = len(case_ids)
    train_count = round(total * TRAIN_FRACTION)
    validation_count = round(total * VALIDATION_FRACTION)

    shuffled = list(case_ids)
    random.Random(args.seed).shuffle(shuffled)
    assignment: dict[str, str] = {}
    for index, case_id in enumerate(shuffled):
        if index < train_count:
            assignment[case_id] = "train"
        elif index < train_count + validation_count:
            assignment[case_id] = "validation"
        else:
            assignment[case_id] = "locked_test"

    payload = {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "source_id": "customer_archive_229_cases",
        "archive_root_basis": args.archive_root.name,
        "policy_status": "active",
        "seed": args.seed,
        "created_date": "2026-07-26",
        "stratification": "provisional_random_no_grades_available",
        "refreeze_policy": (
            "One grade-stratified re-freeze is permitted before the first "
            "model_development training run that consumes clinician grades. "
            "The re-freeze must be recorded in revision_history with its reason. "
            "After that, patient-role assignment is permanent. Locked-test cases "
            "may be opened exactly once, after the operating policy is frozen."
        ),
        "revision_history": [],
        "role_counts": {
            "train": sum(1 for role in assignment.values() if role == "train"),
            "validation": sum(1 for role in assignment.values() if role == "validation"),
            "locked_test": sum(1 for role in assignment.values() if role == "locked_test"),
        },
        "cases": {
            case_id: {
                "role": assignment[case_id],
                "views": cases[case_id],
            }
            for case_id in case_ids
        },
    }
    text = json.dumps(payload, indent=1, sort_keys=False) + "\n"
    args.output.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    print(f"frozen splits written: {args.output}")
    print(f"sha256: {digest}")
    print(f"roles: {payload['role_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
