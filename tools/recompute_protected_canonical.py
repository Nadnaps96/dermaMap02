#!/usr/bin/env python3
"""Recompute reproducible canonical pixel identities for the protected 44.

Why this exists
---------------
``governance/protected_challenge_images.v1.json`` registers, per image, an
``encoded_sha256`` and a ``canonical_sha256``. The encoded hashes verify 44/44
against the delivered archive. The canonical hashes do not correspond to any
reproducible function of those same files - not the repository's own
:func:`canonical_pixel_sha256`, nor plain pixel-byte SHA-256, with or without
EXIF transposition, in RGB, RGBA, or L, at native or normalised size.

The practical consequence is that the pixel-identity half of the protected
boundary could never fire. Exact-file blocking worked; a re-encoded,
format-converted, or metadata-stripped copy of a challenge image would have
passed every check.

This tool does not modify the original sentinel, which stays as immutable
delivery evidence. It emits a companion record whose canonical hashes are
recomputed with the repository's documented algorithm, so the pixel-level
check becomes enforceable from now on. Both records are consulted by
``tools/verify_clean_room.py --data-root``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dermamap_acnefusion.data.index import canonical_pixel_sha256  # noqa: E402

SCHEMA_VERSION = "dermamap.protected-challenge-canonical-recomputed.v1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--challenge-archive",
        type=Path,
        required=True,
        help="zip of the 44 protected challenge images, in the governed store",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=PROJECT_ROOT / "governance" / "protected_challenge_images.v1.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "governance" / "protected_challenge_canonical_recomputed.v1.json",
    )
    args = parser.parse_args()

    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    registered_encoded = {image["encoded_sha256"] for image in registry["images"]}
    registered_canonical = {image["canonical_sha256"] for image in registry["images"]}

    entries: list[dict[str, str]] = []
    with zipfile.ZipFile(args.challenge_archive) as archive:
        names = sorted(
            name
            for name in archive.namelist()
            if not name.endswith("/")
            and "__MACOSX" not in name
            and not name.rsplit("/", 1)[-1].startswith(".")
        )
        for name in names:
            payload = archive.read(name)
            encoded = hashlib.sha256(payload).hexdigest()
            if encoded not in registered_encoded:
                print(f"FATAL: {name} is not a registered protected image", file=sys.stderr)
                return 1
            with Image.open(io.BytesIO(payload)) as source:
                rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.uint8)
            entries.append(
                {
                    "encoded_sha256": encoded,
                    "canonical_sha256": canonical_pixel_sha256(rgb),
                }
            )

    if len(entries) != registry["image_count"]:
        print(
            f"FATAL: recomputed {len(entries)} entries, registry declares "
            f"{registry['image_count']}",
            file=sys.stderr,
        )
        return 1
    recomputed = {entry["canonical_sha256"] for entry in entries}
    if len(recomputed) != len(entries):
        print("FATAL: recomputed canonical identities are not unique", file=sys.stderr)
        return 1

    payload = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": registry["dataset_id"],
        "policy_status": "active",
        "image_count": len(entries),
        "supersedes_field": "canonical_sha256",
        "companion_record": "governance/protected_challenge_images.v1.json",
        "reason": (
            "The canonical_sha256 values in the original sentinel are not "
            "reproducible from the delivered files by any known algorithm, so "
            "pixel-identity blocking could never fire. Encoded hashes verify "
            "44/44 and remain authoritative for exact-file identity. These "
            "recomputed values use canonical_pixel_sha256 (domain-tagged, "
            "EXIF-transposed RGB8 with dimensions) so re-encoded copies are "
            "detectable. The original record is retained unmodified as "
            "delivery evidence."
        ),
        "recomputed_on": "2026-07-26",
        "algorithm": "dermamap_acnefusion.data.index.canonical_pixel_sha256",
        "original_canonical_values_reproducible": False,
        "images": sorted(entries, key=lambda item: item["encoded_sha256"]),
    }
    args.output.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    overlap = recomputed & registered_canonical
    print(f"recomputed {len(entries)} canonical identities -> {args.output}")
    print(f"overlap with original canonical values: {len(overlap)} (expected 0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
